"""Intelligent Chinese subtitle chunking, alignment mapping, and ASS/SRT generation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from config import SUBTITLE_PRESETS

PUNCT_SPLIT_RE = re.compile(r"([，。！？；、,!?;]+)")
STRIP_PUNCT_RE = re.compile(r"[，。、,;：:\s]+$")
TOKEN_CLEAN_RE = re.compile(r"[\s，。！？；、,.!?;:：\"'“”‘’（）()《》【】—…\-]+")
SOFT_BREAK_AFTER = set("的了在和与把将并而也都还着是到给对从让被向")


def visual_width(text: str) -> float:
    """Measure visual width in CJK-character units (CJK=1.0, ASCII=0.55)."""
    w = 0.0
    for ch in text:
        if ord(ch) > 127:
            w += 1.0
        else:
            w += 0.55
    return w


def _clean_card_text(text: str) -> str:
    t = text.strip()
    t = STRIP_PUNCT_RE.sub("", t).strip()
    return t


def _split_long_clause(clause: str, max_w: float) -> list[str]:
    """Split an overly long Chinese clause into balanced chunks <= max_w."""
    clause = clause.strip()
    if not clause:
        return []
    if visual_width(clause) <= max_w:
        return [clause]

    # Target balanced number of parts
    n_parts = max(2, int((visual_width(clause) / max_w) + 0.999))
    target_w = visual_width(clause) / n_parts

    parts: list[str] = []
    rem = clause
    while rem and visual_width(rem) > max_w:
        best_idx = None
        best_score = 1e9
        acc = 0.0
        for idx, ch in enumerate(rem, start=1):
            acc += 1.0 if ord(ch) > 127 else 0.55
            if acc > max_w:
                break
            if idx < 2:
                continue
            # Prefer breaking near target_w, bonus after soft-break particles or space
            dist = abs(acc - target_w)
            bonus = -1.2 if (ch in SOFT_BREAK_AFTER or ch.isspace()) else 0.0
            # Avoid splitting inside an ASCII word/number
            if idx < len(rem) and ch.isascii() and ch.isalnum() and rem[idx].isascii() and rem[idx].isalnum():
                bonus += 4.0
            score = dist + bonus
            if score < best_score:
                best_score = score
                best_idx = idx
        if best_idx is None:
            best_idx = max(1, min(len(rem), int(max_w)))
        parts.append(rem[:best_idx].strip())
        rem = rem[best_idx:].strip()
    if rem:
        parts.append(rem)
    return [p for p in parts if p]


def split_utterance_to_cards(text: str, max_chars: float) -> list[str]:
    """Split a full Chinese utterance into short, readable subtitle cards <= max_chars."""
    text = text.strip()
    if not text:
        return []

    # Step 1: Split by punctuation while keeping punctuation attached to its clause
    tokens = PUNCT_SPLIT_RE.split(text)
    clauses: list[str] = []
    i = 0
    while i < len(tokens):
        seg = tokens[i].strip()
        punct = tokens[i + 1].strip() if i + 1 < len(tokens) else ""
        combined = f"{seg}{punct}".strip()
        if combined:
            clauses.append(combined)
        i += 2

    # Step 2: Merge very short adjacent clauses if combined width fits cleanly
    merged: list[str] = []
    for cl in clauses:
        if (
            merged
            and visual_width(merged[-1]) <= max_chars * 0.45
            and visual_width(merged[-1] + cl) <= max_chars
            and not merged[-1].endswith(("。", "！", "？", "!", "?"))
        ):
            merged[-1] = merged[-1] + cl
        else:
            merged.append(cl)

    # Step 3: Split any clause still exceeding max_chars
    cards: list[str] = []
    for cl in merged:
        for piece in _split_long_clause(cl, max_chars):
            cleaned = _clean_card_text(piece)
            if cleaned:
                cards.append(cleaned)
    return cards


def _char_timeline_from_alignment(
    aligned_words: list[dict[str, Any]],
    clip_start_ms: int,
    clip_end_ms: int,
    raw_duration_ms: int,
) -> list[tuple[str, int, int]]:
    """Map Qwen3-ForcedAligner word timestamps to placed timeline milliseconds."""
    placed_dur = max(1, clip_end_ms - clip_start_ms)
    scale = placed_dur / max(1, raw_duration_ms)
    chars: list[tuple[str, int, int]] = []
    for w in aligned_words or []:
        word_text = TOKEN_CLEAN_RE.sub("", str(w.get("text") or w.get("word") or ""))
        if not word_text:
            continue
        # Qwen3-ForcedAligner outputs seconds as start_time/end_time or start/end
        s_val = w.get("start_time", w.get("start", 0.0))
        e_val = w.get("end_time", w.get("end", s_val))
        s_ms = clip_start_ms + round(float(s_val) * 1000.0 * scale)
        e_ms = clip_start_ms + round(float(e_val) * 1000.0 * scale)
        s_ms = max(clip_start_ms, min(clip_end_ms, s_ms))
        e_ms = max(s_ms, min(clip_end_ms, e_ms))
        n = len(word_text)
        for j, ch in enumerate(word_text):
            cs = s_ms + round((e_ms - s_ms) * (j / n))
            ce = s_ms + round((e_ms - s_ms) * ((j + 1) / n))
            chars.append((ch, cs, max(cs, ce)))
    return chars


def build_subtitle_cards(
    timeline: list[dict[str, Any]],
    aligned_by_id: dict[str, list[dict[str, Any]]],
    media_info: dict[str, Any],
    *,
    bilingual: bool = False,
    max_chars_override: int | None = None,
) -> list[dict[str, Any]]:
    orientation = media_info.get("orientation", "landscape")
    preset = SUBTITLE_PRESETS.get(orientation, SUBTITLE_PRESETS["landscape"])
    max_chars = float(max_chars_override or preset["max_chars_per_line"])

    all_cards: list[dict[str, Any]] = []
    for item in timeline:
        seg_id = item["id"]
        zh_text = item["zh_text"].strip()
        src_text = item.get("source_text", "").strip()
        c_start = int(item["placed_start_ms"])
        c_end = int(item["placed_end_ms"])
        raw_dur = int(item.get("raw_duration_ms", max(1, c_end - c_start)))

        pieces = split_utterance_to_cards(zh_text, max_chars)
        if not pieces:
            continue

        aligned_chars = _char_timeline_from_alignment(
            aligned_by_id.get(seg_id, []), c_start, c_end, raw_dur
        )
        total_clean_len = sum(len(TOKEN_CLEAN_RE.sub("", p)) for p in pieces)

        # Map each piece to timestamps using aligned_chars if counts match closely, else proportional
        use_aligned = len(aligned_chars) > 0 and abs(len(aligned_chars) - total_clean_len) <= max(3, int(total_clean_len * 0.25))

        cursor_char = 0
        cursor_ms = c_start
        for idx, piece in enumerate(pieces):
            clean_p = TOKEN_CLEAN_RE.sub("", piece)
            p_len = max(1, len(clean_p))
            if use_aligned and cursor_char < len(aligned_chars):
                end_idx = min(len(aligned_chars) - 1, cursor_char + p_len - 1)
                p_start = aligned_chars[cursor_char][1] if idx > 0 else c_start
                p_end = aligned_chars[end_idx][2] if idx < len(pieces) - 1 else c_end
                cursor_char = end_idx + 1
            else:
                frac = p_len / max(1, total_clean_len)
                p_start = cursor_ms
                p_end = c_end if idx == len(pieces) - 1 else min(c_end, cursor_ms + round((c_end - c_start) * frac))
                cursor_ms = p_end

            p_start = max(c_start, min(c_end - 80, p_start))
            p_end = max(p_start + 80, min(c_end, p_end))
            all_cards.append({
                "index": len(all_cards) + 1,
                "segment_id": seg_id,
                "start_ms": p_start,
                "end_ms": p_end,
                "text": piece,
                "secondary_text": src_text if (bilingual and idx == 0) else "",
                "visual_width": round(visual_width(piece), 2),
            })

    # Ensure strictly monotonic, zero-overlap timings
    for i in range(1, len(all_cards)):
        if all_cards[i]["start_ms"] < all_cards[i - 1]["end_ms"]:
            mid = (all_cards[i - 1]["end_ms"] + all_cards[i]["start_ms"]) // 2
            all_cards[i - 1]["end_ms"] = max(all_cards[i - 1]["start_ms"] + 80, mid)
            all_cards[i]["start_ms"] = all_cards[i - 1]["end_ms"]
            if all_cards[i]["end_ms"] <= all_cards[i]["start_ms"]:
                all_cards[i]["end_ms"] = all_cards[i]["start_ms"] + 150

    return all_cards


def _ass_ts(ms: int) -> str:
    cs_total = max(0, round(ms / 10))
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _srt_ts(ms: int) -> str:
    ms = max(0, int(ms))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, rem_ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{rem_ms:03d}"


def _ass_escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def write_ass_and_srt(
    cards: list[dict[str, Any]],
    media_info: dict[str, Any],
    ass_path: Path,
    srt_path: Path,
    *,
    bilingual: bool = False,
) -> None:
    width = int(media_info["width"])
    height = int(media_info["height"])
    orientation = media_info.get("orientation", "landscape")
    preset = SUBTITLE_PRESETS.get(orientation, SUBTITLE_PRESETS["landscape"])

    font_name = preset["font_name"]
    font_size = max(24, round(height * preset["font_size_ratio"]))
    sec_size = max(16, round(height * preset["secondary_ratio"]))
    margin_lr = max(24, round(width * preset["margin_lr_ratio"]))
    margin_v = max(36, round(height * preset["margin_v_ratio"]))
    outline = preset["outline"]
    shadow = preset["shadow"]

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Primary,{font_name},{font_size},&H00FFFFFF,&H000000FF,&H00181818,&H80000000,-1,0,0,0,100,100,1,0,1,{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1
Style: Secondary,{font_name},{sec_size},&H00E8E8E8,&H000000FF,&H00181818,&H80000000,0,0,0,0,100,100,0.5,0,1,{max(1.5, outline * 0.7):.1f},{shadow},2,{margin_lr},{margin_lr},{max(16, margin_v - round(sec_size * 1.4))},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ass_lines = [header]
    srt_lines: list[str] = []

    for c in cards:
        s_ass = _ass_ts(c["start_ms"])
        e_ass = _ass_ts(c["end_ms"])
        ass_lines.append(f"Dialogue: 0,{s_ass},{e_ass},Primary,,0,0,0,,{_ass_escape(c['text'])}")
        if bilingual and c.get("secondary_text"):
            ass_lines.append(f"Dialogue: 0,{s_ass},{e_ass},Secondary,,0,0,0,,{_ass_escape(c['secondary_text'])}")

        srt_lines.append(str(c["index"]))
        srt_lines.append(f"{_srt_ts(c['start_ms'])} --> {_srt_ts(c['end_ms'])}")
        srt_lines.append(c["text"])
        srt_lines.append("")

    ass_path.write_text("\n".join(ass_lines) + "\n", encoding="utf-8")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")
