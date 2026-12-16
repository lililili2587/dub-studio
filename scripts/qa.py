"""Deterministic subtitle/audio QA checks and visual inspection frame extractor."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from config import FFMPEG, SUBTITLE_PRESETS

ASCII_WORD_RE = re.compile(r"[A-Za-z]{3,}")


def _measure_audio_lufs(video_path: Path) -> dict[str, Any]:
    cmd = [
        str(FFMPEG), "-hide_banner", "-i", str(video_path),
        "-filter_complex", "ebur128=peak=true", "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stderr = proc.stderr or ""
    integrated = None
    true_peak = None
    m_i = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", stderr)
    if m_i:
        integrated = float(m_i[-1])
    m_p = re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", stderr)
    if m_p:
        true_peak = float(m_p[-1])
    return {"integrated_lufs": integrated, "true_peak_dbfs": true_peak}


def run_qa(work_dir: Path, final_video: Path, *, bilingual: bool = False) -> dict[str, Any]:
    media_info = json.loads((work_dir / "media_info.json").read_text(encoding="utf-8"))
    cards = json.loads((work_dir / "subtitle_cards.json").read_text(encoding="utf-8"))
    orientation = media_info.get("orientation", "landscape")
    preset = SUBTITLE_PRESETS.get(orientation, SUBTITLE_PRESETS["landscape"])
    max_w = float(preset["max_chars_per_line"])
    duration_ms = int(round(float(media_info["duration"]) * 1000))

    issues: list[dict[str, Any]] = []
    flagged_indices: list[int] = []

    for i, c in enumerate(cards):
        idx = c["index"]
        dur_s = max(0.001, (c["end_ms"] - c["start_ms"]) / 1000.0)
        w = float(c["visual_width"])
        cps = w / dur_s

        if w > max_w + 0.5:
            issues.append({"severity": "error", "card": idx, "code": "LINE_TOO_WIDE",
                           "detail": f"width={w} > limit={max_w}: {c['text']}"})
            flagged_indices.append(i)
        if dur_s < 0.35:
            issues.append({"severity": "warn", "card": idx, "code": "TOO_SHORT",
                           "detail": f"duration={dur_s:.2f}s: {c['text']}"})
            flagged_indices.append(i)
        if cps > 12.0:
            issues.append({"severity": "warn", "card": idx, "code": "HIGH_CPS",
                           "detail": f"cps={cps:.1f}/s: {c['text']}"})
            flagged_indices.append(i)
        if c["end_ms"] > duration_ms + 250:
            issues.append({"severity": "error", "card": idx, "code": "OUT_OF_BOUNDS",
                           "detail": f"end_ms={c['end_ms']} > video_ms={duration_ms}"})
            flagged_indices.append(i)
        if i > 0 and c["start_ms"] < cards[i - 1]["end_ms"]:
            issues.append({"severity": "error", "card": idx, "code": "OVERLAP",
                           "detail": f"starts at {c['start_ms']} < prev end {cards[i - 1]['end_ms']}"})
            flagged_indices.append(i)
        if not bilingual and ASCII_WORD_RE.search(c["text"]):
            issues.append({"severity": "warn", "card": idx, "code": "STRAY_ENGLISH",
                           "detail": f"English token in Chinese subtitle: {c['text']}"})
            flagged_indices.append(i)

    loudness = _measure_audio_lufs(final_video) if final_video.is_file() else {}
    if loudness.get("true_peak_dbfs") is not None and loudness["true_peak_dbfs"] > -0.2:
        issues.append({"severity": "warn", "card": None, "code": "AUDIO_CLIPPING_RISK",
                       "detail": f"true_peak={loudness['true_peak_dbfs']} dBFS"})

    # Extract key frames for AI visual inspection
    frames_dir = work_dir / "qa_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.png"):
        old.unlink(missing_ok=True)

    pick_indices: list[int] = []
    if cards:
        # 1) Widest subtitle card (worst-case overflow check)
        widest_i = max(range(len(cards)), key=lambda k: cards[k]["visual_width"])
        pick_indices.append(widest_i)
        # 2) Any flagged cards
        for fi in flagged_indices:
            if fi not in pick_indices:
                pick_indices.append(fi)
        # 3) First, middle, last cards
        for ci in (0, len(cards) // 2, len(cards) - 1):
            if ci not in pick_indices:
                pick_indices.append(ci)
        pick_indices = pick_indices[:6]

    extracted_frames: list[dict[str, Any]] = []
    if final_video.is_file():
        for rank, ci in enumerate(pick_indices, start=1):
            c = cards[ci]
            mid_s = ((c["start_ms"] + c["end_ms"]) / 2.0) / 1000.0
            out_png = frames_dir / f"frame_{rank:02d}_card{c['index']:03d}.png"
            subprocess.run(
                [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
                 "-ss", f"{mid_s:.3f}", "-i", str(final_video),
                 "-frames:v", "1", str(out_png)],
                check=False,
            )
            if out_png.is_file():
                extracted_frames.append({
                    "frame_path": str(out_png),
                    "card_index": c["index"],
                    "timestamp_s": round(mid_s, 2),
                    "text": c["text"],
                    "visual_width": c["visual_width"],
                })

    report = {
        "video": str(final_video),
        "orientation": orientation,
        "resolution": f"{media_info['width']}x{media_info['height']}",
        "total_cards": len(cards),
        "max_visual_width": max((c["visual_width"] for c in cards), default=0),
        "width_limit": max_w,
        "loudness": loudness,
        "error_count": sum(1 for x in issues if x["severity"] == "error"),
        "warning_count": sum(1 for x in issues if x["severity"] == "warn"),
        "issues": issues,
        "qa_frames": extracted_frames,
    }
    (work_dir / "qa_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
