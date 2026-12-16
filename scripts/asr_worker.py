#!/usr/bin/env python3
"""Portable ASR worker for dub-studio:
- Apple Silicon (macOS arm64) + English/European languages: Parakeet TDT 0.6B v3 (MLX)
- Fallback (CJK or non-Apple Silicon): faster-whisper (if installed) or openai-whisper
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

PARAKEET_LANGUAGES = {
    "auto", "en", "bg", "hr", "cs", "da", "nl", "et", "fi", "fr", "de",
    "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl",
    "es", "sv", "ru", "uk",
}


def _safe_time(value: Any, fallback: float = 0.0) -> float:
    try:
        v = float(value)
        if math.isfinite(v) and v >= 0.0:
            return round(v, 3)
    except (TypeError, ValueError):
        pass
    return fallback


def _merge_tokens_to_words(tokens: list[Any], seg_start: float) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    cur_text = ""
    cur_start: float | None = None
    cur_end: float = seg_start

    for tok in tokens or []:
        t_text = getattr(tok, "text", "")
        if not isinstance(t_text, str) or not t_text:
            continue
        t_start = _safe_time(getattr(tok, "start", seg_start), seg_start)
        t_end = max(t_start, _safe_time(getattr(tok, "end", t_start), t_start))

        if cur_text and t_text[0].isspace():
            words.append({"word": cur_text, "start": cur_start, "end": max(cur_start, cur_end)})
            cur_text = t_text
            cur_start = t_start
            cur_end = t_end
        else:
            if cur_start is None:
                cur_start = t_start
            cur_text += t_text
            cur_end = max(cur_end, t_end)

    if cur_text and cur_start is not None:
        words.append({"word": cur_text, "start": cur_start, "end": max(cur_start, cur_end)})
    return words


def _transcribe_parakeet(audio_path: Path, language: str, model_id: str) -> dict[str, Any]:
    from parakeet_mlx import from_pretrained

    model = from_pretrained(model_id)
    result = model.transcribe(str(audio_path), chunk_duration=120.0, overlap_duration=15.0)
    segments: list[dict[str, Any]] = []
    for s in result.sentences:
        text = (getattr(s, "text", "") or "").strip()
        if not text:
            continue
        start = _safe_time(getattr(s, "start", 0.0), 0.0)
        end = max(start, _safe_time(getattr(s, "end", start), start))
        words = _merge_tokens_to_words(getattr(s, "tokens", []) or [], start)
        seg: dict[str, Any] = {"start": start, "end": end, "text": f" {text}"}
        if words:
            seg["words"] = words
        segments.append(seg)
    return {
        "engine": "parakeet-mlx",
        "language": "en" if language in {"", "auto"} else language,
        "text": (getattr(result, "text", "") or "").strip(),
        "segments": segments,
    }


def _transcribe_faster_whisper(audio_path: Path, language: str, model_name: str) -> dict[str, Any]:
    from faster_whisper import WhisperModel

    device = "cuda" if platform.system() != "Darwin" else "cpu"
    compute = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_name, device=device, compute_type=compute)
    segs_iter, info = model.transcribe(
        str(audio_path),
        language=None if language in {"", "auto"} else language,
        beam_size=5,
        vad_filter=True,
        word_timestamps=True,
    )
    segments: list[dict[str, Any]] = []
    texts: list[str] = []
    for s in segs_iter:
        t = (s.text or "").strip()
        if not t:
            continue
        texts.append(t)
        seg: dict[str, Any] = {"start": _safe_time(s.start), "end": _safe_time(s.end), "text": f" {t}"}
        if s.words:
            seg["words"] = [
                {"word": w.word, "start": _safe_time(w.start), "end": _safe_time(w.end)}
                for w in s.words
            ]
        segments.append(seg)
    return {
        "engine": "faster-whisper",
        "language": info.language or ("en" if language == "auto" else language),
        "text": " ".join(texts),
        "segments": segments,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Portable ASR worker for dub-studio")
    parser.add_argument("--audio-path", type=Path, required=True)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--parakeet-model", default="mlx-community/parakeet-tdt-0.6b-v3")
    parser.add_argument("--whisper-model", default="large-v3-turbo")
    args = parser.parse_args()

    audio_path = args.audio_path.expanduser().resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    lang = args.language.lower().strip()
    is_apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"

    payload: dict[str, Any] | None = None
    if is_apple_silicon and lang in PARAKEET_LANGUAGES:
        try:
            payload = _transcribe_parakeet(audio_path, lang, args.parakeet_model)
        except ImportError:
            print("[asr] parakeet-mlx not installed; falling back to faster-whisper", file=sys.stderr)

    if payload is None:
        payload = _transcribe_faster_whisper(audio_path, lang, args.whisper_model)

    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )
    print(f"[asr] {payload['engine']} transcribed {len(payload['segments'])} segments -> {args.json_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
