#!/usr/bin/env python3
"""dub-studio: Portable local AI video dubbing, safe-width ASS subtitling, and AI QA pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from config import (
    ALIGNER_MODEL,
    ASR_PYTHON,
    DEMUCS_MODEL,
    DEMUCS_SUBMODULE,
    FFMPEG,
    FFPROBE,
    ML_PYTHON,
    OLLAMA_BASE_URL,
    OLLAMA_DEFAULT_MODEL,
    PARAKEET_MODEL_ID,
    SCRIPTS_DIR,
    STUDIO_HOME,
    VOXCPM_MODEL,
    WHISPER_FALLBACK_MODEL,
    _ffmpeg_has_libass,
    default_device,
    default_font_name,
)
from qa import run_qa
from subtitles import build_subtitle_cards, write_ass_and_srt

AUDIO_WORKERS = SCRIPTS_DIR / "audio_workers.py"
ASR_WORKER = SCRIPTS_DIR / "asr_worker.py"


def _run(cmd: list[str], *, desc: str) -> None:
    print(f"[run] {desc}", flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"{desc} failed (exit {proc.returncode})")


def _probe_video(video_path: Path) -> dict[str, Any]:
    cmd = [
        str(FFPROBE), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    v_stream = next(s for s in data["streams"] if s.get("codec_type") == "video")
    w = int(v_stream["width"])
    h = int(v_stream["height"])
    rot = 0
    for sd in v_stream.get("side_data_list", []):
        if "rotation" in sd:
            rot = abs(int(sd["rotation"]))
    if "rotate" in (v_stream.get("tags") or {}):
        rot = abs(int(v_stream["tags"]["rotate"]))
    if rot in (90, 270):
        w, h = h, w

    duration = float(data["format"]["duration"])
    if h > w * 1.1:
        orientation = "portrait"
    elif w > h * 1.1:
        orientation = "landscape"
    else:
        orientation = "square"
    return {
        "source_video": str(video_path.resolve()),
        "width": w,
        "height": h,
        "duration": round(duration, 3),
        "orientation": orientation,
    }


def cmd_doctor(_args: argparse.Namespace) -> int:
    info = {
        "studio_home": str(STUDIO_HOME),
        "default_device": default_device(),
        "default_font": default_font_name(),
        "ffmpeg": str(FFMPEG),
        "ffmpeg_has_libass": _ffmpeg_has_libass(FFMPEG),
        "ffprobe": str(FFPROBE),
        "ml_python": str(ML_PYTHON),
        "ml_python_exists": ML_PYTHON.is_file(),
        "asr_python": str(ASR_PYTHON),
        "asr_python_exists": ASR_PYTHON.is_file(),
        "demucs_model_local": DEMUCS_MODEL.is_file(),
        "voxcpm_model_local": VOXCPM_MODEL.is_dir(),
        "aligner_model_local": ALIGNER_MODEL.is_dir(),
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if not info["ffmpeg_has_libass"]:
        print("\n[WARN] FFmpeg does not have libass ('ass'/'subtitles' filter). Install via Homebrew: brew install ffmpeg", flush=True)
        return 1
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    video = args.video.expanduser().resolve()
    work_dir = args.out.expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    media_info = _probe_video(video)
    (work_dir / "media_info.json").write_text(json.dumps(media_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[prepare] {media_info['width']}x{media_info['height']} ({media_info['orientation']}), {media_info['duration']}s")

    source_wav = work_dir / "source_44k.wav"
    _run([
        str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video), "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_f32le", str(source_wav),
    ], desc="Extract 44.1kHz audio")

    vocals_wav = work_dir / "vocals.wav"
    bg_wav = work_dir / "background.wav"
    sep_cmd = [
        str(ML_PYTHON), str(AUDIO_WORKERS), "separate",
        "--audio-path", str(source_wav),
        "--vocals-path", str(vocals_wav),
        "--background-path", str(bg_wav),
        "--device", args.device,
    ]
    if DEMUCS_SUBMODULE.is_dir():
        sep_cmd.extend(["--demucs-submodule", str(DEMUCS_SUBMODULE)])
    if DEMUCS_MODEL.is_file():
        sep_cmd.extend(["--model-path", str(DEMUCS_MODEL)])
    _run(sep_cmd, desc="Separate vocals and BGM (Demucs)")

    transcript_path = work_dir / "transcript.json"
    _run([
        str(ASR_PYTHON), str(ASR_WORKER),
        "--audio-path", str(vocals_wav),
        "--json-output", str(transcript_path),
        "--language", args.language,
        "--parakeet-model", PARAKEET_MODEL_ID,
        "--whisper-model", WHISPER_FALLBACK_MODEL,
    ], desc="Transcribe speech (ASR)")

    raw = json.loads(transcript_path.read_text(encoding="utf-8"))
    script_items = []
    for idx, seg in enumerate(raw.get("segments", []), start=1):
        script_items.append({
            "id": f"seg-{idx:04d}",
            "start_ms": round(float(seg["start"]) * 1000),
            "end_ms": round(float(seg["end"]) * 1000),
            "source_text": seg["text"].strip(),
            "zh_text": "",
        })
    script_path = work_dir / "script.json"
    script_path.write_text(json.dumps(script_items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[prepare] Done! Transcript saved to {script_path} ({len(script_items)} segments):")
    for it in script_items:
        print(f"  {it['id']} [{it['start_ms']/1000:.2f}s->{it['end_ms']/1000:.2f}s]: {it['source_text']}")
    return 0


def cmd_translate(args: argparse.Namespace) -> int:
    work_dir = args.work_dir.expanduser().resolve()
    script_path = work_dir / "script.json"
    items = json.loads(script_path.read_text(encoding="utf-8"))

    source_block = "\n".join(
        f"{it['id']} ({(it['end_ms']-it['start_ms'])/1000:.1f}s): {it['source_text']}" for it in items
    )
    prompt = (
        "你是专业短视频中文配音译者。请把下面每句英文台词翻译为自然、地道、口语化的简体中文配音稿：\n"
        "1. 结合上下文准确翻译专有名词，不要直译生硬。\n"
        "2. 控制每句中文字数大致匹配括号里的原句时长（约每秒 4~5 个中文字），方便配音不赶嘴。\n"
        "3. 尽量不要残留英文单词。\n"
        "4. 只返回一个合法 JSON 对象，键为 seg-XXXX，值为中文配音文本。\n\n"
        f"{source_block}"
    )
    req_body = json.dumps({
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/chat/completions",
        data=req_body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    mapping = json.loads(data["choices"][0]["message"]["content"])
    for it in items:
        if it["id"] in mapping and isinstance(mapping[it["id"]], str):
            it["zh_text"] = mapping[it["id"]].strip()
    script_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[translate] Updated {script_path} via Ollama ({args.model})")
    return 0


def _pick_best_speaker_reference(work_dir: Path, items: list[dict[str, Any]]) -> Path:
    ref_path = work_dir / "speaker_ref.wav"
    best = None
    best_score = 1e9
    for it in items:
        dur_s = (it["end_ms"] - it["start_ms"]) / 1000.0
        if 3.5 <= dur_s <= 12.0:
            score = abs(dur_s - 7.0)
            if score < best_score:
                best_score = score
                best = it
    if best is None:
        best = max(items, key=lambda x: x["end_ms"] - x["start_ms"])

    start_s = best["start_ms"] / 1000.0
    dur_s = min(10.0, max(2.0, (best["end_ms"] - best["start_ms"]) / 1000.0))
    _run([
        str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
        "-i", str(work_dir / "vocals.wav"),
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(ref_path),
    ], desc=f"Extract speaker voice reference ({best['id']}, {dur_s:.1f}s)")
    return ref_path


def _wav_duration_ms(path: Path) -> int:
    proc = subprocess.run(
        [str(FFPROBE), "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return round(float(proc.stdout.strip()) * 1000)


def _mix_audio(work_dir: Path, items: list[dict[str, Any]], media_info: dict[str, Any]) -> list[dict[str, Any]]:
    clips_dir = work_dir / "clips"
    adj_dir = work_dir / "clips_adjusted"
    adj_dir.mkdir(parents=True, exist_ok=True)
    video_dur_ms = round(float(media_info["duration"]) * 1000)

    timeline: list[dict[str, Any]] = []
    prev_end_ms = 0

    for idx, it in enumerate(items):
        clip_wav = clips_dir / f"{it['id']}.wav"
        raw_ms = _wav_duration_ms(clip_wav)
        desired_start = max(prev_end_ms + 80 if idx > 0 else 0, int(it["start_ms"]))
        next_start = int(items[idx + 1]["start_ms"]) - 80 if idx + 1 < len(items) else video_dur_ms
        avail_ms = max(400, next_start - desired_start)

        tempo = 1.0
        if raw_ms > avail_ms:
            tempo = min(1.25, raw_ms / avail_ms)

        adj_wav = adj_dir / f"{it['id']}.wav"
        if tempo > 1.02:
            _run([
                str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(clip_wav),
                "-filter:a", f"atempo={tempo:.4f},aresample=44100",
                "-ac", "2", "-c:a", "pcm_f32le", str(adj_wav),
            ], desc=f"Time-fit {it['id']} ({tempo:.2f}x)")
        else:
            _run([
                str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(clip_wav), "-ar", "44100", "-ac", "2", "-c:a", "pcm_f32le", str(adj_wav),
            ], desc=f"Resample {it['id']}")

        placed_dur = _wav_duration_ms(adj_wav)
        placed_end = min(video_dur_ms, desired_start + placed_dur)
        prev_end_ms = placed_end

        timeline.append({
            "id": it["id"],
            "source_text": it["source_text"],
            "zh_text": it["zh_text"],
            "clip_path": str(clip_wav),
            "adjusted_path": str(adj_wav),
            "raw_duration_ms": raw_ms,
            "placed_start_ms": desired_start,
            "placed_end_ms": placed_end,
            "tempo": round(tempo, 3),
        })

    bg_wav = work_dir / "background.wav"
    inputs = ["-i", str(bg_wav)]
    filter_parts = []
    voice_labels = []
    for i, t in enumerate(timeline, start=1):
        inputs.extend(["-i", t["adjusted_path"]])
        delay = t["placed_start_ms"]
        lbl = f"v{i}"
        filter_parts.append(f"[{i}:a]adelay={delay}|{delay},apad=whole_dur={media_info['duration']}[{lbl}]")
        voice_labels.append(f"[{lbl}]")

    n_voices = len(voice_labels)
    filter_parts.append(f"{''.join(voice_labels)}amix=inputs={n_voices}:duration=first:normalize=0[dub]")
    filter_parts.append("[0:a]volume=0.65[bgm]")
    filter_parts.append("[bgm][dub]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[out]")

    mixed_wav = work_dir / "mixed_audio.wav"
    _run([
        str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
        *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[out]", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        str(mixed_wav),
    ], desc="Mix dubbed speech + BGM (-14 LUFS)")

    (work_dir / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    return timeline


def cmd_tts(args: argparse.Namespace) -> int:
    work_dir = args.work_dir.expanduser().resolve()
    media_info = json.loads((work_dir / "media_info.json").read_text(encoding="utf-8"))
    items = json.loads((work_dir / "script.json").read_text(encoding="utf-8"))

    missing = [it["id"] for it in items if not it.get("zh_text", "").strip()]
    if missing:
        raise ValueError(f"Empty zh_text for segments: {missing}. Fill script.json or run 'translate' first.")

    ref_wav = _pick_best_speaker_reference(work_dir, items)
    clips_dir = work_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    target_ids = set(args.only.split(",")) if args.only else None
    to_synth = []
    for it in items:
        out_wav = clips_dir / f"{it['id']}.wav"
        if target_ids is not None and it["id"] not in target_ids:
            continue
        if target_ids is None and out_wav.is_file() and not args.force:
            continue
        to_synth.append({
            "id": it["id"],
            "text": it["zh_text"].strip(),
            "reference_path": str(ref_wav),
            "output_path": str(out_wav),
        })

    if to_synth:
        req_path = work_dir / "tts_request.json"
        req_path.write_text(json.dumps({"clips": to_synth}, ensure_ascii=False, indent=2), encoding="utf-8")
        _run([
            str(ML_PYTHON), str(AUDIO_WORKERS), "tts",
            "--model-path", str(VOXCPM_MODEL),
            "--request-path", str(req_path),
            "--device", args.device,
        ], desc=f"Synthesize {len(to_synth)} clips with VoxCPM2 (isolated voice clone)")

    _mix_audio(work_dir, items, media_info)
    return 0


def cmd_subtitle(args: argparse.Namespace) -> int:
    work_dir = args.work_dir.expanduser().resolve()
    media_info = json.loads((work_dir / "media_info.json").read_text(encoding="utf-8"))
    timeline = json.loads((work_dir / "timeline.json").read_text(encoding="utf-8"))

    align_req = {
        "language": "Chinese",
        "clips": [{"id": t["id"], "audio_path": t["clip_path"], "text": t["zh_text"]} for t in timeline],
    }
    align_req_path = work_dir / "align_request.json"
    align_out_path = work_dir / "aligned.json"
    align_req_path.write_text(json.dumps(align_req, ensure_ascii=False, indent=2), encoding="utf-8")

    _run([
        str(ML_PYTHON), str(AUDIO_WORKERS), "align",
        "--model-path", str(ALIGNER_MODEL),
        "--request-path", str(align_req_path),
        "--output-path", str(align_out_path),
        "--device", getattr(args, "align_device", args.device),
    ], desc="Force-align Chinese subtitles (Qwen3-ForcedAligner)")

    aligned_data = json.loads(align_out_path.read_text(encoding="utf-8"))
    aligned_by_id = {c["id"]: c.get("words", []) for c in aligned_data.get("clips", [])}

    cards = build_subtitle_cards(
        timeline, aligned_by_id, media_info,
        bilingual=args.bilingual,
        max_chars_override=args.max_chars,
    )
    (work_dir / "subtitle_cards.json").write_text(json.dumps(cards, ensure_ascii=False, indent=2), encoding="utf-8")
    write_ass_and_srt(
        cards, media_info,
        work_dir / "subtitles.ass",
        work_dir / "subtitles.srt",
        bilingual=args.bilingual,
    )
    print(f"[subtitle] Generated {len(cards)} safe-width subtitle cards -> subtitles.ass / subtitles.srt")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    work_dir = args.work_dir.expanduser().resolve()
    media_info = json.loads((work_dir / "media_info.json").read_text(encoding="utf-8"))
    src_video = Path(media_info["source_video"])
    mixed_wav = work_dir / "mixed_audio.wav"
    ass_path = work_dir / "subtitles.ass"
    out_mp4 = args.output.expanduser().resolve() if args.output else (work_dir / "final.mp4")

    ass_esc = str(ass_path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    _run([
        str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src_video),
        "-i", str(mixed_wav),
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", f"ass='{ass_esc}'",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
        str(out_mp4),
    ], desc=f"Render final video -> {out_mp4.name}")
    return 0


def cmd_qa(args: argparse.Namespace) -> int:
    work_dir = args.work_dir.expanduser().resolve()
    final_mp4 = args.video.expanduser().resolve() if args.video else (work_dir / "final.mp4")
    report = run_qa(work_dir, final_mp4, bilingual=args.bilingual)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    cmd_tts(args)
    cmd_subtitle(args)
    cmd_render(args)
    cmd_qa(args)
    return 0


def main() -> int:
    dev = default_device()
    parser = argparse.ArgumentParser(description="dub-studio portable local AI dubbing + subtitle + QA pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Check local runtimes, libass FFmpeg, and model availability")

    p1 = sub.add_parser("prepare", help="Extract audio, separate vocals/BGM, transcribe speech")
    p1.add_argument("video", type=Path)
    p1.add_argument("--out", type=Path, required=True)
    p1.add_argument("--language", default="en")
    p1.add_argument("--device", default=dev)

    p2 = sub.add_parser("translate", help="Auto-translate script.json via local Ollama")
    p2.add_argument("work_dir", type=Path)
    p2.add_argument("--model", default=OLLAMA_DEFAULT_MODEL)

    p3 = sub.add_parser("tts", help="Synthesize Chinese speech (VoxCPM2 isolated clone) + mix with BGM")
    p3.add_argument("work_dir", type=Path)
    p3.add_argument("--only", help="Comma-separated segment IDs to re-synthesize (e.g. seg-0003)")
    p3.add_argument("--force", action="store_true")
    p3.add_argument("--device", default=dev)

    p4 = sub.add_parser("subtitle", help="Force-align Chinese audio and generate safe-width ASS/SRT")
    p4.add_argument("work_dir", type=Path)
    p4.add_argument("--bilingual", action="store_true")
    p4.add_argument("--max-chars", type=int, default=None)
    p4.add_argument("--device", default="cpu")

    p5 = sub.add_parser("render", help="Burn ASS subtitles and mux mixed audio into final MP4")
    p5.add_argument("work_dir", type=Path)
    p5.add_argument("--output", type=Path, default=None)

    p6 = sub.add_parser("qa", help="Run deterministic QA checks and extract visual inspection frames")
    p6.add_argument("work_dir", type=Path)
    p6.add_argument("--video", type=Path, default=None)
    p6.add_argument("--bilingual", action="store_true")

    p7 = sub.add_parser("build", help="Run tts -> subtitle -> render -> qa end-to-end")
    p7.add_argument("work_dir", type=Path)
    p7.add_argument("--only", default=None)
    p7.add_argument("--force", action="store_true")
    p7.add_argument("--bilingual", action="store_true")
    p7.add_argument("--max-chars", type=int, default=None)
    p7.add_argument("--output", type=Path, default=None)
    p7.add_argument("--video", type=Path, default=None)
    p7.add_argument("--device", default=dev)
    p7.add_argument("--align-device", default="cpu")

    args = parser.parse_args()
    dispatch = {
        "doctor": cmd_doctor,
        "prepare": cmd_prepare,
        "translate": cmd_translate,
        "tts": cmd_tts,
        "subtitle": cmd_subtitle,
        "render": cmd_render,
        "qa": cmd_qa,
        "build": cmd_build,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
