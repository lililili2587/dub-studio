---
name: dub-studio
description: >-
  End-to-end local AI video dubbing, safe-width Chinese ASS subtitling, and visual/deterministic QA
  workflow (Demucs + Parakeet TDT v3 MLX / faster-whisper + VoxCPM2 isolated voice cloning +
  Qwen3-ForcedAligner + libass FFmpeg). Use whenever the user asks to dub, translate, add subtitles
  to, or QA-check a video (视频配音 / 加字幕 / 中文字幕压制 / 用 dub-studio 处理视频).
---

# dub-studio Local Video Dubbing & Subtitling Workflow

Orchestrate [dub_studio.py](./scripts/dub_studio.py) using a **Generate → Evaluate → Repair** loop
so every delivered video has clean Chinese dubbing, non-overflowing subtitles, and verified visual framing.

## First-Time Setup & Environment Check

Run `doctor` first to verify FFmpeg (`libass`), Python runtimes, and models:

```bash
python3 ./scripts/dub_studio.py doctor
```

If dependencies are not installed yet, run the one-command installer:

```bash
bash ./scripts/setup.sh
```

> All scripts auto-detect `~/.dub-studio` (or `$DUB_STUDIO_HOME`), reuse existing local YouDub models
> if present, auto-select `mps`/`cuda`/`cpu`, and pick a `libass`-enabled `ffmpeg` (never use a
> Conda FFmpeg without `ass`/`subtitles` filters).

## Key Engineering Invariants

- **ASR**: Uses **Parakeet TDT 0.6B v3 (MLX)** on Apple Silicon for English/European languages (fast, no silence hallucinations), with automatic fallback to `faster-whisper` for CJK or non-Apple Silicon machines.
- **Voice Cloning**: Uses **VoxCPM2** in **isolated voice-cloning mode (`reference_wav_path` only)** with a single 4–10s speaker reference and `retry_badcase=True` — never pass English `prompt_text` for Chinese dubbing, which causes Chinese/English code-switching.
- **Forced Alignment**: Uses **Qwen3-ForcedAligner-0.6B** on `cpu` to align Chinese subtitle cards directly to the synthesized Chinese audio.
- **Orientation-Aware Subtitles** (`scripts/config.py`):
  - **Portrait (9:16)**: `max_chars_per_line = 12`, `margin_v_ratio = 0.18` (clears Douyin/RedNote/Reels bottom UI).
  - **Landscape (16:9)**: `max_chars_per_line = 20`, `margin_v_ratio = 0.065`.
  - **Default style**: Pure Chinese bold white with dark outline/shadow; pass `--bilingual` only when requested.

## Standard Pipeline Steps

1. **Prepare (Separate + Transcribe)**
   ```bash
   python3 ./scripts/dub_studio.py prepare "<video_path>" --out "<work_dir>"
   ```
   Produces `media_info.json`, `vocals.wav`, `background.wav`, `transcript.json`, and draft `script.json`.

2. **Translate & Polish `script.json`**
   - **Default (highest quality)**: Inspect `script.json`, fix any ASR proper-noun typos, and write natural spoken Chinese into `zh_text` targeting ~4–5 Chinese chars/sec to match each segment's duration. Avoid stray English words in pure-Chinese mode.
   - **Optional offline auto-translate via Ollama**:
     ```bash
     python3 ./scripts/dub_studio.py translate "<work_dir>" --model qwen4:35b-a3b
     ```

3. **Build (TTS → Align → Subtitle → Render → QA)**
   ```bash
   python3 ./scripts/dub_studio.py build "<work_dir>"
   ```
   Add `--bilingual` or `--max-chars N` if requested. Produces `final.mp4`, `subtitles.ass`, `subtitles.srt`, `qa_report.json`, and `qa_frames/*.png`.

4. **Mandatory AI QA & Visual Inspection**
   - Read `<work_dir>/qa_report.json`: confirm `error_count == 0`, `max_visual_width <= width_limit`, and clean audio loudness (`true_peak_dbfs <= -0.2`).
   - Read `<work_dir>/subtitles.srt`: check every line for unnatural Chinese phrase breaks or typos.
   - **Visually inspect every extracted frame** in `<work_dir>/qa_frames/*.png` using `read_file`: verify zero horizontal overflow, clean contrast, safe vertical placement, and no overlap with burned-in source graphics/text.

5. **Targeted Repair (Never Redo Everything)**
   - **Single sentence voice fix**: Edit `zh_text` in `script.json`, then run:
     ```bash
     python3 ./scripts/dub_studio.py tts "<work_dir>" --only seg-0003
     ```
     followed by `subtitle` → `render` → `qa`.
   - **Subtitle phrasing / layout fix only**: Edit `script.json` or `scripts/subtitles.py`, then re-run `subtitle` → `render` → `qa` (skips TTS, finishes in ~15s).
