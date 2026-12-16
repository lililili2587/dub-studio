"""Standalone ML worker scripts for dub-studio:
- separate: Demucs htdemucs vocals/BGM separation (supports local checkpoint or pip demucs)
- tts: VoxCPM2 isolated voice-cloning mode (reference_wav_path ONLY, zero cross-lingual leakage)
- align: Qwen3-ForcedAligner-0.6B word/char timestamps on synthesized Chinese audio
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def _cmd_separate(args: argparse.Namespace) -> int:
    if args.demucs_submodule and args.demucs_submodule.is_dir():
        sys.path.insert(0, str(args.demucs_submodule))
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.apply import apply_model

    if args.model_path and args.model_path.is_file():
        from demucs.states import load_model
        package = torch.load(args.model_path, map_location="cpu", weights_only=False)
        model = load_model(package).eval()
    else:
        from demucs.pretrained import get_model
        model = get_model("htdemucs").eval()

    samples, rate = sf.read(args.audio_path, dtype="float32", always_2d=True)
    if rate != model.samplerate or samples.shape[1] != model.audio_channels:
        raise ValueError(f"Expected {model.samplerate}Hz {model.audio_channels}ch, got {rate}Hz {samples.shape[1]}ch")

    waveform = torch.from_numpy(samples.T.copy())
    reference = waveform.mean(0)
    mean, std = reference.mean(), reference.std()
    if not torch.isfinite(std) or std <= 0:
        raise ValueError("Audio has no signal")

    normalized = (waveform - mean) / std
    with torch.inference_mode():
        sources = apply_model(
            model, normalized[None], device=args.device, shifts=1,
            split=True, overlap=0.25, progress=False, num_workers=0,
        )[0]
    sources = sources.cpu() * std + mean
    vocals_idx = model.sources.index("vocals")
    vocals = sources[vocals_idx].numpy().T
    background = sum(s for i, s in enumerate(sources) if i != vocals_idx).numpy().T
    sf.write(args.vocals_path, vocals, rate, subtype="FLOAT")
    sf.write(args.background_path, background, rate, subtype="FLOAT")
    print(f"[separate] wrote {args.vocals_path} and {args.background_path}", flush=True)
    return 0


def _configure_audio_vae(tts_model) -> None:
    vae = getattr(tts_model, "audio_vae", None)
    if vae is None:
        return
    import torch

    vae.encoder.cpu()
    encode = vae.encode

    def encode_reference(audio_data, sample_rate):
        return encode(audio_data.cpu(), sample_rate)

    vae.encode = encode_reference
    decode = vae.decode
    native_stream = vae.streaming_decode

    @contextmanager
    def streaming_decode():
        with native_stream() as decoder:
            vae.decode = decode
            try:
                yield decoder
            finally:
                vae.decode = decode_waveform

    def decode_waveform(z, sr_cond=None):
        if z.shape[-1] <= 64:
            return decode(z, sr_cond).cpu()
        with streaming_decode():
            chunks = [decode(chunk, sr_cond).cpu() for chunk in z.split(64, dim=-1)]
        return torch.cat(chunks, dim=-1)

    vae.decode = decode_waveform
    vae.streaming_decode = streaming_decode


def _cmd_tts(args: argparse.Namespace) -> int:
    local_only = args.model_path.is_dir()
    if local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import numpy as np
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM

    request = json.loads(args.request_path.read_text(encoding="utf-8"))
    clips = request["clips"]

    model_source = str(args.model_path) if local_only else "openbmb/VoxCPM2"
    model = VoxCPM.from_pretrained(
        model_source, local_files_only=local_only, load_denoiser=False,
        optimize=False, device=args.device,
    )
    _configure_audio_vae(model.tts_model)
    sample_rate = int(model.tts_model.sample_rate)
    print(f"[tts] VoxCPM2 loaded on {args.device} (sr={sample_rate}), {len(clips)} clips", flush=True)

    for idx, clip in enumerate(clips, start=1):
        output = Path(clip["output_path"])
        output.parent.mkdir(parents=True, exist_ok=True)
        # Isolated voice-cloning mode: reference_wav_path ONLY (no English prompt_text!)
        waveform = np.asarray(model.generate(
            text=clip["text"],
            reference_wav_path=clip["reference_path"],
            max_len=1024,
            normalize=True,
            denoise=False,
            retry_badcase=True,
            retry_badcase_max_times=3,
        ))
        waveform = np.clip(waveform, -1.0, 1.0)
        with TemporaryDirectory(prefix=".vox-", dir=output.parent) as tmp:
            staged = Path(tmp) / "clip.wav"
            sf.write(staged, waveform, sample_rate, format="WAV", subtype="PCM_16")
            os.replace(staged, output)
        gc.collect()
        if args.device == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        dur = len(waveform) / sample_rate
        print(f"[tts] ({idx}/{len(clips)}) {clip['id']} -> {dur:.2f}s | {clip['text']}", flush=True)

    return 0


def _cmd_align(args: argparse.Namespace) -> int:
    local_only = args.model_path.is_dir()
    if local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import librosa
    import soundfile as sf
    import torch
    from transformers import AutoModelForTokenClassification, AutoProcessor

    request = json.loads(args.request_path.read_text(encoding="utf-8"))
    model_source = str(args.model_path) if local_only else "Qwen/Qwen3-ForcedAligner-0.6B"
    processor = AutoProcessor.from_pretrained(model_source, local_files_only=local_only)
    model = AutoModelForTokenClassification.from_pretrained(
        model_source, local_files_only=local_only, dtype=torch.float32,
    ).to(args.device).eval()

    results = []
    with torch.inference_mode():
        for clip in request["clips"]:
            samples, rate = sf.read(clip["audio_path"], dtype="float32", always_2d=True)
            audio = librosa.resample(samples.mean(axis=1), orig_sr=rate, target_sr=16000)
            inputs, words = processor.prepare_forced_aligner_inputs(
                audio=audio, transcript=clip["text"], language=request.get("language", "Chinese"),
                return_tensors="pt",
            )
            inputs = inputs.to(args.device, dtype=model.dtype)
            output = model(**inputs)
            aligned = processor.decode_forced_alignment(
                output.logits, inputs["input_ids"], words, model.config.timestamp_token_id,
            )
            results.append({"id": clip["id"], "words": aligned[0]})
    args.output_path.write_text(
        json.dumps({"clips": results}, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"[align] aligned {len(results)} clips -> {args.output_path}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sep = sub.add_parser("separate")
    p_sep.add_argument("--demucs-submodule", type=Path, default=None)
    p_sep.add_argument("--model-path", type=Path, default=None)
    p_sep.add_argument("--audio-path", type=Path, required=True)
    p_sep.add_argument("--vocals-path", type=Path, required=True)
    p_sep.add_argument("--background-path", type=Path, required=True)
    p_sep.add_argument("--device", default="cpu")

    p_tts = sub.add_parser("tts")
    p_tts.add_argument("--model-path", type=Path, required=True)
    p_tts.add_argument("--request-path", type=Path, required=True)
    p_tts.add_argument("--device", default="cpu")

    p_aln = sub.add_parser("align")
    p_aln.add_argument("--model-path", type=Path, required=True)
    p_aln.add_argument("--request-path", type=Path, required=True)
    p_aln.add_argument("--output-path", type=Path, required=True)
    p_aln.add_argument("--device", default="cpu")

    args = parser.parse_args()
    if args.cmd == "separate":
        return _cmd_separate(args)
    if args.cmd == "tts":
        return _cmd_tts(args)
    if args.cmd == "align":
        return _cmd_align(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
