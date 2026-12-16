"""Portable configuration & auto-discovery for dub-studio.

Zero hardcoded user paths:
- Uses $DUB_STUDIO_HOME (default: ~/.dub-studio) for standalone venv & models.
- Automatically detects and reuses existing local models/runtimes (e.g. YouDub-Desktop
  or parakeet-asr) if present, so users never download duplicates.
- Automatically selects best compute device (mps / cuda / cpu) and system CJK font.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
SKILL_ROOT = SCRIPTS_DIR.parent
HOME = Path.home()

STUDIO_HOME = Path(os.environ.get("DUB_STUDIO_HOME", str(HOME / ".dub-studio"))).expanduser().resolve()
MODELS_DIR = STUDIO_HOME / "models"


def _ffmpeg_has_libass(ffmpeg_bin: Path) -> bool:
    if not ffmpeg_bin.is_file():
        return False
    try:
        proc = subprocess.run(
            [str(ffmpeg_bin), "-hide_banner", "-filters"],
            capture_output=True, text=True, timeout=5,
        )
        return " ass " in proc.stdout or " subtitles " in proc.stdout
    except Exception:
        return False


def find_ffmpeg() -> Path:
    env_ff = os.environ.get("DUB_STUDIO_FFMPEG", "").strip()
    candidates: list[Path] = []
    if env_ff:
        candidates.append(Path(env_ff).expanduser())
    candidates.extend([
        STUDIO_HOME / "bin" / "ffmpeg",
        Path("/opt/homebrew/bin/ffmpeg"),
        Path("/usr/local/bin/ffmpeg"),
        HOME / "Movies" / "YouDub" / "runtime" / "ffmpeg" / "ffmpeg",
        HOME / "Videos" / "YouDub" / "runtime" / "ffmpeg" / "ffmpeg",
    ])
    which_ff = shutil.which("ffmpeg")
    if which_ff:
        candidates.append(Path(which_ff))

    for c in candidates:
        if _ffmpeg_has_libass(c):
            return c.resolve()
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return Path("ffmpeg")


def find_ffprobe(ffmpeg_path: Path) -> Path:
    sibling = ffmpeg_path.with_name("ffprobe.exe" if sys.platform == "win32" else "ffprobe")
    if sibling.is_file():
        return sibling
    which_fp = shutil.which("ffprobe")
    return Path(which_fp) if which_fp else Path("ffprobe")


def _first_existing(candidates: list[Path]) -> Path:
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def default_device() -> str:
    env_dev = os.environ.get("DUB_STUDIO_DEVICE", "").strip()
    if env_dev:
        return env_dev
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "mps"
    return "cuda" if shutil.which("nvidia-smi") else "cpu"


def default_font_name() -> str:
    env_font = os.environ.get("DUB_STUDIO_FONT", "").strip()
    if env_font:
        return env_font
    if sys.platform == "darwin":
        return "Hiragino Sans GB"
    if sys.platform == "win32":
        return "Microsoft YaHei"
    return "Noto Sans CJK SC"


def _venv_python(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


FFMPEG = find_ffmpeg()
FFPROBE = find_ffprobe(FFMPEG)

# Main ML Python (PyTorch + Demucs + VoxCPM2 + Qwen3-ForcedAligner)
ML_PYTHON = _first_existing([
    Path(os.environ["DUB_STUDIO_PYTHON"]).expanduser() if os.environ.get("DUB_STUDIO_PYTHON") else Path("/__unset__"),
    _venv_python(STUDIO_HOME / ".venv"),
    _venv_python(HOME / "Movies" / "YouDub" / "runtime" / "venv"),
    _venv_python(HOME / "Videos" / "YouDub" / "runtime" / "venv"),
    Path(sys.executable),
])

# Parakeet MLX Python (Apple Silicon fast ASR)
ASR_PYTHON = _first_existing([
    Path(os.environ["DUB_STUDIO_ASR_PYTHON"]).expanduser() if os.environ.get("DUB_STUDIO_ASR_PYTHON") else Path("/__unset__"),
    _venv_python(STUDIO_HOME / ".venv-asr"),
    _venv_python(STUDIO_HOME / ".venv"),
    _venv_python(HOME / ".gemini" / "antigravity" / "scratch" / "parakeet-asr" / ".venv"),
    ML_PYTHON,
])

# Local model paths (standalone ~/.dub-studio/models first, fallback to existing YouDub models, or HF repo ID)
DEMUCS_MODEL = _first_existing([
    MODELS_DIR / "demucs" / "955717e8-8726e21a.th",
    HOME / "Movies" / "YouDub" / "models" / "demucs" / "955717e8-8726e21a.th",
    HOME / "Videos" / "YouDub" / "models" / "demucs" / "955717e8-8726e21a.th",
])

DEMUCS_SUBMODULE = _first_existing([
    Path("/Applications/YouDub.app/Contents/Resources/submodule/demucs"),
    STUDIO_HOME / "demucs",
])

VOXCPM_MODEL = _first_existing([
    MODELS_DIR / "voxcpm" / "VoxCPM2",
    HOME / "Movies" / "YouDub" / "models" / "voxcpm" / "VoxCPM2",
    HOME / "Videos" / "YouDub" / "models" / "voxcpm" / "VoxCPM2",
])

ALIGNER_MODEL = _first_existing([
    MODELS_DIR / "qwen3-forced-aligner" / "Qwen3-ForcedAligner-0.6B-hf",
    HOME / "Movies" / "YouDub" / "models" / "qwen3-forced-aligner" / "Qwen3-ForcedAligner-0.6B-hf",
    HOME / "Videos" / "YouDub" / "models" / "qwen3-forced-aligner" / "Qwen3-ForcedAligner-0.6B-hf",
])

PARAKEET_MODEL_ID = os.environ.get("DUB_STUDIO_PARAKEET_MODEL", "mlx-community/parakeet-tdt-0.6b-v3")
WHISPER_FALLBACK_MODEL = os.environ.get("DUB_STUDIO_WHISPER_MODEL", "large-v3-turbo")

OLLAMA_BASE_URL = os.environ.get("DUB_STUDIO_OLLAMA_URL", "http://127.0.0.1:11434/v1")
OLLAMA_DEFAULT_MODEL = os.environ.get("DUB_STUDIO_OLLAMA_MODEL", "qwen4:35b-a3b")

# Subtitle typography & safety limits by orientation
_FONT = default_font_name()
SUBTITLE_PRESETS = {
    "portrait": {
        "font_name": _FONT,
        "font_size_ratio": 0.036,
        "secondary_ratio": 0.021,
        "max_chars_per_line": 12,
        "max_lines": 1,
        "margin_lr_ratio": 0.08,
        "margin_v_ratio": 0.18,       # clears Douyin/RedNote/Reels bottom UI
        "outline": 3.5,
        "shadow": 1.5,
    },
    "landscape": {
        "font_name": _FONT,
        "font_size_ratio": 0.052,
        "secondary_ratio": 0.030,
        "max_chars_per_line": 20,
        "max_lines": 1,
        "margin_lr_ratio": 0.07,
        "margin_v_ratio": 0.065,
        "outline": 3.0,
        "shadow": 1.5,
    },
    "square": {
        "font_name": _FONT,
        "font_size_ratio": 0.046,
        "secondary_ratio": 0.026,
        "max_chars_per_line": 16,
        "max_lines": 1,
        "margin_lr_ratio": 0.07,
        "margin_v_ratio": 0.09,
        "outline": 3.0,
        "shadow": 1.5,
    },
}
