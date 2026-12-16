#!/usr/bin/env bash
set -euo pipefail

# One-command installer for dub-studio (macOS Apple Silicon & Linux/CUDA)
DUB_STUDIO_HOME="${DUB_STUDIO_HOME:-$HOME/.dub-studio}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "==> Installing dub-studio into: $DUB_STUDIO_HOME"
mkdir -p "$DUB_STUDIO_HOME/models"

if ! command -v uv >/dev/null 2>&1; then
  echo "[ERROR] 'uv' is required. Install it via: curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

# 1. Create main ML venv (PyTorch + Demucs + VoxCPM2 + Qwen3-ForcedAligner)
echo "==> Creating ML Python environment (.venv)..."
uv venv "$DUB_STUDIO_HOME/.venv" --python 3.12
uv pip install --python "$DUB_STUDIO_HOME/.venv/bin/python" \
  torch torchaudio demucs voxcpm transformers librosa soundfile numpy huggingface-hub

# 2. Install ASR engine
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [[ "$OS_NAME" == "Darwin" && "$ARCH_NAME" == "arm64" ]]; then
  echo "==> Apple Silicon detected: installing parakeet-mlx into .venv-asr..."
  uv venv "$DUB_STUDIO_HOME/.venv-asr" --python 3.11
  uv pip install --python "$DUB_STUDIO_HOME/.venv-asr/bin/python" parakeet-mlx faster-whisper
else
  echo "==> Installing faster-whisper into .venv..."
  uv pip install --python "$DUB_STUDIO_HOME/.venv/bin/python" faster-whisper
fi

# 3. Check FFmpeg with libass
echo "==> Checking FFmpeg (libass support)..."
if ! python3 "$SCRIPT_DIR/dub_studio.py" doctor; then
  echo ""
  echo "[ACTION NEEDED] Please install an FFmpeg build with libass enabled:"
  echo "  macOS:  brew install ffmpeg"
  echo "  Ubuntu: sudo apt-get install ffmpeg libass-dev"
  exit 1
fi

echo ""
echo "==> Setup complete! Models will auto-download from Hugging Face on first run."
echo "    Verify anytime with: python3 $SCRIPT_DIR/dub_studio.py doctor"
