#!/usr/bin/env bash
set -euo pipefail

# One-command environment bootstrap for Antigravity Cloud (Linux), macOS, or WSL.
# Usage: ./scripts/bootstrap_cloud.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Bootstrapping Football & Goalkeeping Analytics Environment ==="

# 1. Check FFmpeg (install via apt on Debian/Ubuntu cloud containers if missing)
if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    echo "Installing ffmpeg..."
    sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg
  else
    echo "Warning: ffmpeg not found. Install it (e.g. brew install ffmpeg or winget install Gyan.FFmpeg)."
  fi
fi

# 2. Create virtual environment
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip -q

# 3. Install PyTorch matching available hardware (CUDA GPU -> Apple MPS -> lightweight CPU wheel)
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "Detected NVIDIA GPU — installing standard CUDA-enabled requirements..."
  pip install -r requirements.txt
elif [ "$(uname -s)" = "Darwin" ]; then
  echo "Detected macOS — installing Apple Silicon / MPS requirements..."
  pip install -r requirements.txt
else
  echo "Detected CPU-only Linux cloud container — installing lightweight CPU PyTorch + requirements..."
  pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
fi

# 4. Install yt-dlp (for analyzing YouTube match URLs) + dev/QA tools
pip install -q yt-dlp pytest

# 5. Pre-create local model cache dir
mkdir -p models

# 6. Verify environment cleanly
python -c "
import cv2, numpy, torch
from pipeline.common import select_torch_device, detect_h264_encoder
print('Python OK | OpenCV:', cv2.__version__, '| PyTorch:', torch.__version__,
      '| Device:', select_torch_device(), '| H264 Encoder:', ' '.join(detect_h264_encoder()))
"
echo "Bootstrap complete! Activate with: source .venv/bin/activate"
