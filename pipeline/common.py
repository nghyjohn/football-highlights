"""
Cross-platform runtime helpers for the football & goalkeeping analytics pipeline.

Auto-detects:
  - PyTorch accelerator (CUDA GPU -> Apple MPS -> CPU)
  - FFmpeg H.264 encoder (h264_nvenc -> h264_videotoolbox -> libx264)
  - Local model directory (env FOOTBALL_MODELS_DIR or <repo>/models)
"""

import os
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def get_models_dir() -> Path:
    """Return directory for downloaded ML weights (created on demand)."""
    env_dir = os.environ.get("FOOTBALL_MODELS_DIR")
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
    else:
        p = REPO_ROOT / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_model_path(filename: str) -> str:
    """Return path to a model weight file, falling back to filename for auto-download."""
    candidate = get_models_dir() / filename
    if candidate.exists():
        return str(candidate)
    # Also allow weights placed directly in current working directory
    cwd_candidate = Path.cwd() / filename
    if cwd_candidate.exists():
        return str(cwd_candidate)
    return filename


def select_torch_device() -> str:
    """Select fastest available PyTorch compute device: cuda -> mps -> cpu."""
    override = os.environ.get("FOOTBALL_DEVICE", "").strip().lower()
    if override in {"cuda", "mps", "cpu"}:
        return override
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


_CACHED_ENCODER = None


def detect_h264_encoder() -> list[str]:
    """
    Detect fastest working FFmpeg H.264 video encoder flags on the current OS/hardware.
    Returns encoder flags without bitrate (caller appends '-b:v' or '-crf' as needed).
    """
    global _CACHED_ENCODER
    if _CACHED_ENCODER is not None:
        return list(_CACHED_ENCODER)

    override = os.environ.get("FOOTBALL_H264_ENCODER", "").strip()
    if override:
        _CACHED_ENCODER = ["-c:v", override]
        return list(_CACHED_ENCODER)

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        _CACHED_ENCODER = ["-c:v", "libx264", "-preset", "veryfast"]
        return list(_CACHED_ENCODER)

    try:
        out = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        ).stdout
    except Exception:
        out = ""

    # Probe hardware encoders cleanly on a tiny synthetic frame before trusting them
    for enc, extra in [
        ("h264_videotoolbox", []),
        ("h264_nvenc", ["-preset", "p4"]),
    ]:
        if enc in out:
            try:
                probe = subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=black:s=64x64:d=0.1",
                        "-c:v",
                        enc,
                        *extra,
                        "-f",
                        "null",
                        "-",
                    ],
                    capture_output=True,
                    check=False,
                    timeout=10,
                )
                if probe.returncode == 0:
                    _CACHED_ENCODER = ["-c:v", enc, *extra]
                    return list(_CACHED_ENCODER)
            except Exception:
                continue

    _CACHED_ENCODER = ["-c:v", "libx264", "-preset", "veryfast"]
    return list(_CACHED_ENCODER)


def build_h264_args(bitrate: str = "16M") -> list[str]:
    """Return portable FFmpeg H.264 output encoding flags."""
    enc = detect_h264_encoder()
    return [*enc, "-b:v", bitrate, "-pix_fmt", "yuv420p"]
