#!/usr/bin/env python3
"""
build_combined_reel.py — Build a combined highest-resolution highlight video for a Match or GK session.

Features:
  - Reads clip order directly from stats.json (`highlights` or `clips`) so the reel matches the web dashboard.
  - Prefers lossless stream-copy (`ffmpeg -c copy`) when all clips share the same resolution & codec AND
    the combined file fits under GitHub Releases' 2.0 GB per-asset limit (cap: 1.95 GB).
  - If clips have mixed resolutions/codecs OR exceed 1.95 GB, automatically re-encodes at the highest
    bitrate that fits cleanly under 1.95 GB using the fastest available H.264 encoder (NVENC / VideoToolbox / libx264).
  - Always writes `+faststart` so the combined MP4 streams immediately in browsers.

Usage:
  python3 pipeline/build_combined_reel.py \
      --stats matches/20261219/stats.json \
      --clips-dir /path/to/4k/clips \
      --out MATCH_20261219_Highlights_4K.mp4
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import detect_h264_encoder

MAX_RELEASE_BYTES = int(1.94 * 1024 * 1024 * 1024)  # Leave safe headroom under GitHub's 2.0 GiB limit


def probe_clip(path: Path) -> dict:
    """Return video stream width, height, codec, fps, and duration via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate:format=duration",
        "-of",
        "json",
        str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    st = (info.get("streams") or [{}])[0]
    dur = float((info.get("format") or {}).get("duration") or 0.0)
    return {
        "codec": st.get("codec_name", ""),
        "width": int(st.get("width") or 0),
        "height": int(st.get("height") or 0),
        "fps": st.get("r_frame_rate", ""),
        "duration": dur,
        "size": path.stat().st_size,
    }


def resolve_ordered_clips(stats_path: Path, clips_dir: Path) -> list[Path]:
    """Return clip Paths in exact stats.json order."""
    data = json.loads(stats_path.read_text(encoding="utf-8"))
    items = data.get("highlights") or data.get("clips") or []
    ordered = []
    missing = []
    for item in items:
        fn = item.get("filename")
        if not fn:
            continue
        p = clips_dir / fn
        if p.exists():
            ordered.append(p)
        else:
            missing.append(fn)
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} clip(s) listed in {stats_path}: {', '.join(missing[:5])}"
        )
    if not ordered:
        # Fallback to sorted *.mp4 if stats.json has no filename entries
        ordered = sorted(clips_dir.glob("*.mp4"))
    if not ordered:
        raise FileNotFoundError(f"No .mp4 clips found in {clips_dir}")
    return ordered


def build_combined_reel(
    stats_path: Path,
    clips_dir: Path,
    out_path: Path,
    max_bytes: int = MAX_RELEASE_BYTES,
    force_reencode: bool = False,
) -> dict:
    """Combine ordered highlight clips into one highest-resolution MP4 under max_bytes."""
    clips = resolve_ordered_clips(stats_path, clips_dir)
    probes = [probe_clip(p) for p in clips]
    total_src_bytes = sum(pr["size"] for pr in probes)
    total_dur = sum(pr["duration"] for pr in probes)
    max_h = max(pr["height"] for pr in probes)
    res_label = "4K" if max_h >= 2000 else ("1440p" if max_h >= 1350 else f"{max_h}p")

    uniform = (
        len({(pr["codec"], pr["width"], pr["height"]) for pr in probes}) == 1
        and probes[0]["codec"] in {"h264", "hevc"}
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        concat_list = Path(tf.name)
        for p in clips:
            # Escape single quotes safely for FFmpeg concat demuxer
            escaped = str(p.resolve()).replace("'", "'\\''")
            tf.write(f"file '{escaped}'\n")

    try:
        if uniform and (not force_reencode) and total_src_bytes <= max_bytes:
            # Fast lossless stream copy (exact original resolution, zero quality loss!)
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            subprocess.run(cmd, check=True)
            mode = "lossless-copy"
        else:
            # Fit highest-quality H.264 stream cleanly under max_bytes (1.94 GB)
            target_kbps = int(((max_bytes * 8) / max(1.0, total_dur) / 1000.0) * 0.90) - 192
            target_kbps = max(2500, min(28000, target_kbps))
            enc_flags = detect_h264_encoder()
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                *enc_flags,
                "-b:v",
                f"{target_kbps}k",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            subprocess.run(cmd, check=True)
            mode = f"reencode-{target_kbps}k"
    finally:
        if concat_list.exists():
            concat_list.unlink()

    out_size = out_path.stat().st_size
    if out_size > max_bytes:
        raise RuntimeError(
            f"Combined reel {out_path.name} ({out_size / 1e9:.2f} GB) exceeds GitHub Release limit ({max_bytes / 1e9:.2f} GB)."
        )

    return {
        "output": str(out_path),
        "filename": out_path.name,
        "clips_count": len(clips),
        "duration_sec": round(total_dur, 1),
        "resolution": res_label,
        "size_mb": round(out_size / (1024 * 1024), 1),
        "mode": mode,
    }


def main():
    ap = argparse.ArgumentParser(description="Build combined highest-resolution highlight video for release.")
    ap.add_argument("--stats", required=True, help="Path to match or GK stats.json")
    ap.add_argument("--clips-dir", required=True, help="Directory containing source clips (4K or 1440p)")
    ap.add_argument("--out", required=True, help="Output MP4 file path")
    ap.add_argument("--force-reencode", action="store_true", help="Force H.264 re-encode instead of stream copy")
    args = ap.parse_args()

    info = build_combined_reel(
        Path(args.stats),
        Path(args.clips_dir),
        Path(args.out),
        force_reencode=args.force_reencode,
    )
    print(
        f"BUILT {info['filename']} | {info['clips_count']} clips | {info['duration_sec']}s | "
        f"{info['resolution']} | {info['size_mb']} MB ({info['mode']})"
    )


if __name__ == "__main__":
    main()
