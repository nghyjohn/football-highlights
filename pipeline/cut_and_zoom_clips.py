#!/usr/bin/env python3
"""
cut_and_zoom_clips.py — Portable Highlight Cutter, Stabilized Auto-Zoom Renderer & YouTube Segment Downloader.

Supports two input modes:
  1. Local 4K MP4 file (`--source /path/to/match.mp4`)
  2. YouTube URL (`--youtube-url https://www.youtube.com/watch?v=...`) — resolves direct 4K/highest-res
     stream URLs via `yt-dlp -g` and downloads ONLY the highlight segments (saves bandwidth & time!).

Outputs:
  - `--raw-out-dir`: Highest-resolution original clips (for accurate AI tracking & combined 4K release reel)
  - `--web-out-dir` (optional): Stabilized, action-following 1440p H.264 web clips (`+faststart`)

Usage:
  python3 pipeline/cut_and_zoom_clips.py \
      --stats matches/20261219/stats.json \
      --source /path/to/match_4k.mp4 \
      --raw-out-dir tmp_work/raw_clips \
      --web-out-dir matches/20261219/clips
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import build_h264_args


def resolve_youtube_streams(url: str) -> tuple[str, str]:
    """Resolve best video + audio direct URLs via yt-dlp without downloading the whole match."""
    cmd = ["yt-dlp", "-g", "-f", "bestvideo[height<=2160]+bestaudio/best", url]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()
    if len(out) >= 2:
        return out[0], out[1]
    if len(out) == 1:
        return out[0], ""
    raise RuntimeError(f"yt-dlp returned no stream URLs for {url}")


def cut_raw_clip_local(source: Path, start: float, end: float, out_mp4: Path, copy_stream: bool = False) -> None:
    """Cut a highlight segment from a local video file."""
    dur = max(1.0, float(end) - float(start))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if copy_stream:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start:.2f}", "-i", str(source), "-t", f"{dur:.2f}",
            "-c", "copy", "-movflags", "+faststart", str(out_mp4),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start:.2f}", "-i", str(source), "-t", f"{dur:.2f}",
            *build_h264_args("24M"), "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart", str(out_mp4),
        ]
    subprocess.run(cmd, check=True)


def cut_raw_clip_youtube(vid_url: str, aud_url: str, start: float, end: float, out_mp4: Path) -> None:
    """Download and encode only a single highlight window from direct YouTube stream URLs."""
    dur = max(1.0, float(end) - float(start))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.2f}", "-i", vid_url,
    ]
    if aud_url:
        cmd.extend(["-ss", f"{start:.2f}", "-i", aud_url])
    cmd.extend([
        "-t", f"{dur:.2f}",
        *build_h264_args("22M"),
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart",
        str(out_mp4),
    ])
    subprocess.run(cmd, check=True)


def render_stabilized_autozoom(
    in_mp4: Path,
    out_mp4: Path,
    out_w: int = 2560,
    out_h: int = 1440,
    zoom_factor: float = 1.28,
) -> None:
    """
    Create a smooth, motion-following auto-zoomed & gently stabilized web clip (1440p H.264).
    Tracks dominant motion centroid (players/action) with heavy low-pass smoothing so the frame
    never shakes or crops off wide attacking threats.
    """
    cap = cv2.VideoCapture(str(in_mp4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if src_w <= 0 or src_h <= 0:
        cap.release()
        raise RuntimeError(f"Could not read video dimensions from {in_mp4}")

    # Pass 1: Sample frame motion at low res (320x180) to find smooth action center (cx, cy)
    centers_x, centers_y = [], []
    prev_g = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        small = cv2.resize(fr, (320, 180))
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        cx, cy = 0.5, 0.5
        if prev_g is not None:
            diff = cv2.absdiff(g, prev_g)
            _, mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
            # Ignore top 15% sky/buildings & bottom 6% watermark
            mask[:27, :] = 0
            mask[168:, :] = 0
            ys, xs = np.where(mask > 0)
            if len(xs) >= 40:
                cx = float(np.median(xs)) / 320.0
                cy = float(np.median(ys)) / 180.0
        centers_x.append(cx)
        centers_y.append(cy)
        prev_g = g
    cap.release()

    n = len(centers_x)
    if n == 0:
        raise RuntimeError(f"No frames found in {in_mp4}")

    # Heavy zero-lag Gaussian smoothing (rad ~ 1.0s) for silky tripod-like motion
    rad = max(5, int(round(fps * 1.0)))
    xs_arr = np.array(centers_x, dtype=np.float64)
    ys_arr = np.array(centers_y, dtype=np.float64)
    sm_x, sm_y = np.zeros(n), np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - rad), min(n, i + rad + 1)
        sm_x[i] = float(np.mean(xs_arr[lo:hi]))
        sm_y[i] = float(np.mean(ys_arr[lo:hi]))

    crop_w = int(round(src_w / max(1.0, zoom_factor)))
    crop_h = int(round(src_h / max(1.0, zoom_factor)))
    crop_w -= crop_w % 2
    crop_h -= crop_h % 2

    # Pass 2: Stream cropped 1440p frames into FFmpeg (keeping original audio from in_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", f"{fps:.4f}", "-i", "-",
        "-i", str(in_mp4),
        "-map", "0:v:0", "-map", "1:a:0?",
        *build_h264_args("15M"),
        "-c:a", "aac", "-b:a", "160k",
        "-shortest", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(str(in_mp4))
    idx = 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok or idx >= n:
                break
            x0 = int(round(sm_x[idx] * src_w - crop_w * 0.5))
            y0 = int(round(sm_y[idx] * src_h - crop_h * 0.5))
            x0 = max(0, min(src_w - crop_w, x0))
            y0 = max(0, min(src_h - crop_h, y0))
            cropped = fr[y0:y0 + crop_h, x0:x0 + crop_w]
            resized = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_AREA)
            proc.stdin.write(resized.tobytes())
            idx += 1
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise subprocess.CalledProcessError(ret, cmd)


def main():
    ap = argparse.ArgumentParser(description="Cut high-res highlight clips & optional stabilized auto-zoom web clips.")
    ap.add_argument("--stats", required=True, help="Path to stats.json listing highlights with start, end, filename")
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--source", help="Local full-match or GK source MP4 path")
    src_grp.add_argument("--youtube-url", help="YouTube video URL (downloads only highlight segments)")
    ap.add_argument("--raw-out-dir", required=True, help="Output folder for highest-resolution original clips")
    ap.add_argument("--web-out-dir", help="Optional output folder for stabilized auto-zoom 1440p web clips")
    ap.add_argument("--zoom", type=float, default=1.28, help="Auto-zoom factor for web clips (default: 1.28)")
    ap.add_argument("--only", default="", help="Comma-separated highlight IDs to process (default: all)")
    args = ap.parse_args()

    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    items = stats.get("highlights") or stats.get("clips") or []
    only_ids = {int(x) for x in args.only.split(",") if x.strip()} if args.only else None

    raw_dir = Path(args.raw_out_dir).expanduser().resolve()
    web_dir = Path(args.web_out_dir).expanduser().resolve() if args.web_out_dir else None

    vid_url, aud_url = ("", "")
    if args.youtube_url:
        vid_url, aud_url = resolve_youtube_streams(args.youtube_url)

    for h in items:
        cid = int(h["id"])
        if only_ids and cid not in only_ids:
            continue
        fn = h["filename"]
        raw_p = raw_dir / fn
        if args.source:
            cut_raw_clip_local(Path(args.source).expanduser().resolve(), h["start"], h["end"], raw_p)
        else:
            cut_raw_clip_youtube(vid_url, aud_url, h["start"], h["end"], raw_p)
        print(f"CUT  #{cid:02d} -> {raw_p.name} ({raw_p.stat().st_size / 1e6:.1f} MB)")

        if web_dir is not None:
            web_p = web_dir / fn
            render_stabilized_autozoom(raw_p, web_p, zoom_factor=args.zoom)
            print(f"ZOOM #{cid:02d} -> {web_p.name} ({web_p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
