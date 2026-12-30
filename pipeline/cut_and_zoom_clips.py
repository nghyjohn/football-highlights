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


def render_tracked_gk_framing(
    in_mp4: Path,
    out_mp4: Path,
    mocap_json: Path,
    calib_json: Path,
    out_w: int = 2560,
    out_h: int = 1440,
    max_zoom: float = 1.32,
) -> None:
    """
    Post-tracking intelligent 1440p web framing driven by real 3D tracked GK + ball +
    dangerous box attackers! Always keeps the keeper framed cleanly AND automatically
    widens out (down to 1.0x) whenever a far-side attacker or ball creates a wide threat.
    """
    from gk_mocap_tier2_v3 import FisheyeCam

    cam = FisheyeCam(json.loads(calib_json.read_text(encoding="utf-8")))
    mc = json.loads(mocap_json.read_text(encoding="utf-8"))
    frs = mc.get("frames") or []

    cap = cv2.VideoCapture(str(in_mp4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or len(frs)
    if src_w <= 0 or src_h <= 0 or not frs:
        cap.release()
        return render_stabilized_autozoom(in_mp4, out_mp4, out_w, out_h, zoom_factor=min(1.25, max_zoom))

    # Build per-frame framing box covering GK + live ball + dangerous attackers (Y <= 18m)
    cx_raw, cy_raw, z_raw = np.full(n, 0.5), np.full(n, 0.52), np.full(n, max_zoom)
    for i in range(n):
        fr = frs[min(i, len(frs) - 1)]
        gx, gy = fr["g"]
        pts_u, pts_v = [], []
        for z_h in (0.0, 1.75):
            uv = cam.project_3d_uv(gx, gy, z_h)
            if uv:
                pts_u.append(uv[0])
                pts_v.append(uv[1])
        # Include live ball if near/inside box
        if fr.get("b") and fr["b"][1] <= 22.0:
            uvb = cam.project_3d_uv(fr["b"][0], fr["b"][1], fr["b"][2])
            if uvb and 0.0 <= uvb[0] <= 1.0 and 0.0 <= uvb[1] <= 1.0:
                pts_u.append(uvb[0])
                pts_v.append(uvb[1])
        # Include threatening attackers inside/near box (team == 1, Y <= 18m) so far-side threats stay visible!
        for p in fr.get("p", []):
            if p[1] == 1 and -1.0 <= p[3] <= 18.0 and abs(p[2]) <= 18.0:
                uvp = cam.project_3d_uv(p[2], p[3], 0.9)
                if uvp and 0.02 <= uvp[0] <= 0.98 and 0.10 <= uvp[1] <= 0.92:
                    pts_u.append(uvp[0])
                    pts_v.append(uvp[1])
        if pts_u:
            u_min, u_max = min(pts_u), max(pts_u)
            v_min, v_max = min(pts_v), max(pts_v)
            # Add generous breathing margin around action span
            span_u = min(1.0, (u_max - u_min) + 0.34)
            span_v = min(1.0, (v_max - v_min) + 0.34)
            need_frac = max(span_u, span_v, 1.0 / max(1.0, max_zoom))
            z_raw[i] = max(1.0, min(max_zoom, 1.0 / need_frac))
            cx_raw[i] = 0.5 * (u_min + u_max)
            # Gently bias vertical framing toward the turf/goal band (~0.56) to trim wasted empty sky above crossbar
            cy_raw[i] = max(0.52, min(0.64, 0.5 * (v_min + v_max) + 0.04))

    # Smooth zero-lag tripod filter (~1.2s window)
    rad = max(6, int(round(fps * 1.2)))
    sm_x = np.array([float(np.mean(cx_raw[max(0, i - rad):min(n, i + rad + 1)])) for i in range(n)])
    sm_y = np.array([float(np.mean(cy_raw[max(0, i - rad):min(n, i + rad + 1)])) for i in range(n)])
    sm_z = np.array([float(np.mean(z_raw[max(0, i - rad):min(n, i + rad + 1)])) for i in range(n)])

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
    idx = 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok or idx >= n:
                break
            zf = max(1.0, float(sm_z[idx]))
            cw = int(round(src_w / zf))
            ch = int(round(src_h / zf))
            cw -= cw % 2
            ch -= ch % 2
            x0 = int(round(sm_x[idx] * src_w - cw * 0.5))
            y0 = int(round(sm_y[idx] * src_h - ch * 0.5))
            x0 = max(0, min(src_w - cw, x0))
            y0 = max(0, min(src_h - ch, y0))
            resized = cv2.resize(fr[y0:y0 + ch, x0:x0 + cw], (out_w, out_h), interpolation=cv2.INTER_AREA)
            proc.stdin.write(resized.tobytes())
            idx += 1
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise subprocess.CalledProcessError(ret, cmd)


def render_tracked_match_framing(
    in_mp4: Path,
    out_mp4: Path,
    tactics_json: Path,
    calib_json: Path,
    out_w: int = 2560,
    out_h: int = 1440,
    max_zoom: float = 1.28,
) -> None:
    """
    Post-tracking intelligent 1440p Match web framing driven by tracked 2D ball + active
    attacking/defending players from `tactics_*.json` projected back onto the 4K camera frame.
    Automatically widens whenever far-side runners expand the play and falls back smoothly
    to motion centroid if homography is unavailable on a frame.
    """
    from match_tactics_tracker import FullPitchTracker

    tac = json.loads(tactics_json.read_text(encoding="utf-8"))
    frs = tac.get("frames") or []
    tac_fps = float(tac.get("fps", 10.0))
    if not frs:
        return render_stabilized_autozoom(in_mp4, out_mp4, out_w, out_h, zoom_factor=max_zoom)

    tr = FullPitchTracker(str(calib_json))
    cap = cv2.VideoCapture(str(in_mp4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if src_w <= 0 or src_h <= 0 or n <= 0:
        cap.release()
        return render_stabilized_autozoom(in_mp4, out_mp4, out_w, out_h, zoom_factor=max_zoom)

    # Sample homography at 2 Hz (every ~15 frames) and project tracked ball + nearby players -> smooth crop trajectory
    sample_step = max(5, int(round(fps * 0.5)))
    cx_raw = np.full(n, 0.5, dtype=np.float64)
    cy_raw = np.full(n, 0.54, dtype=np.float64)
    z_raw = np.full(n, min(1.22, max_zoom), dtype=np.float64)
    prev_state = None
    last_vals = (0.5, 0.54, min(1.22, max_zoom))

    for i in range(n):
        if i % sample_step != 0:
            if not cap.grab():
                break
            cx_raw[i], cy_raw[i], z_raw[i] = last_vals
            continue
        ok, fr = cap.read()
        if not ok:
            break
        Hp2i, _, _, nin, kdes = tr.solve_frame_homog(fr, prev_state=prev_state)
        if Hp2i is not None and nin >= 20:
            prev_state = (Hp2i, kdes[0], kdes[1])
            t_idx = min(len(frs) - 1, max(0, int(round((i / fps) * tac_fps))))
            tfr = frs[t_idx]
            pts_u, pts_v = [], []
            bx, by = (tfr["b"][0], tfr["b"][1]) if tfr.get("b") else (None, None)
            if bx is not None:
                bp = tr.pitch_to_px(bx, by, Hp2i)
                if bp and 0 <= bp[0] <= src_w and 0 <= bp[1] <= src_h:
                    pts_u.extend([bp[0] / src_w] * 2)  # double weight on live ball
                    pts_v.extend([bp[1] / src_h] * 2)
            for p in tfr.get("p", []):
                px, py = p[3], p[4]
                if bx is None or math.hypot(px - bx, py - by) <= 24.0:
                    pp = tr.pitch_to_px(px, py, Hp2i)
                    if pp and 0.02 * src_w <= pp[0] <= 0.98 * src_w and 0.08 * src_h <= pp[1] <= 0.95 * src_h:
                        pts_u.append(pp[0] / src_w)
                        pts_v.append(pp[1] / src_h)
            if pts_u:
                u_min, u_max = min(pts_u), max(pts_u)
                v_min, v_max = min(pts_v), max(pts_v)
                span_u = min(1.0, (u_max - u_min) + 0.30)
                span_v = min(1.0, (v_max - v_min) + 0.32)
                zf = max(1.0, min(max_zoom, 1.0 / max(span_u, span_v, 1.0 / max_zoom)))
                cx = float(np.clip(0.5 * (u_min + u_max), 0.15, 0.85))
                cy = float(np.clip(0.5 * (v_min + v_max) + 0.03, 0.48, 0.66))
                last_vals = (cx, cy, zf)
        cx_raw[i], cy_raw[i], z_raw[i] = last_vals
    cap.release()

    rad = max(6, int(round(fps * 1.2)))
    sm_x = np.array([float(np.mean(cx_raw[max(0, i - rad):min(n, i + rad + 1)])) for i in range(n)])
    sm_y = np.array([float(np.mean(cy_raw[max(0, i - rad):min(n, i + rad + 1)])) for i in range(n)])
    sm_z = np.array([float(np.mean(z_raw[max(0, i - rad):min(n, i + rad + 1)])) for i in range(n)])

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
            zf = max(1.0, float(sm_z[idx]))
            cw = int(round(src_w / zf)); cw -= cw % 2
            ch = int(round(src_h / zf)); ch -= ch % 2
            x0 = max(0, min(src_w - cw, int(round(sm_x[idx] * src_w - cw * 0.5))))
            y0 = max(0, min(src_h - ch, int(round(sm_y[idx] * src_h - ch * 0.5))))
            resized = cv2.resize(fr[y0:y0 + ch, x0:x0 + cw], (out_w, out_h), interpolation=cv2.INTER_AREA)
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
    ap = argparse.ArgumentParser(description="Cut high-res highlight clips & optional stabilized/tracked auto-zoom web clips.")
    ap.add_argument("--stats", required=True, help="Path to stats.json listing highlights with start, end, filename")
    src_grp = ap.add_mutually_exclusive_group(required=False)
    src_grp.add_argument("--source", help="Local full-match or GK source MP4 path")
    src_grp.add_argument("--youtube-url", help="YouTube video URL (downloads only highlight segments)")
    ap.add_argument("--raw-out-dir", required=True, help="Folder of highest-resolution original clips (output when cutting, input when --web-only)")
    ap.add_argument("--web-out-dir", help="Optional output folder for stabilized/tracked 1440p web clips")
    ap.add_argument("--web-only", action="store_true", help="Skip cutting raw clips; render web clips from existing --raw-out-dir (post-tracking stage)")
    ap.add_argument("--reencode-raw", action="store_true", help="Force H.264 re-encode on local raw cuts instead of fast lossless -c copy")
    ap.add_argument("--mocap-dir", help="Optional GK mocap JSON dir to drive post-tracking GK+far-threat framing")
    ap.add_argument("--tactics-dir", help="Optional Match tactics JSON dir to drive post-tracking ball+play framing")
    ap.add_argument("--calib", help="Optional calibration JSON (used with --mocap-dir or --tactics-dir)")
    ap.add_argument("--zoom", type=float, default=1.28, help="Max auto-zoom factor for web clips (default: 1.28)")
    ap.add_argument("--only", default="", help="Comma-separated highlight IDs to process (default: all)")
    args = ap.parse_args()

    if not args.web_only and not args.source and not args.youtube_url:
        ap.error("Provide --source or --youtube-url (or pass --web-only to render web clips from existing --raw-out-dir)")

    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    items = stats.get("highlights") or stats.get("clips") or []
    only_ids = {int(x) for x in args.only.split(",") if x.strip()} if args.only else None

    raw_dir = Path(args.raw_out_dir).expanduser().resolve()
    web_dir = Path(args.web_out_dir).expanduser().resolve() if args.web_out_dir else None
    mocap_dir = Path(args.mocap_dir).expanduser().resolve() if args.mocap_dir else None
    tactics_dir = Path(args.tactics_dir).expanduser().resolve() if args.tactics_dir else None
    calib_p = Path(args.calib).expanduser().resolve() if args.calib else None

    vid_url, aud_url = ("", "")
    if args.youtube_url and not args.web_only:
        vid_url, aud_url = resolve_youtube_streams(args.youtube_url)

    for h in items:
        cid = int(h["id"])
        if only_ids and cid not in only_ids:
            continue
        fn = h["filename"]
        raw_p = raw_dir / fn
        if not args.web_only:
            if args.source:
                cut_raw_clip_local(
                    Path(args.source).expanduser().resolve(),
                    h["start"], h["end"], raw_p,
                    copy_stream=(not args.reencode_raw),
                )
            else:
                cut_raw_clip_youtube(vid_url, aud_url, h["start"], h["end"], raw_p)
            print(f"CUT  #{cid:02d} -> {raw_p.name} ({raw_p.stat().st_size / 1e6:.1f} MB)")

        if web_dir is not None:
            web_p = web_dir / fn
            mc_p = (mocap_dir / f"mocap_{cid:02d}.json") if mocap_dir else None
            tc_p = (tactics_dir / f"tactics_{cid:02d}.json") if tactics_dir else None
            if mc_p and mc_p.exists() and calib_p and calib_p.exists():
                render_tracked_gk_framing(raw_p, web_p, mc_p, calib_p, max_zoom=args.zoom)
                print(f"TRACKED-ZOOM #{cid:02d} -> {web_p.name} ({web_p.stat().st_size / 1e6:.1f} MB)")
            elif tc_p and tc_p.exists() and calib_p and calib_p.exists():
                render_tracked_match_framing(raw_p, web_p, tc_p, calib_p, max_zoom=args.zoom)
                print(f"MATCH-TRACKED-ZOOM #{cid:02d} -> {web_p.name} ({web_p.stat().st_size / 1e6:.1f} MB)")
            else:
                render_stabilized_autozoom(raw_p, web_p, zoom_factor=args.zoom)
                print(f"ZOOM #{cid:02d} -> {web_p.name} ({web_p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
