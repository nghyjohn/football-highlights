#!/usr/bin/env python3
"""
calibrate_pitch_helper.py — Auto-Assisted 4-Anchor Pitch Calibration Helper.

Cuts new-pitch calibration from ~15 min of manual pixel guessing down to ~2 min:
  1. `extract`: Pulls 4 candidate anchor frames (`left`, `mid`, `center`, `right`) from a
     match MP4, highlights painted white pitch lines on green turf, and overlays a crisp
     200-px coordinate grid so reading landmark pixels takes seconds.
  2. `fit`: Solves each anchor's 3x3 homography (`H_pitch_to_img`, `H_img_to_pitch`) from
     interior painted-line landmarks (with optional radial barrel-distortion fit `--fit-lens`),
     validates 4K reprojection RMSE (target <= 20 px), renders `verify_calib4.jpg`, and writes
     a ready-to-use `calib_<ID>.json` for `pipeline/match_tactics_tracker.py`.

Usage:
  # Step 1: Extract grid-annotated anchor images
  python3 pipeline/calibrate_pitch_helper.py extract \
      --video /path/to/match_4k.mp4 \
      --times "left=120,mid=300,center=600,right=900" \
      --out-dir tmp_work/calib

  # Step 2: Fit homographies + verify_calib4.jpg + calib.json
  python3 pipeline/calibrate_pitch_helper.py fit \
      --landmarks tmp_work/calib/landmarks.json \
      --out-json tmp_work/calib/calib_match.json \
      --verify-jpg tmp_work/calib/verify_calib4.jpg \
      [--fit-lens]
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match_tactics_tracker import undistort_px


def detect_white_pitch_lines(frame_bgr: np.ndarray) -> np.ndarray:
    """Return a clean binary mask of bright painted white lines sitting on green turf."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Green turf neighborhood mask (dilated so white lines on turf are covered)
    green = ((hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 25) & (hsv[:, :, 2] >= 35)).astype(np.uint8) * 255
    turf_dil = cv2.dilate(green, np.ones((35, 35), np.uint8), iterations=1)
    white = ((hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 175)).astype(np.uint8) * 255
    return cv2.bitwise_and(white, turf_dil)


def annotate_grid_image(frame_bgr: np.ndarray, step_px: int = 200) -> np.ndarray:
    """Overlay detected white pitch lines (cyan) and a 200-px coordinate grid for fast landmark picking."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    lines_mask = detect_white_pitch_lines(frame_bgr)
    vis[lines_mask > 0] = (255, 255, 0)  # Cyan highlight on painted white lines
    for x in range(step_px, w, step_px):
        cv2.line(vis, (x, 0), (x, h), (80, 80, 80), 1)
        cv2.putText(vis, str(x), (x + 4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    for y in range(step_px, h, step_px):
        cv2.line(vis, (0, y), (w, y), (80, 80, 80), 1)
        cv2.putText(vis, str(y), (8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return vis


def fit_anchor_homography(
    pitch_pts: np.ndarray,
    img_pts: np.ndarray,
    img_w: float = 3840.0,
    img_h: float = 2160.0,
    k1: float = 0.0,
    k2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Fit 3x3 pitch <-> image homography from >= 4 landmark pairs (after optional radial undistortion).
    Returns (H_pitch_to_img, H_img_to_pitch, rmse_px).
    """
    if len(pitch_pts) < 4 or len(img_pts) != len(pitch_pts):
        raise ValueError("Need at least 4 matching (pitch, img) landmark pairs per anchor.")
    und_pts = np.array(
        [undistort_px(float(u), float(v), img_w, img_h, k1, k2) for u, v in img_pts],
        dtype=np.float64,
    )
    p_pts = np.asarray(pitch_pts, dtype=np.float64)
    H_p2i, _ = cv2.findHomography(p_pts, und_pts, method=0)
    if H_p2i is None:
        raise RuntimeError("cv2.findHomography failed — check for collinear landmarks.")
    H_p2i = H_p2i / H_p2i[2, 2]
    H_i2p = np.linalg.inv(H_p2i)

    # Measure reprojection RMSE in undistorted pixel space
    errs = []
    for (wx, wy), (uu, vv) in zip(p_pts, und_pts):
        q = H_p2i @ np.array([wx, wy, 1.0], dtype=np.float64)
        pu, pv = q[0] / q[2], q[1] / q[2]
        errs.append(math.hypot(pu - uu, pv - vv))
    rmse = float(math.sqrt(sum(e * e for e in errs) / len(errs)))
    return H_p2i, H_i2p, rmse


def fit_joint_radial_k1(anchors_spec: dict, img_w: float = 3840.0, img_h: float = 2160.0) -> float:
    """Estimate a single shared radial lens distortion coefficient `lens_k1` across all anchors."""
    cx, cy = img_w * 0.5, img_h * 0.5

    def _res(params):
        k1 = float(params[0])
        out = []
        for a in anchors_spec.values():
            p_pts = np.asarray(a["pitch_pts"], dtype=np.float64)
            i_pts = np.asarray(a["img_pts"], dtype=np.float64)
            try:
                H_p2i, _, _ = fit_anchor_homography(p_pts, i_pts, img_w, img_h, k1=k1)
            except Exception:
                return np.full(8, 1e4)
            und = np.array([undistort_px(float(u), float(v), img_w, img_h, k1=k1) for u, v in i_pts], dtype=np.float64)
            # Normalize residuals by radial scale ratio so shrinking the image cannot bias k1 toward +ve values
            r_in = float(np.sqrt(np.mean((i_pts[:, 0] - cx) ** 2 + (i_pts[:, 1] - cy) ** 2))) + 1e-6
            r_un = float(np.sqrt(np.mean((und[:, 0] - cx) ** 2 + (und[:, 1] - cy) ** 2))) + 1e-6
            inv_scale = r_in / r_un
            for (wx, wy), (uu, vv) in zip(p_pts, und):
                q = H_p2i @ np.array([wx, wy, 1.0], dtype=np.float64)
                out.append(((q[0] / q[2]) - uu) * inv_scale)
                out.append(((q[1] / q[2]) - vv) * inv_scale)
        return np.asarray(out, dtype=np.float64)

    sol = least_squares(_res, x0=[0.0], bounds=([-0.35], [0.35]), max_nfev=80)
    return float(sol.x[0])


def draw_pitch_overlay(img_bgr: np.ndarray, H_p2i: np.ndarray, L: float, W: float) -> np.ndarray:
    """Draw FIFA pitch perimeter, halfway line, and 18-yd/6-yd boxes onto an anchor image."""
    vis = img_bgr.copy()
    h, w = vis.shape[:2]

    def _seg(p1, p2, col, th=4):
        pts = []
        for s in np.linspace(0.0, 1.0, 30):
            wx = p1[0] + (p2[0] - p1[0]) * s
            wy = p1[1] + (p2[1] - p1[1]) * s
            q = H_p2i @ np.array([wx, wy, 1.0], dtype=np.float64)
            if q[2] > 1e-5:
                u, v = int(round(q[0] / q[2])), int(round(q[1] / q[2]))
                if -400 <= u <= w + 400 and -400 <= v <= h + 400:
                    pts.append((u, v))
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(vis, a, b, col, th, cv2.LINE_AA)

    for s in [
        ((0, 0), (L, 0)), ((0, W), (L, W)), ((0, 0), (0, W)), ((L, 0), (L, W)), ((L / 2, 0), (L / 2, W)),
        ((0, W / 2 - 20.16), (16.5, W / 2 - 20.16)), ((0, W / 2 + 20.16), (16.5, W / 2 + 20.16)),
        ((16.5, W / 2 - 20.16), (16.5, W / 2 + 20.16)),
        ((L, W / 2 - 20.16), (L - 16.5, W / 2 - 20.16)), ((L, W / 2 + 20.16), (L - 16.5, W / 2 + 20.16)),
        ((L - 16.5, W / 2 - 20.16), (L - 16.5, W / 2 + 20.16)),
        ((0, W / 2 - 9.16), (5.5, W / 2 - 9.16)), ((0, W / 2 + 9.16), (5.5, W / 2 + 9.16)),
        ((5.5, W / 2 - 9.16), (5.5, W / 2 + 9.16)),
        ((L, W / 2 - 9.16), (L - 5.5, W / 2 - 9.16)), ((L, W / 2 + 9.16), (L - 5.5, W / 2 + 9.16)),
        ((L - 5.5, W / 2 - 9.16), (L - 5.5, W / 2 + 9.16)),
    ]:
        _seg(s[0], s[1], (0, 255, 255), 4)
    return vis


def cmd_extract(args):
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(Path(args.video).expanduser().resolve()))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    template = {
        "pitch_length": args.pitch_length,
        "pitch_width": args.pitch_width,
        "color_mode": args.color_mode,
        "anchors": {},
    }
    for pair in args.times.split(","):
        if "=" not in pair:
            continue
        name, sec_str = pair.split("=", 1)
        name = name.strip()
        sec = float(sec_str.strip())
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * fps)))
        ok, fr = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read frame at {sec}s from {args.video}")
        raw_p = out_dir / f"anchor_{name}.jpg"
        grid_p = out_dir / f"grid_{name}.jpg"
        cv2.imwrite(str(raw_p), fr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        cv2.imwrite(str(grid_p), annotate_grid_image(fr), [cv2.IMWRITE_JPEG_QUALITY, 88])
        template["anchors"][name] = {
            "img": str(raw_p),
            "pitch_pts": [[0.0, 10.84], [16.5, 10.84], [16.5, 51.16], [0.0, 51.16]],
            "img_pts": [[0, 0], [0, 0], [0, 0], [0, 0]],
        }
        print(f"Extracted {name:6s} ({sec:6.1f}s) -> {raw_p.name} + {grid_p.name}")
    cap.release()
    tmpl_p = out_dir / "landmarks_template.json"
    tmpl_p.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote landmark template -> {tmpl_p}")


def cmd_fit(args):
    spec = json.loads(Path(args.landmarks).expanduser().resolve().read_text(encoding="utf-8"))
    L = float(spec.get("pitch_length", 101.2))
    W = float(spec.get("pitch_width", 62.0))
    img_w = float(spec.get("img_w", 3840.0))
    img_h = float(spec.get("img_h", 2160.0))
    k1 = fit_joint_radial_k1(spec["anchors"], img_w, img_h) if args.fit_lens else float(spec.get("lens_k1", 0.0))

    calib = {
        "pitch_length": L,
        "pitch_width": W,
        "color_mode": spec.get("color_mode", "orange_vs_blue"),
        "lens_k1": round(k1, 6),
        "lens_k2": 0.0,
        "anchors": {},
    }
    panels = []
    for name, a in spec["anchors"].items():
        p_pts = np.asarray(a["pitch_pts"], dtype=np.float64)
        i_pts = np.asarray(a["img_pts"], dtype=np.float64)
        H_p2i, H_i2p, rmse = fit_anchor_homography(p_pts, i_pts, img_w, img_h, k1=k1)
        calib["anchors"][name] = {
            "img": a["img"],
            "H_pitch_to_img": H_p2i.tolist(),
            "H_img_to_pitch": H_i2p.tolist(),
            "rmse_4k_px": round(rmse, 2),
        }
        status = "OK" if rmse <= 20.0 else "WARN (>20px)"
        print(f"Anchor {name:6s}: {len(p_pts)} pts | RMSE = {rmse:5.2f} px [{status}]")
        if args.verify_jpg and os.path.exists(a["img"]):
            im = cv2.imread(a["img"])
            ov = draw_pitch_overlay(im, H_p2i, L, W)
            ov_s = cv2.resize(ov, (960, 540))
            cv2.rectangle(ov_s, (0, 0), (540, 38), (0, 0, 0), -1)
            cv2.putText(ov_s, f"Anchor '{name}' | RMSE={rmse:.1f}px | k1={k1:.4f}", (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
            panels.append(ov_s)

    out_p = Path(args.out_json).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(calib, indent=2) + "\n", encoding="utf-8")
    print(f"Saved calibration JSON -> {out_p} (lens_k1={k1:.5f})")

    if args.verify_jpg and panels:
        if len(panels) % 2 == 1:
            panels.append(np.zeros_like(panels[0]))
        rows = [np.hstack(panels[i:i + 2]) for i in range(0, len(panels), 2)]
        vj = Path(args.verify_jpg).expanduser().resolve()
        vj.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(vj), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"Saved verification collage -> {vj}")


def main():
    ap = argparse.ArgumentParser(description="Auto-assisted 4-anchor pitch calibration helper.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract grid-annotated anchor frames with white-line overlay")
    p_ext.add_argument("--video", required=True)
    p_ext.add_argument("--times", required=True, help="e.g. left=120,mid=300,center=600,right=900")
    p_ext.add_argument("--out-dir", required=True)
    p_ext.add_argument("--pitch-length", type=float, default=101.2)
    p_ext.add_argument("--pitch-width", type=float, default=62.0)
    p_ext.add_argument("--color-mode", default="orange_vs_blue")

    p_fit = sub.add_parser("fit", help="Fit homographies + optional lens_k1 and render verify_calib4.jpg")
    p_fit.add_argument("--landmarks", required=True)
    p_fit.add_argument("--out-json", required=True)
    p_fit.add_argument("--verify-jpg", default="")
    p_fit.add_argument("--fit-lens", action="store_true")

    args = ap.parse_args()
    if args.cmd == "extract":
        cmd_extract(args)
    else:
        cmd_fit(args)


if __name__ == "__main__":
    main()
