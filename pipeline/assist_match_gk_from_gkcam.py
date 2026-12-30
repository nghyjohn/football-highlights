#!/usr/bin/env python3
"""
assist_match_gk_from_gkcam.py — Fuse Behind-the-Goal GK Cam footage into Match Tactical JSONs!
When the grandstand Match Cam pans to midfield or the far penalty box, the Left Goal GK is off-screen.
This script samples the static 4K behind-the-goal GK camera at each match clip's exact synced time,
tracks the Left GK using our calibrated 3D Fisheye camera model (4.3px 720p RMSE), and fills in
every missing Left GK frame across all 24 match clips so BOTH keepers are live on the Full Pitch view!
"""

import json
import math
import os
import subprocess
import sys
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from common import build_h264_args, get_models_dir, resolve_model_path, select_torch_device
import gk_mocap_tier2 as t2

MODELS_DIR = str(get_models_dir())
GK_DIR = os.environ.get("GK_VIDEO_DIR", os.path.join(os.path.dirname(BASE_DIR), "gk_raw"))

# Exact cumulative durations of behind-the-goal continuous MP4 segments
GK_FILES = [
    (0.0,       1799.130667, os.path.join(GK_DIR, "VID_20261227_114048_005.mp4")),
    (1799.1307, 3598.277334, os.path.join(GK_DIR, "VID_20261227_114048_006.mp4")),
    (3598.2773, 5397.424001, os.path.join(GK_DIR, "VID_20261227_114048_007.mp4")),
    (5397.4240, 5460.854034, os.path.join(GK_DIR, "VID_20261227_114048_008.mp4")),
]

# Visually verified exact clock-offset anchor points (t_match_sec, offset = t_match - t_gk_global)
SYNC_ANCHORS = [
    (827.0,  132.0),   # GK #01
    (900.7,  131.7),   # GK #02
    (2060.1, 121.1),   # GK #03 (after _005->_006 split)
    (2900.6, 121.6),   # GK #04
    (3297.2, 119.2),   # GK #05
    (3514.1, 118.1),   # GK #06
    (3549.9, 117.9),   # GK #07
    (3659.8, 115.8),   # GK #08
    (3734.3, 115.3),   # GK #09
    (3749.4, 115.4),   # GK #10
    (4451.6, 113.6),   # GK #11
]


def match_to_gk_time(t_match):
    """Map Match Cam time (sec) -> global GK Cam time (sec) via piecewise anchor interpolation."""
    ms = [a[0] for a in SYNC_ANCHORS]
    offs = [a[1] for a in SYNC_ANCHORS]
    if t_match <= ms[0]:
        off = offs[0]
    elif t_match >= ms[-1]:
        # Gentle continuation slope (~ -0.0025 s/s) after 4451s
        off = offs[-1] - 0.0025 * (t_match - ms[-1])
    else:
        off = float(np.interp(t_match, ms, offs))
    return t_match - off


def extract_gk_clip_10fps(t_gk_start, dur, tmp_mp4, fps=10.0):
    """Extract 10fps 4K segment from the matching behind-the-goal source MP4."""
    for seg_s, seg_e, path in GK_FILES:
        if seg_s <= t_gk_start < seg_e:
            local_s = max(0.0, t_gk_start - seg_s)
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{local_s:.2f}", "-i", path, "-t", f"{dur:.2f}",
                "-vf", f"fps={fps}", *build_h264_args("14M"), "-an", tmp_mp4
            ], check=True)
            return True
    return False


def torso_dark_orange(frame_bgr, box):
    H, W = frame_bgr.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    bw, bh = x1 - x0, y1 - y0
    tx0, tx1 = max(0, x0 + int(bw * 0.25)), min(W - 1, x1 - int(bw * 0.25))
    ty0, ty1 = max(0, y0 + int(bh * 0.18)), min(H - 1, y0 + int(bh * 0.50))
    if tx1 - tx0 < 3 or ty1 - ty0 < 3:
        return 0.0, 0.0
    patch = frame_bgr[ty0:ty1, tx0:tx1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    orange = float(np.mean(((h <= 22) | (h >= 162)) & (s >= 80) & (v >= 45)))
    dark = float(np.mean(v < 95))
    return dark, orange


def _clamp_and_smooth_xy(xs, ys, max_step=0.72):
    """Apply smooth filtering + hard physical speed clamp (<= max_step m/frame at 10fps)."""
    xs = list(xs)
    ys = list(ys)
    n = len(xs)
    if n < 2:
        return xs, ys
    # 2-pass triangular/Gaussian smoothing (rad=3 then rad=2) to remove bbox foot jitter
    xs = t2.smooth_1d(t2.smooth_1d(xs, rad=3), rad=2)
    ys = t2.smooth_1d(t2.smooth_1d(ys, rad=3), rad=2)
    # Forward-backward physical speed clamp (<= 7.2 m/s = 0.72 m per 0.1s frame)
    for _ in range(3):
        for i in range(1, n):
            dx = xs[i] - xs[i - 1]
            dy = ys[i] - ys[i - 1]
            d = math.hypot(dx, dy)
            if d > max_step:
                s = max_step / d
                xs[i] = xs[i - 1] + dx * s
                ys[i] = ys[i - 1] + dy * s
        for i in range(n - 2, -1, -1):
            dx = xs[i] - xs[i + 1]
            dy = ys[i] - ys[i + 1]
            d = math.hypot(dx, dy)
            if d > max_step:
                s = max_step / d
                xs[i] = xs[i + 1] + dx * s
                ys[i] = ys[i + 1] + dy * s
    # Final light polish and strict verification clamp
    xs = t2.smooth_1d(xs, rad=1)
    ys = t2.smooth_1d(ys, rad=1)
    for i in range(1, n):
        dx = xs[i] - xs[i - 1]
        dy = ys[i] - ys[i - 1]
        d = math.hypot(dx, dy)
        if d > max_step:
            s = max_step / d
            xs[i] = xs[i - 1] + dx * s
            ys[i] = ys[i - 1] + dy * s
    return xs, ys


def smooth_right_gk_in_frames(frs, L, max_step=0.75):
    """Smooth and clamp any single-frame speed spikes on the Right GK (is_gk=1, X >= L/2)."""
    by_pid = {}
    for fi, fr in enumerate(frs):
        for idx, r in enumerate(fr["p"]):
            if r[2] == 1 and r[3] >= L * 0.5:
                by_pid.setdefault(r[0], []).append((fi, idx, float(r[3]), float(r[4])))
    for pid, pts in by_pid.items():
        if len(pts) < 3:
            continue
        # Check if any jump exceeds max_step per 0.1s frame
        needs_fix = False
        for k in range(1, len(pts)):
            dt_f = max(1, pts[k][0] - pts[k - 1][0])
            d = math.hypot(pts[k][2] - pts[k - 1][2], pts[k][3] - pts[k - 1][3])
            if d / dt_f > max_step:
                needs_fix = True
                break
        if not needs_fix:
            continue
        # Reject single-frame outlier spikes relative to local median, then clamp & smooth
        xs = np.array([p[2] for p in pts], dtype=float)
        ys = np.array([p[3] for p in pts], dtype=float)
        fs = np.array([p[0] for p in pts], dtype=int)
        keep = []
        for k in range(len(pts)):
            lo, hi = max(0, k - 3), min(len(pts), k + 4)
            mx, my = float(np.median(xs[lo:hi])), float(np.median(ys[lo:hi]))
            if math.hypot(xs[k] - mx, ys[k] - my) <= 2.2:
                keep.append(k)
        if len(keep) >= 2:
            xs = np.interp(fs, fs[keep], xs[keep])
            ys = np.interp(fs, fs[keep], ys[keep])
        # Build dense timeline from fs[0]..fs[-1] so clamping respects actual dt
        f0, f1 = int(fs[0]), int(fs[-1])
        dense_f = np.arange(f0, f1 + 1)
        dxs = np.interp(dense_f, fs, xs)
        dys = np.interp(dense_f, fs, ys)
        dxs, dys = _clamp_and_smooth_xy(dxs, dys, max_step=max_step)
        for fi, idx, _, _ in pts:
            off = fi - f0
            frs[fi]["p"][idx][3] = round(float(dxs[off]), 2)
            frs[fi]["p"][idx][4] = round(float(dys[off]), 2)


def track_left_gk_from_gkcam(det_model, device, tmp_mp4, N_target):
    """
    Track the black-jersey Left GK from the static behind-the-goal 4K camera!
    Uses clip-wide anchor + bidirectional hard velocity-gated tracking + median spike rejection
    + physical speed clamping (<= 7.2 m/s) so the GK NEVER snaps to defenders or teleports.
    Returns list of length N_target: (x_pitch, y_pitch, box_4k) or None, plus midpoint frame BGR.
    """
    cap = cv2.VideoCapture(tmp_mp4)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        return [None] * N_target, None

    # ROI covering goal mouth + penalty box + midfield sweeper zone (up to ~35m from goal!)
    RX0, RY0, RX1, RY1 = 320, 680, 3520, 1980
    raw_cands = []
    for fr in frames:
        crop = fr[RY0:RY1, RX0:RX1]
        r = det_model.predict(crop, imgsz=1024, conf=0.18, classes=[0], device=device, verbose=False)[0]
        cands = []
        if r.boxes is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            for bi in range(len(boxes)):
                bx0, by0, bx1, by1 = boxes[bi]
                gx0, gy0, gx1, gy1 = bx0 + RX0, by0 + RY0, bx1 + RX0, by1 + RY0
                bh = gy1 - gy0
                if bh < 35 or bh > 950:
                    continue
                u = 0.5 * (gx0 + gx1) / t2.W_4K
                v = gy1 / t2.H_4K
                if v < 0.495:
                    continue
                x_gk, y_gk = t2.img_to_plane_z(u, v, 0.0)
                # Convert GK coords -> Full-Pitch coords!
                x_p = float(y_gk)
                y_p = float(34.0 + x_gk)
                if not (-0.5 <= x_p <= 38.0 and 10.0 <= y_p <= 58.0):
                    continue
                dark, org = torso_dark_orange(fr, (gx0, gy0, gx1, gy1))
                # Reject bright orange attackers!
                if org > 0.22:
                    continue
                cands.append((x_p, y_p, dark, float(confs[bi]), (gx0, gy0, gx1, gy1)))
        raw_cands.append(cands)

    # Pass 1: Clip-wide anchor from the deepest dark-jersey candidate per frame
    deep_pts = []
    for cands in raw_cands:
        dark_cands = [c for c in cands if c[2] >= 0.25]
        pool = dark_cands if dark_cands else cands
        if not pool:
            continue
        # Deepest (smallest x_p) near central corridor
        best_c = min(pool, key=lambda c: c[0] + abs(c[1] - 34.0) * 0.25 - c[2] * 3.0)
        deep_pts.append((best_c[0], best_c[1]))
    if len(deep_pts) < 3:
        return [None] * N_target, frames[len(frames) // 2]

    anchor_x = float(np.median([p[0] for p in deep_pts]))
    anchor_y = float(np.median([p[1] for p in deep_pts]))

    # Find highest-confidence seed frame close to the clip-wide anchor
    seed_i, seed_cand, seed_sc = None, None, -1e9
    for i, cands in enumerate(raw_cands):
        for xp, yp, dark, cf, box in cands:
            d_anc = math.hypot(xp - anchor_x, yp - anchor_y)
            if d_anc > 5.0:
                continue
            sc = dark * 3.5 + cf * 2.0 - d_anc * 1.2 - xp * 0.15
            if sc > seed_sc:
                seed_sc, seed_i, seed_cand = sc, i, (xp, yp, box)

    if seed_i is None:
        return [None] * N_target, frames[len(frames) // 2]

    # Pass 2: Bidirectional HARD velocity-gated tracking from seed_i
    chosen = [None] * len(frames)
    chosen[seed_i] = seed_cand

    def _step_track(indices, start_i, start_xy):
        last_i = start_i
        last_xy = start_xy
        for i in indices:
            cands = raw_cands[i]
            if not cands:
                continue
            dt_f = abs(i - last_i)
            # Hard physical distance gate: 0.72 m/frame + 1.4m bbox tolerance, capped at 6.0m
            max_d = min(6.0, 1.4 + 0.72 * dt_f)
            best, best_sc = None, -1e9
            for xp, yp, dark, cf, box in cands:
                d = math.hypot(xp - last_xy[0], yp - last_xy[1])
                if d > max_d:
                    continue
                sc = -d * 1.5 + dark * 3.0 + cf * 1.5 - xp * 0.14 - abs(yp - 34.0) * 0.04
                if sc > best_sc:
                    best_sc, best = sc, (xp, yp, box)
            if best is not None:
                chosen[i] = best
                last_i = i
                last_xy = (best[0], best[1])

    _step_track(range(seed_i + 1, len(frames)), seed_i, (seed_cand[0], seed_cand[1]))
    _step_track(range(seed_i - 1, -1, -1), seed_i, (seed_cand[0], seed_cand[1]))

    # Pass 3: Rolling-median spike rejection + interpolation + physical speed clamp & smoothing
    valid_i = [i for i, c in enumerate(chosen) if c is not None]
    if len(valid_i) < 3:
        return [None] * N_target, frames[len(frames) // 2]

    v_xs = np.array([chosen[i][0] for i in valid_i], dtype=float)
    v_ys = np.array([chosen[i][1] for i in valid_i], dtype=float)
    clean_idx = []
    for k in range(len(valid_i)):
        lo, hi = max(0, k - 4), min(len(valid_i), k + 5)
        mx, my = float(np.median(v_xs[lo:hi])), float(np.median(v_ys[lo:hi]))
        if math.hypot(v_xs[k] - mx, v_ys[k] - my) <= 2.2:
            clean_idx.append(k)
    if len(clean_idx) >= 3:
        valid_i = [valid_i[k] for k in clean_idx]
        v_xs = v_xs[clean_idx]
        v_ys = v_ys[clean_idx]

    xs_raw = np.interp(np.arange(N_target), valid_i, v_xs)
    ys_raw = np.interp(np.arange(N_target), valid_i, v_ys)
    xs_sm, ys_sm = _clamp_and_smooth_xy(xs_raw, ys_raw, max_step=0.72)

    out = []
    for i in range(N_target):
        bx = chosen[i][2] if (i < len(chosen) and chosen[i] is not None) else None
        out.append((max(0.4, min(36.0, xs_sm[i])), max(12.0, min(56.0, ys_sm[i])), bx))
    mid_i = min(len(frames) - 1, N_target // 2)
    return out, frames[mid_i]


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Fuse behind-the-goal GK Cam tracking into Match Tactical JSONs.")
    ap.add_argument("--stats", required=True, help="Path to match stats.json (e.g. matches/20261227/stats.json)")
    ap.add_argument("--tactics-dir", required=True, help="Path to match tactics directory")
    ap.add_argument("--gk-dir", default=GK_DIR, help="Directory containing raw behind-the-goal GK MP4 segments")
    ap.add_argument("--verify-dir", default=os.path.join("tmp_verify", "gk_assist"), help="Directory for verification overlays")
    args = ap.parse_args()

    global GK_FILES
    GK_FILES = [
        (s, e, os.path.join(args.gk_dir, os.path.basename(p)))
        for s, e, p in GK_FILES
    ]
    stats_json = args.stats
    tactics_dir = args.tactics_dir
    verify_dir = args.verify_dir
    os.makedirs(verify_dir, exist_ok=True)

    stats = json.load(open(stats_json))
    device = select_torch_device()
    det = YOLO(resolve_model_path("yolo11s.pt"))

    t0 = time.time()
    verify_cards = []
    for h in stats["highlights"]:
        cid = h["id"]
        tac_path = os.path.join(tactics_dir, f"tactics_{cid:02d}.json")
        d = json.load(open(tac_path))
        frs = d["frames"]
        N = len(frs)
        L = d["pitch_length"]
        W = d["pitch_width"]

        # Step 1: Record any existing Left GK pids before cleaning
        old_lgk_pids = set()
        for fr in frs:
            for row in fr["p"]:
                if row[2] == 1 and row[3] < L * 0.5:
                    old_lgk_pids.add(row[0])

        # Extract synced 10fps GK-cam clip and track Left GK (always authoritative when GK Cam sees GK!)
        t_gk_s = match_to_gk_time(float(h["start"]))
        dur = float(h["end"]) - float(h["start"])
        tmp_mp4 = os.path.join(verify_dir, f"tmp_gk_{cid:02d}.mp4")
        if not extract_gk_clip_10fps(t_gk_s, dur, tmp_mp4, fps=10.0):
            print(f"HL#{cid:02d}: outside GK cam range (t_gk={t_gk_s:.1f}s)")
            smooth_right_gk_in_frames(frs, L, max_step=0.75)
            json.dump(d, open(tac_path, "w"), separators=(",", ":"))
            continue

        gk_track, mid_fr = track_left_gk_from_gkcam(det, device, tmp_mp4, N)
        if os.path.exists(tmp_mp4):
            os.remove(tmp_mp4)

        if gk_track[0] is None:
            print(f"HL#{cid:02d}: GK cam could not lock Left GK")
            smooth_right_gk_in_frames(frs, L, max_step=0.75)
            json.dump(d, open(tac_path, "w"), separators=(",", ":"))
            continue

        # Step 2: Idempotent cleanup of prior Left GK rows + Match-Cam's duplicate Left GK track
        # First strip all existing Left GK rows (is_gk=1, X < L/2) and any previous pid=999
        for fr in frs:
            fr["p"] = [r for r in fr["p"] if not ((r[2] == 1 and r[3] < L * 0.5) or r[0] == 999)]

        # Check remaining is_gk=0 rows belonging to old_lgk_pids:
        # If their clip-wide median stays inside the Left GK box (X < 18m, |Y-34| < 14m),
        # that pid was Match Cam's own Left GK track (previously demoted on some frames, e.g. HL#10 pid=3);
        # strip it so the Left GK isn't duplicated as a phantom Blue outfielder!
        # If its median is far outfield (e.g. HL#24 pid=99 at X=65m), KEEP it untouched!
        demoted_lgk_pids = set()
        for pid in old_lgk_pids:
            rem_pts = [(r[3], r[4]) for fr in frs for r in fr["p"] if r[0] == pid]
            if rem_pts:
                med_x = float(np.median([p[0] for p in rem_pts]))
                med_y = float(np.median([p[1] for p in rem_pts]))
                if med_x < 18.0 and abs(med_y - 34.0) < 14.0:
                    demoted_lgk_pids.add(pid)

        for fr in frs:
            seen_pids = set()
            clean_p = []
            for r in fr["p"]:
                if r[0] in demoted_lgk_pids:
                    continue
                if r[0] in seen_pids:
                    continue
                seen_pids.add(r[0])
                clean_p.append(r)
            fr["p"] = clean_p

        # Step 3: Pick a guaranteed-unused unique pid (never collides with Match Cam pids!)
        all_existing_pids = {r[0] for fr in frs for r in fr["p"]}
        use_pid = 999 if 999 not in all_existing_pids else (max(all_existing_pids) + 100)

        # Step 4: Inject the single authoritative smooth behind-the-goal Left GK on every frame!
        added = 0
        for fi in range(N):
            if gk_track[fi] is None:
                continue
            xp, yp, _ = gk_track[fi]
            # Enforce strict <= 11 simultaneous Blue players when inserting Left GK
            b_rows = [r for r in frs[fi]["p"] if r[1] == 2]
            if len(b_rows) >= 11:
                drop_r = next((r for r in reversed(b_rows) if r[2] == 0), None)
                if drop_r is not None:
                    frs[fi]["p"].remove(drop_r)
            frs[fi]["p"].append([use_pid, 2, 1, round(xp, 2), round(yp, 2)])
            added += 1

        # Step 5: Smooth any single-frame speed blips on the Right GK as well
        smooth_right_gk_in_frames(frs, L, max_step=0.75)

        d["gk_cam_assisted"] = True
        d["gk_cam_frames_added"] = added
        b_ids = {row[0] for fr in frs for row in fr["p"] if row[1] == 2}
        d["blue_tracks"] = len(b_ids)
        json.dump(d, open(tac_path, "w"), separators=(",", ":"))

        mid_i = N // 2
        mx, my, mbox = gk_track[mid_i]
        print(f"HL#{cid:02d} ({h['start_str']}, t_gk={t_gk_s:.1f}s): Clean Left GK pid={use_pid} ({added}/{N}f, stripped_dup={sorted(demoted_lgk_pids)}) -> mid=({mx:.1f}m, {my:.1f}m) [{time.time()-t0:.1f}s]", flush=True)

        # Save visual verification card for 4 key clips (#02, #10, #12, #24)
        if cid in (2, 10, 12, 24) and mid_fr is not None:
            vis = mid_fr.copy()
            if mbox is not None:
                cv2.rectangle(vis, (int(mbox[0]), int(mbox[1])), (int(mbox[2]), int(mbox[3])), (0, 255, 255), 5)
            uv = t2.project_3d_uv(my - 34.0, mx, 0.0)
            if uv:
                cv2.circle(vis, (int(uv[0]*3840), int(uv[1]*2160)), 18, (255, 160, 0), 5)
            left_img = cv2.resize(vis[580:1880, 600:3240], (800, 394))
            # Draw full-pitch 2D radar showing BOTH GKs!
            radar = np.full((394, 620, 3), (38, 92, 24), dtype=np.uint8)
            cv2.rectangle(radar, (18, 18), (602, 376), (220, 220, 220), 2)
            cv2.line(radar, (310, 18), (310, 376), (220, 220, 220), 1)
            for pid, tm, is_gk, px, py in frs[mid_i]["p"]:
                rx = int(18 + (px / L) * 584)
                ry = int(18 + (py / W) * 358)
                col = (0, 130, 255) if tm == 1 else (255, 140, 30)
                cv2.circle(radar, (rx, ry), 10 if is_gk else 7, col, -1)
                cv2.circle(radar, (rx, ry), 10 if is_gk else 7, (0, 255, 255) if is_gk else (20, 20, 20), 2)
                if is_gk:
                    cv2.putText(radar, "GK", (rx - 9, ry + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (10, 10, 10), 1)
            cv2.putText(left_img, f"HL#{cid:02d} GK-CAM ASSIST -> Left GK=({mx:.1f}m, {my:.1f}m)", (14, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            cv2.putText(radar, f"FULL PITCH RADAR (+{added}f GK-Cam Assist)", (24, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
            verify_cards.append(np.hstack([left_img, radar]))

    if verify_cards:
        out_v = os.path.join(verify_dir, "verify_gk_assist.jpg")
        cv2.imwrite(out_v, np.vstack(verify_cards), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("Saved GK-Cam Assist visual verification ->", out_v)
    print(f"=== GK-CAM ASSIST COMPLETE in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
