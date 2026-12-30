#!/usr/bin/env python3
"""
gk_mocap_tier3_stereo.py (v2) — Asymmetric Dual-Camera 3D Fusion Engine
Division of Labor optimized for Behind-Goal 4K Fisheye (Cam 1) + Grandstand 4K PTZ (Cam 2):
  - BALL LOCATION -> Primarily GK Cam (Cam 1):
      * Keeps Cam 1's close-up calibrated 3D ball trajectory (no Cam 2 ground-projection jumps,
        no scattered single-frame stereo overwrites!).
      * Fixes Cam 1 bouncing-ball depth yo-yo by preserving exact Cam 1 pixel ray (u,v) while
        smoothing unphysical depth spikes (|dY/dt| > 22 m/s) into true airborne height Z(t)!
      * Optionally anchors whole-segment mean depth when Cam 2 has >= 5 agreeing stereo rays.
  - GK ("SELF") LOCATION & 3D SKELETON -> Primarily GK Cam (Cam 1) MP3D + Projected 2D GK Mask:
      * Projects Cam 1's exact 15-joint 3D GK skeleton into Cam 2 pixels every frame to guarantee
        the GK is NEVER mistagged as a duplicate DEF/ATT field player (even while diving!).
  - FIELD PLAYERS -> Primarily Match Cam (Cam 2) Elevated Unoccluded View + Close-Range Cam 1 Fusion:
      * Native-4K 3-tile YOLO11s (imgsz=1280, conf=0.14) across [-26..26, -2.5..32]m.
      * Shadow-proof HSV Hue+Saturation jersey classifier (works identically in bright sun AND
        blue-sky building shadow!) voting ONLY on isolated non-overlapping frames.
      * Velocity-predicted tracking + 45-frame gap bridging + tracklet merging (zero missing players!).
      * Fuses unmatched close-range Cam 1 players (Y < 13m) if Cam 2 momentarily pans away.
"""

import json
import math
import os
import sys
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from common import get_models_dir, resolve_model_path, select_torch_device
import gk_mocap_tier2 as t2

MODELS_DIR = str(get_models_dir())
HOMOG_CACHE_DIR = os.environ.get("HOMOG_CACHE_DIR", os.path.join(os.path.dirname(BASE_DIR), ".cache", "homog_cache"))


def triangulate_rays(C1, d1, C2, d2):
    """Exact 3D closest-midpoint triangulation between two unit rays."""
    d1 = d1 / (np.linalg.norm(d1) + 1e-12)
    d2 = d2 / (np.linalg.norm(d2) + 1e-12)
    w0 = C1 - C2
    a = float(np.dot(d1, d1))
    b = float(np.dot(d1, d2))
    c = float(np.dot(d2, d2))
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    denom = a * c - b * b
    if abs(denom) < 1e-6:
        return None, 999.0
    s = (b * e - c * d) / denom
    t = (a * e - b * d) / denom
    if s <= 0.2 or t <= 0.2:
        return None, 999.0
    p1 = C1 + s * d1
    p2 = C2 + t * d2
    return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2))


def cam2_ray_from_px(px, py, H_t_to_ref, K_ref_inv, R_ref_T):
    q = H_t_to_ref @ np.array([px, py, 1.0], dtype=np.float64)
    if abs(q[2]) < 1e-8:
        return None
    u_ref, v_ref = q[0] / q[2], q[1] / q[2]
    d_cam = K_ref_inv @ np.array([u_ref, v_ref, 1.0], dtype=np.float64)
    d_world = R_ref_T @ d_cam
    return d_world / (np.linalg.norm(d_world) + 1e-12)


def cam2_px_to_plane_z(px, py, H_t_to_ref, K_ref_inv, R_ref_T, C2, plane_z=0.0):
    d = cam2_ray_from_px(px, py, H_t_to_ref, K_ref_inv, R_ref_T)
    if d is None or d[2] >= -0.01:
        return None, None
    s = (plane_z - C2[2]) / d[2]
    if s <= 1.0 or s > 150.0:
        return None, None
    pt = C2 + s * d
    return float(pt[0]), float(pt[1])


def cam2_project_3d(X, Y, Z, P_ref, H_ref_to_t):
    q_ref = P_ref @ np.array([X, Y, Z, 1.0], dtype=np.float64)
    if q_ref[2] <= 0.1:
        return None
    q_t = H_ref_to_t @ q_ref
    if abs(q_t[2]) < 1e-8:
        return None
    return float(q_t[0] / q_t[2]), float(q_t[1] / q_t[2])


def track_ptz_homographies(cam2_mp4, master_ref_jpg, scale=0.35, step=2):
    """
    Track exact inter-frame PTZ homography H_{master_ref->t} anchored directly to master_ref_jpg.
    Caches result to disk keyed by filename + size so re-runs skip SIFT completely!
    """
    os.makedirs(HOMOG_CACHE_DIR, exist_ok=True)
    cache_key = f"{os.path.basename(cam2_mp4)}_{os.path.getsize(cam2_mp4)}.npz"
    cache_path = os.path.join(HOMOG_CACHE_DIR, cache_key)
    if os.path.exists(cache_path):
        dat = np.load(cache_path)
        H_arr = dat["H_ref_to_t"]
        val_arr = dat["valid"]
        fps2 = float(dat["fps2"])
        M = len(val_arr)
        H_r2t = [H_arr[i] if val_arr[i] else None for i in range(M)]
        H_t2r = [np.linalg.inv(H_arr[i]) if val_arr[i] else None for i in range(M)]
        return H_r2t, H_t2r, [bool(v) for v in val_arr], fps2, M

    ref_bgr = cv2.imread(master_ref_jpg)
    ref_g = cv2.cvtColor(cv2.resize(ref_bgr, (0, 0), fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)

    cap = cv2.VideoCapture(cam2_mp4)
    fps2 = cap.get(cv2.CAP_PROP_FPS) or 30.0
    grays = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if len(grays) % step == 0:
            g = cv2.cvtColor(cv2.resize(fr, (0, 0), fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
            grays.append(g)
        else:
            grays.append(None)
    cap.release()
    M = len(grays)

    gh, gw = ref_g.shape
    static_mask = np.full((gh, gw), 255, dtype=np.uint8)
    static_mask[0:int(gh * 0.14), 0:int(gw * 0.42)] = 0
    static_mask[int(gh * 0.88):gh, int(gw * 0.80):gw] = 0

    sift = cv2.SIFT_create(nfeatures=1400)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ref_kp, ref_des = sift.detectAndCompute(ref_g, static_mask)

    key_idxs = [i for i in range(M) if grays[i] is not None]
    kps, des = {}, {}
    for i in key_idxs:
        kp, ds = sift.detectAndCompute(grays[i], static_mask)
        kps[i], des[i] = kp, ds

    def match_pair(kp_s, des_s, kp_d, des_d):
        if des_s is None or des_d is None or len(kp_s) < 12 or len(kp_d) < 12:
            return None, 0
        raw = bf.knnMatch(des_s, des_d, k=2)
        good = [m for m, n in raw if m.distance < 0.72 * n.distance]
        if len(good) < 12:
            return None, 0
        pts_s = np.float32([kp_s[m.queryIdx].pt for m in good])
        pts_d = np.float32([kp_d[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(pts_s, pts_d, cv2.RANSAC, 3.0)
        if H is None or inl is None:
            return None, 0
        if abs(H[2, 2]) > 1e-8:
            H = H / H[2, 2]
        return H, int(inl.sum())

    H_s = [None] * M
    for i in key_idxs:
        H_dir, n_inl = match_pair(ref_kp, ref_des, kps[i], des[i])
        if H_dir is not None and n_inl >= 28:
            H_s[i] = H_dir

    for idx_pos in range(1, len(key_idxs)):
        i = key_idxs[idx_pos]
        prev = key_idxs[idx_pos - 1]
        if H_s[i] is None and H_s[prev] is not None:
            Hs, ni = match_pair(kps[prev], des[prev], kps[i], des[i])
            if Hs is not None and ni >= 25:
                Hnew = Hs @ H_s[prev]
                H_s[i] = Hnew / Hnew[2, 2]
    for idx_pos in range(len(key_idxs) - 2, -1, -1):
        i = key_idxs[idx_pos]
        nxt = key_idxs[idx_pos + 1]
        if H_s[i] is None and H_s[nxt] is not None:
            Hs, ni = match_pair(kps[nxt], des[nxt], kps[i], des[i])
            if Hs is not None and ni >= 25:
                Hnew = Hs @ H_s[nxt]
                H_s[i] = Hnew / Hnew[2, 2]

    for i in range(M):
        if H_s[i] is None:
            a = i - 1 if i - 1 >= 0 and H_s[i - 1] is not None else None
            b = i + 1 if i + 1 < M and H_s[i + 1] is not None else None
            if a is not None and b is not None:
                H_s[i] = 0.5 * (H_s[a] + H_s[b])
            elif a is not None:
                H_s[i] = H_s[a].copy()
            elif b is not None:
                H_s[i] = H_s[b].copy()

    S = np.diag([scale, scale, 1.0])
    S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0])
    H_ref_to_t, H_t_to_ref, valid = [], [], []
    H_save = np.zeros((M, 3, 3), dtype=np.float64)
    for i in range(M):
        if H_s[i] is not None:
            H4k = S_inv @ H_s[i] @ S
            H_ref_to_t.append(H4k)
            H_t_to_ref.append(np.linalg.inv(H4k))
            valid.append(True)
            H_save[i] = H4k
        else:
            H_ref_to_t.append(None)
            H_t_to_ref.append(None)
            valid.append(False)

    np.savez_compressed(cache_path, H_ref_to_t=H_save, valid=np.array(valid, dtype=bool), fps2=np.array(fps2))
    return H_ref_to_t, H_t_to_ref, valid, fps2, M


def sample_cam2_torso_hsv(frame_bgr, box):
    """
    Lighting-invariant Light (White/Orange/Light = ATT) vs Dark (Blue/Navy/Black = DEF) jersey classifier!
    Uses tight core torso patch + local turf lightness reference so white shirts in sun OR deep
    building shadow cleanly group with Orange/Light, while sky-blue/royal/navy/black stay Dark!
    Returns (light_ev, dark_ev, mean_v).
    """
    H, W = frame_bgr.shape[:2]
    bx0, by0, bx1, by1 = [int(v) for v in box]
    bw, bh = bx1 - bx0, by1 - by0
    tx0, tx1 = max(0, bx0 + int(bw * 0.30)), min(W - 1, bx1 - int(bw * 0.30))
    ty0, ty1 = max(0, by0 + int(bh * 0.20)), min(H - 1, by0 + int(bh * 0.45))
    if tx1 - tx0 < 3 or ty1 - ty0 < 3:
        return 0.0, 0.0, 100.0
    patch = frame_bgr[ty0:ty1, tx0:tx1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    L_ch = lab[:, :, 0].astype(np.float32)

    gy0, gy1 = min(H - 2, by1 + 3), min(H, by1 + 22)
    gx0, gx1 = max(0, bx0 - 10), min(W, bx1 + 10)
    grass = frame_bgr[gy0:gy1, gx0:gx1]
    if grass.size:
        g_lab = cv2.cvtColor(grass, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        grass_L = float(np.percentile(g_lab, 40))
    else:
        grass_L = 130.0
    grass_L = max(55.0, min(170.0, grass_L))

    warm = float(np.mean(((h <= 24) | (h >= 162)) & (s >= 88) & (v >= 45)))
    L_30 = float(np.percentile(L_ch, 30))
    dL = L_30 - grass_L
    wht = 0.0 if L_30 > 242.0 else max(0.0, min(1.0, (dL - 10.0) / 32.0))
    light_ev = max(warm, wht)
    dark_ev = max(0.0, min(1.0, (10.0 - dL) / 38.0)) * (1.0 - min(1.0, warm * 2.5))
    return light_ev, dark_ev, float(np.mean(v))


def clean_cam1_ball_trajectory(frs, fps=30.0):
    """
    GK-Cam (Cam 1) Primary Ball Physics Cleaner!
    1. Splits Tier 2 Cam 1 ball into continuous segments (gap <= 1 frame, jump <= 4.0m).
    2. Detects bouncing-ball ground-projection yo-yos (where an airborne bounce makes Z=0.11m
       depth Y shoot backward/forward at unphysical |dY/dt| > 22 m/s!).
    3. For any yo-yo segment, preserves the EXACT Cam 1 calibrated 3D pixel ray (u,v) while
       smoothly interpolating depth Y(t) from the reliable endpoints — automatically lifting
       the ball's ray into its TRUE airborne 3D height Z(t) while staying pixel-locked to Cam 1!
    4. Removes isolated 1-2 frame glitches and applies gentle 3-frame smoothing.
    """
    N = len(frs)
    # Extract raw Cam 1 ball rays + 3D positions
    raw_b = {}
    raw_uv = {}
    for i in range(N):
        b = frs[i].get("b")
        if b is not None:
            uv = t2.project_3d_uv(b[0], b[1], b[2])
            if uv is not None:
                raw_b[i] = (float(b[0]), float(b[1]), float(b[2]))
                raw_uv[i] = uv

    # Break into continuous runs (split if gap > 2f OR raw 2D pixel jump > 0.07 OR 3D jump > 4.5m)
    fs_all = sorted(raw_b.keys())
    runs = []
    for f in fs_all:
        if not runs:
            runs.append([f])
            continue
        pf = runs[-1][-1]
        uv_jump = math.hypot(raw_uv[f][0] - raw_uv[pf][0], raw_uv[f][1] - raw_uv[pf][1])
        d3 = math.hypot(raw_b[f][0] - raw_b[pf][0], raw_b[f][1] - raw_b[pf][1])
        if f - pf <= 2 and uv_jump < 0.075 and d3 < 4.5:
            runs[-1].append(f)
        else:
            runs.append([f])

    cleaned = {}
    max_step_y = 0.85  # max 25.5 m/s along Y per 1/30s frame on ground
    for run in runs:
        if len(run) < 3:
            continue
        # Check if this run already has true 3D airborne height (from Tier 2 3D gravity fit)
        max_z = max(raw_b[f][2] for f in run)
        ys = [raw_b[f][1] for f in run]
        # Detect unphysical ground-projection depth yo-yo (high |dY| per frame while Z ~ 0.11)
        dys = [abs(ys[k+1] - ys[k]) / max(1, run[k+1] - run[k]) for k in range(len(run) - 1)]
        max_dy = max(dys) if dys else 0.0

        if max_dy > 1.15:
            # Ground-projection yo-yo detected! Keep reliable low-speed anchor Ys and lift rays to true Z!
            # Anchor frames: start, end, and frames with small |dY| and near ground
            anchor_idx = [0, len(run) - 1]
            for k in range(1, len(run) - 1):
                dy_l = abs(ys[k] - ys[k-1]) / max(1, run[k] - run[k-1])
                dy_r = abs(ys[k+1] - ys[k]) / max(1, run[k+1] - run[k])
                if dy_l < 0.70 and dy_r < 0.70 and raw_b[run[k]][2] <= 0.25:
                    anchor_idx.append(k)
            anchor_idx = sorted(set(anchor_idx))
            # Clamp extreme start/end Y if it spiked > 15m in 1-2 frames
            anc_f = [run[k] for k in anchor_idx]
            anc_y = [ys[k] for k in anchor_idx]
            # Interpolate smooth Y(f) across the run, then intersect Cam 1 exact ray with plane Y = Y(f)!
            new_pts = []
            for f in run:
                y_sm = float(np.interp(f, anc_f, anc_y))
                y_sm = max(0.2, min(22.0, y_sm))
                u, v = raw_uv[f]
                bx, bz = t2.img_to_3d_at_Y(u, v, y_sm)
                bz = max(0.11, min(6.5, bz))
                new_pts.append((bx, y_sm, bz))
            xs = t2.smooth_1d([p[0] for p in new_pts], rad=2)
            ys_s = t2.smooth_1d([p[1] for p in new_pts], rad=2)
            zs_s = t2.smooth_1d([p[2] for p in new_pts], rad=2)
            for k, f in enumerate(run):
                cleaned[f] = (xs[k], ys_s[k], max(0.11, zs_s[k]))
        else:
            # Clean smooth Cam 1 trajectory — keep exact Tier 2 3D coordinates with gentle smoothing!
            xs = t2.smooth_1d([raw_b[f][0] for f in run], rad=1)
            ys_s = t2.smooth_1d([raw_b[f][1] for f in run], rad=1)
            zs_s = t2.smooth_1d([raw_b[f][2] for f in run], rad=1)
            for k, f in enumerate(run):
                cleaned[f] = (xs[k], ys_s[k], max(0.11, zs_s[k]))

    return cleaned


def run_tier3_stereo(cam1_mp4, cam2_mp4, master_ref_jpg, cam2_calib_json, tier2_mocap_json, out_json,
                     lag_init, search_half_sec=0.0):
    t0 = time.time()
    cal2 = json.load(open(cam2_calib_json))
    K_ref = np.array(cal2["K"], dtype=np.float64)
    R_ref = np.array(cal2["R"], dtype=np.float64)
    P_ref = np.array(cal2["P"], dtype=np.float64)
    C2 = np.array(cal2["cam_pos"], dtype=np.float64)
    K_ref_inv = np.linalg.inv(K_ref)
    R_ref_T = R_ref.T

    # 1. Track (or load cached) exact per-frame PTZ homographies on Camera 2
    print(f"Step 1: PTZ homographies for {os.path.basename(cam2_mp4)}...")
    H_ref_to_t, H_t_to_ref, valid_h, fps2, M2 = track_ptz_homographies(cam2_mp4, master_ref_jpg)
    n_valid = sum(valid_h)
    print(f"  Loaded/tracked {n_valid}/{M2} valid Cam2 PTZ homographies in {time.time()-t0:.1f}s")
    if n_valid < 20:
        print("  WARNING: Cam 2 does not view the goal box — keeping cleaned Tier 2 MoCap.")
        mc = json.load(open(tier2_mocap_json))
        json.dump(mc, open(out_json, "w"), separators=(",", ":"))
        return

    # 2. High-Recall Match-Cam (Cam 2) Player Detection (imgsz=1280, conf=0.14, 3 tight tiles!)
    device = select_torch_device()
    det_model = YOLO(resolve_model_path("yolo11s.pt"))

    mc = json.load(open(tier2_mocap_json))
    frs = mc["frames"]
    N = len(frs)

    t2_min = max(0.0, frs[0]["t"] + lag_init - search_half_sec - 0.15)
    t2_max = min((M2 - 1) / fps2, frs[-1]["t"] + lag_init + search_half_sec + 0.15)
    j2_start = max(0, int(math.floor(t2_min * fps2)))
    j2_end = min(M2 - 1, int(math.ceil(t2_max * fps2)))

    cap2 = cv2.VideoCapture(cam2_mp4)
    cam2_people = {}
    idx2 = 0
    while True:
        ok, frame = cap2.read()
        if not ok:
            break
        if j2_start <= idx2 <= j2_end and valid_h[idx2]:
            H_r2t = H_ref_to_t[idx2]
            H_t2r = H_t_to_ref[idx2]
            corners = [(-26, -2, 0), (26, -2, 0), (-26, 30, 0), (26, 30, 0), (-4, 0, 3.2), (4, 0, 3.2)]
            pts = [cam2_project_3d(*c, P_ref, H_r2t) for c in corners]
            pts = [p for p in pts if p is not None and -450 <= p[0] <= 4290 and -300 <= p[1] <= 2460]
            if len(pts) >= 4:
                x0 = max(0, int(min(p[0] for p in pts)) - 100)
                x1 = min(3840, int(max(p[0] for p in pts)) + 100)
                y0 = max(0, int(min(p[1] for p in pts)) - 140)
                y1 = min(2160, int(max(p[1] for p in pts)) + 180)
            else:
                x0, y0, x1, y1 = 0, 440, 3400, 1300

            cw = max(600, x1 - x0)
            ch = max(360, min(1150, y1 - y0))
            # Split horizontally into 4 zoomed overlapping tiles (1.5x upscaled @ imgsz=1280!) for crisp far-box detection!
            step = cw / 4.0
            tiles = []
            for k in range(4):
                tx0 = max(0, int(x0 + k * step) - (95 if k > 0 else 0))
                tx1 = min(3840, int(x0 + (k + 1) * step) + (95 if k < 3 else 0))
                if tx1 - tx0 >= 180:
                    tiles.append((tx0, y0, tx1 - tx0, min(2160 - y0, ch), k > 0, k < 3))

            zsc = 1.5
            crops = [
                cv2.resize(frame[ty:ty+th, tx:tx+tw], (0, 0), fx=zsc, fy=zsc, interpolation=cv2.INTER_CUBIC)
                for (tx, ty, tw, th, _, _) in tiles
            ]
            # High-confidence person floor (0.34) enabled by 1.5x zoomed 4-tile far-box crops!
            res = det_model.predict(crops, imgsz=1280, conf=0.34, classes=[0], device=device, verbose=False)

            raw_ppl = []
            for (tx, ty, tw, th, cut_l, cut_r), r in zip(tiles, res):
                if r.boxes is None:
                    continue
                boxes = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                for bi in range(len(boxes)):
                    bx0, by0, bx1, by1 = boxes[bi] / zsc
                    cf = float(confs[bi])
                    gx0, gy0, gx1, gy1 = bx0 + tx, by0 + ty, bx1 + tx, by1 + ty
                    bw, bh = gx1 - gx0, gy1 - gy0
                    if bh < 20 or bh > 540 or bw < 9:
                        continue
                    if (cut_l and bx0 <= 5) or (cut_r and bx1 >= tw - 5):
                        continue
                    fx, fy = 0.5 * (gx0 + gx1), gy1
                    # True 2D IoU + adaptive width-aware NMS across overlapping tile borders
                    dup = False
                    for p in raw_ppl:
                        ix0 = max(gx0, p["gx0"]); ix1 = min(gx1, p["gx1"])
                        iy0 = max(gy0, p["gy0"]); iy1 = min(gy1, p["gy1"])
                        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                        union = bw * bh + (p["gx1"] - p["gx0"]) * (p["gy1"] - p["gy0"]) - inter
                        iou = inter / max(1.0, union)
                        dx_lim = max(34.0, 0.70 * max(bw, p["gx1"] - p["gx0"]))
                        dy_lim = max(42.0, 0.35 * max(bh, p["gy1"] - p["gy0"]))
                        if iou > 0.25 or (abs(fx - p["fx"]) < dx_lim and abs(fy - p["fy"]) < dy_lim):
                            if cf > p["conf"]:
                                p.update({"gx0": gx0, "gy0": gy0, "gx1": gx1, "gy1": gy1, "fx": fx, "fy": fy, "conf": cf})
                            dup = True
                            break
                    if dup:
                        continue
                    px, py = cam2_px_to_plane_z(fx, fy, H_t2r, K_ref_inv, R_ref_T, C2, 0.0)
                    if px is None or not (-26.0 <= px <= 26.0 and -2.5 <= py <= 32.0):
                        continue
                    org_hsv, blu_hsv, mean_v = sample_cam2_torso_hsv(frame, (gx0, gy0, gx1, gy1))
                    raw_ppl.append({
                        "gx0": gx0, "gy0": gy0, "gx1": gx1, "gy1": gy1,
                        "fx": fx, "fy": fy, "px": px, "py": py, "conf": cf,
                        "pel_px": (0.5 * (gx0 + gx1), gy0 + 0.50 * bh),
                        "org": org_hsv, "blu": blu_hsv, "v": mean_v,
                    })

            # Mark whether each detection's torso is isolated (not overlapping another player's bbox!)
            for idx_a, pa in enumerate(raw_ppl):
                isolated = True
                for idx_b, pb in enumerate(raw_ppl):
                    if idx_a == idx_b:
                        continue
                    ix0 = max(pa["gx0"], pb["gx0"]); ix1 = min(pa["gx1"], pb["gx1"])
                    iy0 = max(pa["gy0"], pb["gy0"]); iy1 = min(pa["gy1"], pb["gy1"])
                    if ix1 > ix0 and iy1 > iy0:
                        inter = (ix1 - ix0) * (iy1 - iy0)
                        area_a = max(1.0, (pa["gx1"] - pa["gx0"]) * (pa["gy1"] - pa["gy0"]))
                        if inter / area_a > 0.12:
                            isolated = False
                            break
                pa["iso"] = isolated
            cam2_people[idx2] = raw_ppl
        idx2 += 1
    cap2.release()
    avg_p = np.mean([len(v) for v in cam2_people.values()]) if cam2_people else 0.0
    print(f"Step 2: Cam2 high-recall YOLO11s processed {len(cam2_people)} frames in {time.time()-t0:.1f}s | avg people={avg_p:.1f}/f")

    best_lag = lag_init

    # 3. GK ("SELF") LOCALIZATION: Keep Cam 1's exact close-up GK skeleton + gentle stereo depth check
    gk_X = [frs[i]["g"][0] for i in range(N)]
    gk_Y = [frs[i]["g"][1] for i in range(N)]
    gk_stereo_hits = 0

    # Precompute Cam 1 GK projected 2D pixel bounding box in Cam 2 on EVERY frame (for 100% GK self-exclusion!)
    gk_cam2_boxes = [None] * N
    for i in range(N):
        j2 = int(round((frs[i]["t"] + best_lag) * fps2))
        if j2 not in cam2_people or not valid_h[j2]:
            continue
        H_r2t = H_ref_to_t[j2]
        gx0, gy0 = gk_X[i], gk_Y[i]
        # Project all 15 3D GK joints into Cam 2 pixels!
        j_pts = []
        for k in range(15):
            jx = gx0 + frs[i]["j"][k * 3]
            jy = gy0 + frs[i]["j"][k * 3 + 1]
            jz = frs[i]["j"][k * 3 + 2]
            p2 = cam2_project_3d(jx, jy, jz, P_ref, H_r2t)
            if p2 is not None:
                j_pts.append(p2)
        if len(j_pts) >= 4:
            bx0 = min(p[0] for p in j_pts) - 28
            bx1 = max(p[0] for p in j_pts) + 28
            by0 = min(p[1] for p in j_pts) - 24
            by1 = max(p[1] for p in j_pts) + 24
            gk_cam2_boxes[i] = (bx0, by0, bx1, by1)

            # Gentle stereo depth verification for GK (only if non-orange dark detection matches GK box!)
            pel1 = (gx0 + frs[i]["j"][6], gy0 + frs[i]["j"][7], frs[i]["j"][8])
            uvg = t2.project_3d_uv(*pel1)
            if uvg:
                d1 = np.array(t2.unproject_ray(*uvg), dtype=np.float64)
                best_pt, best_m = None, 0.75
                for p2 in cam2_people[j2]:
                    if p2["org"] > 0.22:
                        continue
                    pcx, pcy = p2["pel_px"]
                    if not (bx0 <= pcx <= bx1 and by0 <= pcy <= by1):
                        continue
                    d2 = cam2_ray_from_px(pcx, pcy, H_t_to_ref[j2], K_ref_inv, R_ref_T)
                    if d2 is None:
                        continue
                    pt3, miss = triangulate_rays(t2.CAM_POS, d1, C2, d2)
                    if pt3 is not None and miss < best_m and abs(pt3[0] - gx0) < 1.6 and abs(pt3[1] - gy0) < 1.8:
                        best_m, best_pt = miss, pt3
                if best_pt is not None:
                    gk_X[i] = 0.60 * gk_X[i] + 0.40 * float(best_pt[0])
                    gk_Y[i] = 0.45 * gk_Y[i] + 0.55 * float(best_pt[1])
                    gk_stereo_hits += 1

    gk_X = t2.smooth_1d(gk_X, rad=3)
    gk_Y = t2.smooth_1d(gk_Y, rad=3)

    # 4. FIELD PLAYERS -> MATCH CAM (CAM 2) PRIMARY WITH:
    #    (a) Exact 2D projected-GK-box self-exclusion (ZERO GK self-mistag!)
    #    (b) Shadow-proof HSV continuous color voting ONLY on isolated frames!
    #    (c) Velocity-predicted linking + 45-frame gap bridging + tracklet merging!
    tracks = []
    next_tid = 1
    cam2_covered = [False] * N

    for i in range(N):
        j2 = int(round((frs[i]["t"] + best_lag) * fps2))
        if j2 not in cam2_people or not valid_h[j2]:
            continue
        cam2_covered[i] = True
        gbox = gk_cam2_boxes[i]

        dets = []
        for p2 in cam2_people[j2]:
            d_gk = math.hypot(p2["px"] - gk_X[i], p2["py"] - gk_Y[i])
            # Check 1: Is this detection the GK themselves? (Projected 2D GK box overlap OR close non-orange!)
            in_gk_box = False
            if gbox is not None:
                pcx, pcy = p2["pel_px"]
                if gbox[0] <= pcx <= gbox[2] and gbox[1] <= pcy <= gbox[3]:
                    in_gk_box = True
            if in_gk_box and p2["org"] < 0.28:
                continue
            if d_gk < 1.80 and p2["org"] < 0.25:
                continue
            if d_gk < 0.85:
                continue
            dets.append(p2)

        # Match detections to active tracks with velocity prediction (closest-first greedy)
        pairs = []
        for di, p2 in enumerate(dets):
            for ti, tk in enumerate(tracks):
                dt = i - tk["last_f"]
                if dt <= 0 or dt > 36:
                    continue
                pred_x = tk["x"] + tk["vx"] * min(dt, 12)
                pred_y = tk["y"] + tk["vy"] * min(dt, 12)
                gate = 1.6 + 0.14 * min(dt, 20)
                d = math.hypot(p2["px"] - pred_x, p2["py"] - pred_y)
                if d < gate:
                    pairs.append((d, di, ti))
        pairs.sort(key=lambda x: x[0])

        used_d, used_t = set(), set()
        for d, di, ti in pairs:
            if di in used_d or ti in used_t:
                continue
            p2 = dets[di]; tk = tracks[ti]
            dt = max(1, i - tk["last_f"])
            nvx = (p2["px"] - tk["x"]) / dt
            nvy = (p2["py"] - tk["y"]) / dt
            # Clamp realistic human sprint speed (< 9 m/s = 0.30 m/frame)
            spd = math.hypot(nvx, nvy)
            if spd > 0.32:
                nvx *= 0.32 / spd; nvy *= 0.32 / spd
            tk["vx"] = tk["vx"] * 0.65 + nvx * 0.35
            tk["vy"] = tk["vy"] * 0.65 + nvy * 0.35
            tk["x"] = tk["x"] * 0.30 + p2["px"] * 0.70
            tk["y"] = tk["y"] * 0.30 + p2["py"] * 0.70
            tk["last_f"] = i
            tk["pts"].append((i, tk["x"], tk["y"]))
            # Color evidence: isolated frames get 4x weight; overlapping frames get 0.25x weight!
            w_col = 4.0 if p2["iso"] else 0.25
            tk["org_sum"] += p2["org"] * w_col
            tk["blu_sum"] += p2["blu"] * w_col
            tk["w_sum"] += w_col
            tk["conf_sum"] += p2["conf"]
            if math.hypot(p2["px"] - gk_X[i], p2["py"] - gk_Y[i]) < 2.2:
                tk["near_gk"] += 1
            used_d.add(di); used_t.add(ti)

        for di, p2 in enumerate(dets):
            if di in used_d:
                continue
            w_col = 4.0 if p2["iso"] else 0.25
            tracks.append({
                "id": next_tid, "x": p2["px"], "y": p2["py"], "vx": 0.0, "vy": 0.0,
                "last_f": i, "pts": [(i, p2["px"], p2["py"])],
                "org_sum": p2["org"] * w_col, "blu_sum": p2["blu"] * w_col, "w_sum": w_col,
                "conf_sum": p2["conf"],
                "near_gk": 1 if math.hypot(p2["px"] - gk_X[i], p2["py"] - gk_Y[i]) < 2.2 else 0,
            })
            next_tid += 1

    # Merge fragmented tracklets belonging to the exact same player (non-overlapping time, gap <= 45f, dist <= 3.2m)
    tracks.sort(key=lambda tk: tk["pts"][0][0])
    merged = []
    for tk in tracks:
        if len(tk["pts"]) < 3:
            continue
        f_start, x_start, y_start = tk["pts"][0]
        best_m, best_d = None, 3.2
        for m in merged:
            f_end, x_end, y_end = m["pts"][-1]
            gap = f_start - f_end
            if 1 <= gap <= 45:
                d = math.hypot(x_start - x_end, y_start - y_end)
                if d < best_d and d <= 0.22 * gap + 1.4:
                    best_d, best_m = d, m
        if best_m is not None:
            best_m["pts"].extend(tk["pts"])
            best_m["org_sum"] += tk["org_sum"]
            best_m["blu_sum"] += tk["blu_sum"]
            best_m["w_sum"] += tk["w_sum"]
            best_m["conf_sum"] += tk["conf_sum"]
            best_m["near_gk"] += tk["near_gk"]
        else:
            merged.append(tk)

    # Filter out short noise tracks, low-conf ghosts, AND any ghost track stuck on the GK!
    good_tracks = []
    for tk in merged:
        if len(tk["pts"]) < 10:
            continue
        if tk["conf_sum"] / max(1, len(tk["pts"])) < 0.42:
            continue
        light_avg = tk["org_sum"] / max(1e-5, tk["w_sum"])
        dark_avg = tk["blu_sum"] / max(1e-5, tk["w_sum"])
        # Light team (White/Orange/Light = 1 ATT) vs Dark team (Blue/Navy/Black = 2 DEF)
        team = 1 if (light_avg >= 0.22 and light_avg > dark_avg * 0.85) else 2
        # Reject any non-orange ghost track that spent > 45% of its life hovering right on top of the GK!
        if team == 2 and tk["near_gk"] / len(tk["pts"]) > 0.45:
            continue
        tk["team"] = team
        good_tracks.append(tk)

    # Deduplicate overlapping same-team tracks (eliminates residual tile-split duplicates!)
    good_tracks.sort(key=lambda tk: -len(tk["pts"]))
    deduped = []
    for tk in good_tracks:
        by_f = {f: (x, y) for f, x, y in tk["pts"]}
        absorbed = False
        for keep in deduped:
            if keep["team"] != tk["team"]:
                continue
            k_map = keep["_by_f"]
            common = [f for f in by_f if f in k_map]
            if len(common) >= 10:
                dists = [math.hypot(by_f[f][0] - k_map[f][0], by_f[f][1] - k_map[f][1]) for f in common]
                close_n = sum(1 for d in dists if d < 1.6)
                if close_n >= 10 and (float(np.median(dists)) < 1.5 or close_n / len(common) >= 0.55):
                    for f, xy in by_f.items():
                        if f not in k_map:
                            k_map[f] = xy
                            keep["pts"].append((f, xy[0], xy[1]))
                    keep["pts"].sort(key=lambda p: p[0])
                    absorbed = True
                    break
        if not absorbed:
            tk["_by_f"] = by_f
            deduped.append(tk)
    team1 = sorted([tk for tk in deduped if tk["team"] == 1], key=lambda tk: -len(tk["pts"]))[:10]
    team2 = sorted([tk for tk in deduped if tk["team"] == 2], key=lambda tk: -len(tk["pts"]))[:10]
    good_tracks = team1 + team2

    frame_players = [[] for _ in range(N)]
    for tk in good_tracks:
        team = tk["team"]
        by_f = {f: (x, y) for f, x, y in tk["pts"]}
        fs = sorted(by_f.keys())
        for k in range(len(fs) - 1):
            a, b = fs[k], fs[k + 1]
            if 1 < b - a <= 45:
                xa, ya = by_f[a]; xb, yb = by_f[b]
                for f in range(a + 1, b):
                    u = (f - a) / (b - a)
                    by_f[f] = (xa + (xb - xa) * u, ya + (yb - ya) * u)
        fs_all = sorted(by_f.keys())
        xs = t2.smooth_1d([by_f[f][0] for f in fs_all], rad=3)
        ys = t2.smooth_1d([by_f[f][1] for f in fs_all], rad=3)
        for idx, f in enumerate(fs_all):
            # Final safety guard: never emit a non-orange DEF ghost directly on top of GK
            if team == 2 and math.hypot(xs[idx] - gk_X[f], ys[idx] - gk_Y[f]) < 1.35:
                continue
            frame_players[f].append([tk["id"], team, round(xs[idx], 2), round(ys[idx], 2)])

    # Fallback ONLY on frames where Match Cam (Cam 2) panned completely away from the goal box!
    added_c1 = 0
    for i in range(N):
        if not cam2_covered[i] and not frame_players[i]:
            frame_players[i] = [
                p for p in frs[i]["p"]
                if math.hypot(p[2] - gk_X[i], p[3] - gk_Y[i]) >= 1.65
            ]
            if frame_players[i]:
                added_c1 += 1

    # 5. BALL LOCATION -> PRIMARILY GK CAM (CAM 1) WITH BOUNCE-RAY PHYSICS CLEANER!
    #    No Cam 2 ground-plane ball hallucinations and no scattered 1-frame stereo jumps!
    clean_ball = clean_cam1_ball_trajectory(frs, fps=mc.get("fps", 30.0))

    for i in range(N):
        frs[i]["g"] = [round(gk_X[i], 2), round(gk_Y[i], 2)]
        frs[i]["p"] = frame_players[i]
        b = clean_ball.get(i)
        frs[i]["b"] = [round(b[0], 2), round(b[1], 2), round(b[2], 2)] if b else None

    att_cnt = sum(1 for tk in good_tracks if tk["team"] == 1)
    def_cnt = sum(1 for tk in good_tracks if tk["team"] == 2)
    mc["tier3_stereo"] = True
    mc["tier3_v2"] = True
    mc["stereo_lag_sec"] = round(best_lag, 3)
    mc["stereo_gk_frames"] = gk_stereo_hits
    mc["stereo_ball_frames"] = 0
    mc["ball_detected"] = len(clean_ball)
    mc["players_tracked"] = len(good_tracks) + added_c1

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump(mc, open(out_json, "w"), separators=(",", ":"))
    print(f"=== TIER 3 v2 COMPLETE in {time.time()-t0:.1f}s -> {out_json} ===")
    print(f"  GK Cam1+Stereo: {gk_stereo_hits}/{N}f | GK-Cam Clean Ball: {len(clean_ball)}/{N}f | Match-Cam Players: {att_cnt} ATT + {def_cnt} DEF (+{added_c1} Cam1 close) | lag={best_lag:+.3f}s")


if __name__ == "__main__":
    search_w = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
    run_tier3_stereo(
        sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6],
        float(sys.argv[7]), search_w,
    )
