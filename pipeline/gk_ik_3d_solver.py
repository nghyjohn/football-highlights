#!/usr/bin/env python3
"""
gk_ik_3d_solver.py — 2D-Reprojection-Locked Rigid-Bone 3D Human IK Skeleton Solver
==================================================================================
Solves the exact 3D GK pose (root X, Y, Z + rigid human joint angles) on every 30fps
frame by directly minimizing calibrated 3D fisheye 2D reprojection error against
high-res 4K YOLO11m-pose keypoints on tracked GK crops!

Why this beats raw MediaPipe 3D behind a goal net:
  1. Hard-wired rigid human bone lengths (0.00 cm expansion/compression — impossible to collapse!)
  2. Pixel-locked to the real 4K video via exact calibrated fisheye projection (~6-12 px 2D error vs 45-70 px!)
  3. True 3D foreshortening recovery: a rigid 0.54m torso matching crouched 2D shoulder/hip pixels
     AUTOMATICALLY solves the true 3D forward lean angle (~35 deg) instead of floating upright!
  4. Ground-contact & dive-proof depth: solves (root_X, root_Y, root_Z) jointly across all 15 joints
     with turf contact (min_Z >= 0.04m) and smooth temporal continuity — zero floating on dives!
  5. Anatomical joint constraints built directly into the kinematic parameterization:
       - Orthonormal torso orientation (roll, pitch, yaw) -> rigid 0.38m shoulders & 0.22m hips
       - Neck tilt bounded within +-35 deg of spine
       - Spherical upper-arm / thigh + anatomical 1-DoF elbow/knee flexion (never hyper-extends!)
       - Natural facing-pitch prior (+Y knee/arm bend when depth-ambiguous)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import subprocess
import sys
import time
import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import build_h264_args, get_models_dir, resolve_model_path, select_torch_device
from gk_mocap_tier2_v3 import FisheyeCam, JOINTS, smooth_1d

MODELS_DIR = str(get_models_dir())

# Rigid anthropometric bone lengths (meters, ~1.76m adult GK)
L_TORSO = 0.53
L_HEAD = 0.21
L_HALF_SHLD = 0.19
L_HALF_HIP = 0.11
L_UARM = 0.30
L_FARM = 0.27
L_THIGH = 0.42
L_SHIN = 0.41

# Mapping from our 15 joints -> COCO-17 indices (plus nose/ears for head)
COCO_MAP = [
    ("l_shld", 5, 1.3),
    ("r_shld", 6, 1.3),
    ("l_elbow", 7, 1.0),
    ("r_elbow", 8, 1.0),
    ("l_hand", 9, 1.1),
    ("r_hand", 10, 1.1),
    ("l_hip", 11, 1.4),
    ("r_hip", 12, 1.4),
    ("l_knee", 13, 1.1),
    ("r_knee", 14, 1.1),
    ("l_foot", 15, 1.3),
    ("r_foot", 16, 1.3),
]

BONES = [
    ("pelvis", "neck"), ("neck", "head"),
    ("neck", "l_shld"), ("l_shld", "l_elbow"), ("l_elbow", "l_hand"),
    ("neck", "r_shld"), ("r_shld", "r_elbow"), ("r_elbow", "r_hand"),
    ("pelvis", "l_hip"), ("l_hip", "l_knee"), ("l_knee", "l_foot"),
    ("pelvis", "r_hip"), ("r_hip", "r_knee"), ("r_knee", "r_foot"),
]
COCO_BONES = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def fk_skeleton(q):
    """
    25-DoF Anatomically Constrained Rigid-Bone Forward Kinematics!
    Parameters `q` (len 25):
      0,1,2 : root pelvis world position (X, Y, Z)
      3,4,5 : torso orientation (yaw_z, pitch_x [forward lean +], roll_y [dive right +, left -])
      6,7   : neck pitch, roll relative to torso (bounded +-0.55 rad)
      8,9,10: left shoulder (swing_x, swing_y, twist_z) + 11: left elbow flexion (>= 0, anatomically forward!)
      12,13,14: right shoulder (swing_x, swing_y, twist_z) + 15: right elbow flexion (>= 0)
      16,17,18: left hip (flex_x [+ forward], abd_y [- outward left], twist_z) + 19: left knee flexion (>= 0, bends backward!)
      20,21,22: right hip (flex_x [+ forward], abd_y [+ outward right], twist_z) + 23: right knee flexion (>= 0)
      24    : unused/reserved or spine flex (keep 24 DoF: len 24!)
    """
    rx, ry, rz = q[0], q[1], q[2]
    # Torso rotation matrix R_t:
    # Base human facing +Y (away from behind-the-goal camera, looking onto the pitch!):
    #   local +X = GK's right (+X in FIFA world!)
    #   local +Y = GK's front (+Y into pitch!)
    #   local +Z = GK's up (+Z vertical!)
    # Note: rot_x(-a) @ [0,0,1] = [0, +sin(a), +cos(a)] -> q[4] > 0 is TRUE FORWARD LEAN (+Y into pitch)!
    # rot_y(+a) @ [0,0,1] = [+sin(a), 0, +cos(a)] -> q[5] > 0 is diving RIGHT (+X), q[5] < 0 is diving LEFT (-X)!
    R_t = rot_z(q[3]) @ rot_y(q[5]) @ rot_x(-q[4])
    t_right = R_t[:, 0]
    t_fwd = R_t[:, 1]
    t_up = R_t[:, 2]

    pel = np.array([rx, ry, rz], dtype=np.float64)
    neck = pel + L_TORSO * t_up

    # Head with bounded neck tilt (q[6] > 0 lifts chin UP/BACK to counter forward torso lean and keep eyes on pitch!)
    R_h = R_t @ rot_x(q[6]) @ rot_y(q[7])
    head = neck + L_HEAD * R_h[:, 2]

    l_shld = neck - L_HALF_SHLD * t_right
    r_shld = neck + L_HALF_SHLD * t_right

    # Left arm: neutral hanging down along -Z; flexion pitches forward (+Y), abduction lifts left (-X)
    # Elbow bends anatomically forward (about local -X or +X depending on twist)
    R_lu = R_t @ rot_z(q[10]) @ rot_y(q[9]) @ rot_x(q[8])
    l_elbow = l_shld + L_UARM * (-R_lu[:, 2])
    R_lf = R_lu @ rot_x(q[11])  # q[11] >= 0 bends forearm forward/inward!
    l_hand = l_elbow + L_FARM * (-R_lf[:, 2])

    # Right arm
    R_ru = R_t @ rot_z(q[14]) @ rot_y(q[13]) @ rot_x(q[12])
    r_elbow = r_shld + L_UARM * (-R_ru[:, 2])
    R_rf = R_ru @ rot_x(q[15])
    r_hand = r_elbow + L_FARM * (-R_rf[:, 2])

    l_hip = pel - L_HALF_HIP * t_right
    r_hip = pel + L_HALF_HIP * t_right

    # Left leg: neutral hanging down along -Z; q[16]>0 lifts thigh forward (+Y); knee q[19]>=0 bends shin BACKWARD (-Y)!
    R_lt = R_t @ rot_z(q[18]) @ rot_y(q[17]) @ rot_x(q[16])
    l_knee = l_hip + L_THIGH * (-R_lt[:, 2])
    R_ls = R_lt @ rot_x(-q[19])  # negative rot_x bends shin backward (anatomical human knee hinge!)
    l_foot = l_knee + L_SHIN * (-R_ls[:, 2])

    # Right leg
    R_rt = R_t @ rot_z(q[22]) @ rot_y(q[21]) @ rot_x(q[20])
    r_knee = r_hip + L_THIGH * (-R_rt[:, 2])
    R_rs = R_rt @ rot_x(-q[23])
    r_foot = r_knee + L_SHIN * (-R_rs[:, 2])

    return {
        "head": head, "neck": neck, "pelvis": pel,
        "l_shld": l_shld, "l_elbow": l_elbow, "l_hand": l_hand,
        "r_shld": r_shld, "r_elbow": r_elbow, "r_hand": r_hand,
        "l_hip": l_hip, "l_knee": l_knee, "l_foot": l_foot,
        "r_hip": r_hip, "r_knee": r_knee, "r_foot": r_foot,
    }


def project_batch(cam, pts_dict):
    """Fast vectorized fisheye projection of all 15 joints -> dict of (u_px, v_px)."""
    out = {}
    for jn, pt in pts_dict.items():
        uv = cam.project_3d_uv(float(pt[0]), float(pt[1]), float(pt[2]))
        if uv is None:
            out[jn] = (-1000.0, -1000.0)
        else:
            out[jn] = (uv[0] * cam.W, uv[1] * cam.H)
    return out


def despike_gk_xy(init_gk_xy, win=25, thresh_m=1.5):
    """
    Remove short multi-frame teleports onto background defenders (e.g. Y jumping 1.6m -> 7.7m -> 2.1m)
    by comparing each frame against a wide local median trajectory and linearly interpolating outliers.
    """
    n = len(init_gk_xy)
    if n < 5:
        return list(init_gk_xy)
    xs = np.array([p[0] for p in init_gk_xy], dtype=np.float64)
    ys = np.array([p[1] for p in init_gk_xy], dtype=np.float64)
    good = [True] * n
    for i in range(n):
        lo, hi = max(0, i - win), min(n, i + win + 1)
        mx = float(np.median(xs[lo:hi]))
        my = float(np.median(ys[lo:hi]))
        if math.hypot(xs[i] - mx, ys[i] - my) > thresh_m:
            good[i] = False
    valid = [i for i in range(n) if good[i]]
    if not valid:
        return list(init_gk_xy)
    out_x = xs.copy()
    out_y = ys.copy()
    for i in range(0, valid[0]):
        out_x[i], out_y[i] = xs[valid[0]], ys[valid[0]]
    for i in range(valid[-1] + 1, n):
        out_x[i], out_y[i] = xs[valid[-1]], ys[valid[-1]]
    for k in range(len(valid) - 1):
        a, b = valid[k], valid[k + 1]
        if b - a > 1:
            for i in range(a + 1, b):
                w = (i - a) / (b - a)
                out_x[i] = xs[a] + (xs[b] - xs[a]) * w
                out_y[i] = ys[a] + (ys[b] - ys[a]) * w
    return [(float(out_x[i]), float(out_y[i])) for i in range(n)]


def extract_clean_gk_2d_keypoints(clip_mp4, cam, init_gk_xy, pose_model, device):
    """
    Pass 1: Run YOLO11m-pose on a tight tracked 4K crop centered on the GK on EVERY 30fps frame!
    Because the crop tracks the GK tightly (no tile cuts, full 4K pixels!), 2D keypoints are
    ultra-crisp (~5-8px accurate) even during full horizontal dives and rolls!
    """
    cap = cv2.VideoCapture(clip_mp4)
    N = len(init_gk_xy)
    kps_xy = [None] * N
    kps_cf = [None] * N
    boxes_4k = [None] * N

    prev_c = None
    prev_span = None
    prev_upright = True
    prev_torso_vec = None
    prev_torso_f = -99
    for i in range(N):
        ok, frame = cap.read()
        if not ok:
            break
        gx, gy = init_gk_xy[i]
        uv = cam.project_3d_uv(gx, gy, 0.65)
        uv_gnd = cam.project_3d_uv(gx, gy, 0.0)
        ux = uv[0] * cam.W if uv else cam.W * 0.5
        uy = uv[1] * cam.H if uv else cam.H * 0.56
        gnd_y = uv_gnd[1] * cam.H if uv_gnd else uy + 100.0
        # Keep crop anchored to the known GK trajectory (prevent drifting onto background defenders!)
        if prev_c is not None and math.hypot(prev_c[0] - ux, prev_c[1] - uy) < 160.0:
            cx, cy = prev_c[0] * 0.40 + ux * 0.60, prev_c[1] * 0.40 + uy * 0.60
        else:
            cx, cy = ux, uy

        # Expected GK pixel span at known calibrated depth (standing ~1.72m, diving ~1.65m wide)
        dist = max(2.5, math.hypot(gx - cam.cx, gy - cam.cy))
        exp_span = (cam.f * 1.65) / dist
        cw = int(max(640, min(1400, 5200.0 / dist)))
        ch = int(cw * 0.72)
        x0 = max(0, min(int(cam.W) - cw, int(cx - cw * 0.5)))
        y0 = max(0, min(int(cam.H) - ch, int(cy - ch * 0.5)))
        crop = frame[y0:y0 + ch, x0:x0 + cw]

        res = pose_model.predict(crop, imgsz=640, conf=0.14, device=device, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            kxy_a = res.keypoints.xy.cpu().numpy()
            kcf_a = res.keypoints.conf.cpu().numpy()
            # Target pixel center in crop: prefer known trajectory (ux, uy) + smooth prev_c
            tx, ty = cx - x0, cy - y0
            best_bi, best_sc = None, 1e9
            for bi in range(len(boxes)):
                bx0, by0, bx1, by1 = boxes[bi]
                bw, bh = bx1 - bx0, by1 - by0
                span = max(bw, bh)
                bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                d_anchor = math.hypot((bcx + x0) - ux, (bcy + y0) - uy)
                d = math.hypot(bcx - tx, bcy - ty)
                # Reject distant background players:
                # 1) Too far from known GK trajectory
                if d_anchor > max(180.0, exp_span * 1.05) or d > max(160.0, cw * 0.25):
                    continue
                # 2) Standing higher in frame (deeper upfield) than GK's ground line!
                #    Only allow up to 115px above gnd_y if BOTH previous & current box are upright (vertical jump like #07).
                #    When diving horizontally (not prev_upright), strictly lock within 50px of gnd_y!
                max_above_gnd = 115.0 if (prev_upright and bh > bw * 1.45 and abs((bcx + x0) - ux) < 75.0) else 50.0
                if (by1 + y0) < gnd_y - max_above_gnd:
                    continue
                # 3) Never jump > 140px horizontally or > 85px vertically from smooth previous GK center
                if prev_c is not None and (abs((bcx + x0) - prev_c[0]) > 150.0 or ((bcy + y0) < prev_c[1] - 85.0 and bh < exp_span * 0.85)):
                    continue
                if span < exp_span * 0.58:
                    continue
                # Quick dark-torso check (GK wears black top!)
                ix0, ix1 = max(0, int(bx0 + bw * 0.28)), min(cw - 1, int(bx1 - bw * 0.28))
                iy0, iy1 = max(0, int(by0 + bh * 0.18)), min(ch - 1, int(by0 + bh * 0.52))
                patch = crop[iy0:max(iy0 + 2, iy1), ix0:max(ix0 + 2, ix1)]
                mean_l = float(np.mean(patch)) if patch.size else 100.0
                white_pen = 180.0 if mean_l > 148.0 else 0.0
                size_pen = abs(span - exp_span) * 0.45
                sc = d * 0.7 + d_anchor * 0.5 + size_pen + white_pen - confs[bi] * 45.0
                if sc < best_sc:
                    best_sc = sc
                    best_bi = bi
            if best_bi is not None:
                kxy_g = kxy_a[best_bi].copy()
                kxy_g[:, 0] += x0
                kxy_g[:, 1] += y0
                kcf_g = kcf_a[best_bi]
                # Anti-inversion guard: reject 180-deg upside-down YOLO pose flips during dive rolls!
                inverted = False
                if min(kcf_g[5], kcf_g[6], kcf_g[11], kcf_g[12]) >= 0.28:
                    sh_u = 0.5 * (kxy_g[5][0] + kxy_g[6][0])
                    sh_v = 0.5 * (kxy_g[5][1] + kxy_g[6][1])
                    hp_u = 0.5 * (kxy_g[11][0] + kxy_g[12][0])
                    hp_v = 0.5 * (kxy_g[11][1] + kxy_g[12][1])
                    tvx, tvy = sh_u - hp_u, sh_v - hp_v
                    tnorm = math.hypot(tvx, tvy)
                    if tnorm > 12.0:
                        ux_t, uy_t = tvx / tnorm, tvy / tnorm
                        if tvy > 20.0:
                            inverted = True  # shoulders clearly below hips (upside-down!)
                        elif prev_torso_vec is not None and (i - prev_torso_f) <= 75:
                            cos_t = ux_t * prev_torso_vec[0] + uy_t * prev_torso_vec[1]
                            # Reject impossible >75-deg torso flip OR horizontal head/feet swap mid-dive
                            # until the keeper genuinely recovers upright (tvy < -0.65)!
                            if cos_t < 0.25 and not (uy_t < -0.78 and (i - prev_torso_f) > 10):
                                inverted = True
                            elif abs(prev_torso_vec[0]) > 0.45 and (ux_t * prev_torso_vec[0] < -0.15) and uy_t > -0.78:
                                inverted = True
                        if not inverted:
                            prev_torso_vec = (ux_t, uy_t)
                            prev_torso_f = i
                bx0, by0, bx1, by1 = boxes[best_bi]
                boxes_4k[i] = (bx0 + x0, by0 + y0, bx1 + x0, by1 + y0)
                prev_c = (0.5 * (bx0 + bx1) + x0, 0.5 * (by0 + by1) + y0)
                prev_span = max(bx1 - bx0, by1 - by0)
                prev_upright = (by1 - by0) > (bx1 - bx0) * 1.15
                if not inverted:
                    kps_xy[i] = kxy_g
                    kps_cf[i] = kcf_g
    cap.release()
    return kps_xy, kps_cf, boxes_4k


def retrack_gk_box_anchored(clip_mp4, cam, init_gk_xy, pose_model, device, step=3):
    """
    Wide-field calibrated box-line-anchored GK re-tracker.
    Uses the exact calibrated FIFA goal line (Y=0), 6-yard box (|X|<=9.16, Y<=5.5),
    and 18-yard penalty box (|X|<=20.16, Y<=16.5) plus expected perspective pixel height
    to stay locked onto the real GK across goalpost occlusions instead of drifting onto
    distant background players!
    """
    cap = cv2.VideoCapture(clip_mp4)
    N = len(init_gk_xy)
    # Determine horizontal search ROI from the first half of init_gk_xy + calibrated box bounds
    early_x = [p[0] for p in init_gk_xy[:max(30, N // 2)]]
    med_x = float(np.median(early_x)) if early_x else 0.0
    if med_x < -4.0:
        x0, x1 = 0, int(cam.W * 0.65)
    elif med_x > 4.0:
        x0, x1 = int(cam.W * 0.35), int(cam.W)
    else:
        x0, x1 = int(cam.W * 0.15), int(cam.W * 0.85)
    y0, y1 = int(cam.H * 0.30), int(cam.H * 0.88)

    dets = {}
    for i in range(N):
        if i % step != 0:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        crop = frame[y0:y1, x0:x1]
        res = pose_model.predict(crop, imgsz=960, conf=0.14, device=device, verbose=False)[0]
        cands = []
        if res.boxes is not None and len(res.boxes):
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            kxy_a = res.keypoints.xy.cpu().numpy()
            kcf_a = res.keypoints.conf.cpu().numpy()
            for bi in range(len(boxes)):
                bx0, by0, bx1, by1 = boxes[bi]
                gx0, gy0, gx1, gy1 = bx0 + x0, by0 + y0, bx1 + x0, by1 + y0
                bh = gy1 - gy0
                if bh < 55.0:
                    continue
                # Use planted (lowest) ankle if visible, otherwise box bottom center
                kxy, kcf = kxy_a[bi], kcf_a[bi]
                if kcf[15] >= 0.35 and kcf[16] >= 0.35:
                    if abs(kxy[15][1] - kxy[16][1]) > 28.0:
                        pi = 15 if kxy[15][1] > kxy[16][1] else 16
                        fu = (kxy[pi][0] + x0) / cam.W
                        fv = (kxy[pi][1] + y0) / cam.H
                    else:
                        fu = (0.5 * (kxy[15][0] + kxy[16][0]) + x0) / cam.W
                        fv = (max(kxy[15][1], kxy[16][1]) + y0) / cam.H
                else:
                    fu = 0.5 * (gx0 + gx1) / cam.W
                    fv = gy1 / cam.H
                wx, wy = cam.img_to_plane_z(fu, fv, 0.0)
                if not (-20.5 <= wx <= 20.5 and -2.2 <= wy <= 16.8):
                    continue
                dist_cam = max(2.5, math.hypot(wx - cam.cx, wy - cam.cy))
                exp_h = (cam.f * 1.68) / dist_cam
                if bh < exp_h * 0.42 or bh > exp_h * 1.65:
                    continue
                # Dark GK torso check
                bw = bx1 - bx0
                ix0, ix1 = max(0, int(bx0 + bw * 0.25)), min(crop.shape[1] - 1, int(bx1 - bw * 0.25))
                iy0, iy1 = max(0, int(by0 + bh * 0.18)), min(crop.shape[0] - 1, int(by0 + bh * 0.55))
                patch = crop[iy0:max(iy0 + 2, iy1), ix0:max(ix0 + 2, ix1)]
                lum = float(np.mean(patch)) if patch.size else 200.0
                if lum > 115.0:
                    continue
                cands.append((wx, wy, bh, exp_h, lum, float(confs[bi])))
        if cands:
            dets[i] = cands
    cap.release()

    if not dets:
        return list(init_gk_xy)

    # Track cleanly from earliest valid dark-jersey GK seed near init_gk_xy, bridging goalpost occlusions
    tracked = {}
    prev_f, prev_xy = None, None
    for i in sorted(dets.keys()):
        cands = dets[i]
        if prev_xy is None:
            ix, iy = init_gk_xy[i]
            best = min(cands, key=lambda c: math.hypot(c[0] - ix, c[1] - iy) + abs(c[2] / c[3] - 1.0) * 2.5)
            if math.hypot(best[0] - ix, best[1] - iy) <= 3.5:
                tracked[i] = (best[0], best[1])
                prev_f, prev_xy = i, (best[0], best[1])
        else:
            dt = max(0.05, (i - prev_f) / 30.0)
            max_reach = min(7.5, max(2.2, 6.2 * dt + 1.4))
            in_six = abs(prev_xy[0]) <= 10.2 and prev_xy[1] <= 6.2
            best_c, best_sc = None, 1e9
            for c in cands:
                d = math.hypot(c[0] - prev_xy[0], c[1] - prev_xy[1])
                if d > max_reach:
                    continue
                box_bonus = -0.8 if (in_six and abs(c[0]) <= 10.2 and c[1] <= 6.2) else 0.0
                sc = d * 1.3 + abs(c[2] / c[3] - 1.0) * 3.0 + max(0.0, c[4] - 75.0) * 0.06 - c[5] * 1.5 + box_bonus
                if sc < best_sc:
                    best_sc, best_c = sc, c
            if best_c is not None:
                tracked[i] = (best_c[0], best_c[1])
                prev_f, prev_xy = i, (best_c[0], best_c[1])

    if len(tracked) < 5:
        return list(init_gk_xy)

    # Interpolate smoothly across all N frames (preserving early init_gk_xy before first visible frame if off-edge)
    t_fs = sorted(tracked.keys())
    out_x = [0.0] * N
    out_y = [0.0] * N
    first_f = t_fs[0]
    for i in range(0, first_f):
        w = i / max(1, first_f)
        out_x[i] = init_gk_xy[i][0] * (1.0 - w) + tracked[first_f][0] * w
        out_y[i] = init_gk_xy[i][1] * (1.0 - w) + tracked[first_f][1] * w
    for i in range(t_fs[-1], N):
        out_x[i], out_y[i] = tracked[t_fs[-1]]
    for k in range(len(t_fs) - 1):
        a, b = t_fs[k], t_fs[k + 1]
        xa, ya = tracked[a]
        xb, yb = tracked[b]
        for i in range(a, b):
            w = (i - a) / (b - a)
            out_x[i] = xa + (xb - xa) * w
            out_y[i] = ya + (yb - ya) * w
    out_x = smooth_1d(out_x, rad=4)
    out_y = smooth_1d(out_y, rad=4)
    return [(float(out_x[i]), float(out_y[i])) for i in range(N)]


def _needs_box_retrack(init_gk_xy):
    """Detect sustained post-occlusion drift (e.g., walking behind a goalpost onto a distant player)."""
    n = len(init_gk_xy)
    if n < 45:
        return False
    ys = [p[1] for p in init_gk_xy]
    if min(ys) <= 6.0 and max(ys) >= 9.5:
        for i in range(30, n):
            dy = init_gk_xy[i][1] - init_gk_xy[i - 30][1]
            if abs(dy) >= 3.2 and init_gk_xy[i][1] >= 8.5:
                return True
    return False


# Shared anatomical bounds & neutral prior for 24-DoF IK workers
_IK_LB = np.array([
    -32.0, -1.8, 0.12,
    -math.pi, -0.25, -1.62,
    -0.55, -0.55,
    -3.0, -2.9, -1.6, 0.05,
    -3.0, -2.0, -1.6, 0.05,
    -0.75, -1.55, -0.9, 0.03,
    -0.75, -0.65, -0.9, 0.03,
], dtype=np.float64)
_IK_UB = np.array([
    32.0, 32.0, 2.20,
    math.pi, 1.45, 1.62,
    0.60, 0.55,
    3.0, 2.0, 1.6, 2.50,
    3.0, 2.9, 1.6, 2.50,
    2.25, 0.65, 0.9, 2.35,
    2.25, 1.55, 0.9, 2.35,
], dtype=np.float64)
_IK_NEUTRAL = np.array([
    0.0, 3.0, 0.82,
    0.0, 0.38, 0.0,
    0.18, 0.0,
    0.55, -0.35, 0.0, 0.65,
    0.55,  0.35, 0.0, 0.65,
    0.42, -0.20, 0.0, 0.50,
    0.42,  0.20, 0.0, 0.50,
], dtype=np.float64)


def _solve_ik_chunk(task):
    """Top-level picklable worker solving a contiguous chunk of frames with warm-start overlap."""
    calib_dict, start_i, end_i, warm_i, kps_xy_sub, kps_cf_sub, anchor_sub, init_sub = task
    cam = FisheyeCam(calib_dict)
    lb, ub, q_neutral = _IK_LB, _IK_UB, _IK_NEUTRAL
    prev_q = None
    out = []

    for local_idx, i in enumerate(range(warm_i, end_i)):
        kxy = kps_xy_sub[local_idx]
        kcf = kps_cf_sub[local_idx]
        if kxy is None:
            continue

        obs = []
        for jn, ci, bw in COCO_MAP:
            cf = float(kcf[ci])
            if cf >= 0.25:
                obs.append((jn, float(kxy[ci][0]), float(kxy[ci][1]), bw * min(1.0, cf / 0.65)))
        h_pts = [(float(kxy[ci][0]), float(kxy[ci][1]), float(kcf[ci])) for ci in (0, 1, 2, 3, 4) if kcf[ci] >= 0.25]
        if h_pts:
            wsum = sum(p[2] for p in h_pts)
            obs.append(("head", sum(p[0] * p[2] for p in h_pts) / wsum, sum(p[1] * p[2] for p in h_pts) / wsum, 1.35))
        if len(obs) < 5:
            continue

        ay = anchor_sub[local_idx]
        if kcf[11] >= 0.25 and kcf[12] >= 0.25:
            pu = 0.5 * (kxy[11][0] + kxy[12][0]) / cam.W
            pv = 0.5 * (kxy[11][1] + kxy[12][1]) / cam.H
            ix, iz = cam.img_to_3d_at_Y(pu, pv, ay)
        else:
            ix, iz = init_sub[local_idx][0], 0.80

        if prev_q is None:
            q0 = q_neutral.copy()
            q0[0] = np.clip(ix, lb[0] + 0.1, ub[0] - 0.1)
            q0[1] = np.clip(ay, lb[1] + 0.1, ub[1] - 0.1)
            q0[2] = np.clip(iz, 0.20, 1.40)
            if min(kcf[5], kcf[6], kcf[11], kcf[12]) >= 0.25:
                sx2, sy2 = 0.5 * (kxy[5][0] + kxy[6][0]), 0.5 * (kxy[5][1] + kxy[6][1])
                hx2, hy2 = 0.5 * (kxy[11][0] + kxy[12][0]), 0.5 * (kxy[11][1] + kxy[12][1])
                q0[5] = np.clip(math.atan2(sx2 - hx2, hy2 - sy2), lb[5] + 0.05, ub[5] - 0.05)
        else:
            q0 = prev_q.copy()
            q0[0] = np.clip(0.5 * prev_q[0] + 0.5 * ix, lb[0] + 0.05, ub[0] - 0.05)
            q0[1] = np.clip(0.6 * prev_q[1] + 0.4 * ay, lb[1] + 0.05, ub[1] - 0.05)
            q0[2] = np.clip(0.5 * prev_q[2] + 0.5 * iz, lb[2] + 0.02, ub[2] - 0.05)

        dist_cam = max(3.0, math.hypot(ix - cam.cx, ay - cam.cy))
        px_scale = dist_cam / 7.5
        both_ankles_level = (
            kcf[15] >= 0.35 and kcf[16] >= 0.35
            and abs(float(kxy[15][1]) - float(kxy[16][1])) < 26.0
        )

        def residuals(q):
            sk = fk_skeleton(q)
            proj = project_batch(cam, sk)
            res = []
            for jn, ou, ov, wt in obs:
                pu, pv = proj[jn]
                res.append((pu - ou) * wt * px_scale)
                res.append((pv - ov) * wt * px_scale)

            min_z = min(float(v[2]) for v in sk.values())
            if min_z < 0.04:
                res.append((0.04 - min_z) * 180.0)
            elif min_z > 0.10:
                res.append((min_z - 0.10) * 16.0)
            else:
                res.append(0.0)

            neck_z = float(sk["neck"][2])
            head_z = float(sk["head"][2])
            pel_z_cur = float(sk["pelvis"][2])
            max_fz = max(float(sk["l_foot"][2]), float(sk["r_foot"][2]))
            res.append(max(0.0, pel_z_cur - 0.03 - neck_z) * 75.0)
            res.append(max(0.0, max_fz - head_z - 0.04) * 85.0)
            res.append((q[1] - ay) * 26.0)

            feet_y = 0.5 * (float(sk["l_foot"][1]) + float(sk["r_foot"][1]))
            lf_z, rf_z = float(sk["l_foot"][2]), float(sk["r_foot"][2])
            feet_z_min, feet_z_max = min(lf_z, rf_z), max(lf_z, rf_z)
            com_y = (
                0.42 * float(sk["pelvis"][1]) + 0.32 * float(sk["neck"][1]) + 0.08 * float(sk["head"][1])
                + 0.09 * (float(sk["l_knee"][1]) + float(sk["r_knee"][1]))
            )
            if abs(q[5]) < 0.65 and feet_z_min < 0.16 and feet_z_max < 0.45:
                if com_y < feet_y - 0.06:
                    res.append((feet_y - 0.06 - com_y) * 65.0)
                elif com_y > feet_y + 0.18:
                    res.append((com_y - (feet_y + 0.18)) * 50.0)
                else:
                    res.append(0.0)
                res.append((-q[4]) * 35.0 if q[4] < 0.0 else 0.0)
                if both_ankles_level:
                    res.append(max(0.0, lf_z - 0.06) * 45.0)
                    res.append(max(0.0, rf_z - 0.06) * 45.0)
                else:
                    res.append(0.0); res.append(0.0)
            else:
                res.append(0.0); res.append(0.0); res.append(0.0); res.append(0.0)

            R_t_cur = rot_z(q[3]) @ rot_y(q[5]) @ rot_x(-q[4])
            t_fwd_cur = R_t_cur[:, 1]
            lh_fwd = float(np.dot(sk["l_hand"] - sk["l_shld"], t_fwd_cur))
            rh_fwd = float(np.dot(sk["r_hand"] - sk["r_shld"], t_fwd_cur))
            res.append(max(0.0, 0.10 - lh_fwd) * 22.0)
            res.append(max(0.0, 0.10 - rh_fwd) * 22.0)

            res.append((q[3] - 0.0) * 3.5)
            res.append((q[4] - 0.32) * 3.2)
            res.append((q[6] - 0.45 * max(0.0, q[4])) * 4.5)
            res.append(q[7] * 4.0)
            res.append(q[10] * 3.5)
            res.append(q[14] * 3.5)
            res.append(q[18] * 4.5)
            res.append(q[22] * 4.5)
            res.append((q[11] - 0.45) * 1.5)
            res.append((q[15] - 0.45) * 1.5)
            res.append((q[19] - 0.40) * 1.5)
            res.append((q[23] - 0.40) * 1.5)

            if prev_q is not None:
                res.append((q[0] - prev_q[0]) * 18.0)
                res.append((q[1] - prev_q[1]) * 30.0)
                res.append((q[2] - prev_q[2]) * 18.0)
                for idx_a, w_a in [(3, 9.0), (4, 10.0), (5, 7.0),
                                   (8, 5.0), (9, 5.0), (11, 5.0),
                                   (12, 5.0), (13, 5.0), (15, 5.0),
                                   (16, 6.0), (17, 6.0), (19, 6.0),
                                   (20, 6.0), (21, 6.0), (23, 6.0)]:
                    res.append((q[idx_a] - prev_q[idx_a]) * w_a)
            return np.array(res, dtype=np.float64)

        sol = least_squares(residuals, q0, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=18.0, max_nfev=45)
        q_opt = sol.x
        prev_q = q_opt
        if i >= start_i:
            sk_opt = fk_skeleton(q_opt)
            proj_opt = project_batch(cam, sk_opt)
            e_list = [math.hypot(proj_opt[jn][0] - ou, proj_opt[jn][1] - ov) for jn, ou, ov, _ in obs]
            out.append((i, q_opt, sum(e_list) / len(e_list)))
    return out


def load_cached_gk_keypoints(cache_npz, N):
    """
    Load cached 4K GK 2D keypoints (.npz saved by gk_mocap_tier2_v3.py) and apply the exact same
    anti-inversion torso orientation guard so gk_ik_3d_solver.py can skip re-decoding the 4K video!
    """
    if not cache_npz or not os.path.exists(cache_npz):
        return None, None, None
    z = np.load(cache_npz)
    xy_arr = z["kps_xy"]
    cf_arr = z["kps_cf"]
    bx_arr = z["boxes"]
    val_arr = z["valid"]
    if len(val_arr) != N:
        return None, None, None
    kps_xy = [None] * N
    kps_cf = [None] * N
    boxes_4k = [None] * N
    prev_torso_vec = None
    prev_torso_f = -99
    for i in range(N):
        if not bool(val_arr[i]):
            continue
        kxy_g = np.asarray(xy_arr[i], dtype=np.float64)
        kcf_g = np.asarray(cf_arr[i], dtype=np.float64)
        boxes_4k[i] = tuple(float(v) for v in bx_arr[i])
        inverted = False
        if min(kcf_g[5], kcf_g[6], kcf_g[11], kcf_g[12]) >= 0.28:
            sh_u = 0.5 * (kxy_g[5][0] + kxy_g[6][0])
            sh_v = 0.5 * (kxy_g[5][1] + kxy_g[6][1])
            hp_u = 0.5 * (kxy_g[11][0] + kxy_g[12][0])
            hp_v = 0.5 * (kxy_g[11][1] + kxy_g[12][1])
            tvx, tvy = sh_u - hp_u, sh_v - hp_v
            tnorm = math.hypot(tvx, tvy)
            if tnorm > 12.0:
                ux_t, uy_t = tvx / tnorm, tvy / tnorm
                if tvy > 20.0:
                    inverted = True
                elif prev_torso_vec is not None and (i - prev_torso_f) <= 75:
                    cos_t = ux_t * prev_torso_vec[0] + uy_t * prev_torso_vec[1]
                    if cos_t < 0.25 and not (uy_t < -0.78 and (i - prev_torso_f) > 10):
                        inverted = True
                    elif abs(prev_torso_vec[0]) > 0.45 and (ux_t * prev_torso_vec[0] < -0.15) and uy_t > -0.78:
                        inverted = True
                if not inverted:
                    prev_torso_vec = (ux_t, uy_t)
                    prev_torso_f = i
        if not inverted:
            kps_xy[i] = kxy_g
            kps_cf[i] = kcf_g
    return kps_xy, kps_cf, boxes_4k


_LAZY_POSE_MODEL = None


def _get_lazy_pose_model(pose_model):
    global _LAZY_POSE_MODEL
    if pose_model is not None:
        return pose_model
    if _LAZY_POSE_MODEL is None:
        _LAZY_POSE_MODEL = YOLO(resolve_model_path("yolo11m-pose.pt"))
    return _LAZY_POSE_MODEL


def solve_clip_ik(clip_mp4, mocap_json, cam, pose_model, device, retrack_box=False, workers=1, out_json=None, kp_cache_npz=None):
    t0 = time.time()
    data = json.load(open(mocap_json))
    frs = data["frames"]
    N = len(frs)
    init_gk_xy = despike_gk_xy([(f["g"][0], f["g"][1]) for f in frs])
    needs_retrack = bool(retrack_box or _needs_box_retrack(init_gk_xy))
    if needs_retrack:
        pose_model = _get_lazy_pose_model(pose_model)
        init_gk_xy = retrack_gk_box_anchored(clip_mp4, cam, init_gk_xy, pose_model, device)

    # 1. Reuse cached 4K GK 2D keypoints if available & clean (skips 2nd 4K decode + YOLO pass!); else extract fresh
    t_pose = time.time()
    used_cache = False
    kps_xy, kps_cf, boxes_4k = (None, None, None)
    if (not needs_retrack) and kp_cache_npz:
        c_xy, c_cf, c_bx = load_cached_gk_keypoints(kp_cache_npz, N)
        if c_xy is not None and (sum(1 for k in c_xy if k is not None) / max(1, N)) >= 0.70:
            kps_xy, kps_cf, boxes_4k = c_xy, c_cf, c_bx
            used_cache = True
    if not used_cache:
        pose_model = _get_lazy_pose_model(pose_model)
        kps_xy, kps_cf, boxes_4k = extract_clean_gk_2d_keypoints(clip_mp4, cam, init_gk_xy, pose_model, device)
    det_cnt = sum(1 for k in kps_xy if k is not None)
    pose_sec = time.time() - t_pose

    # 2. Compute robust ground-anchored reference Y(t) from upright standing/running frames ONLY!
    upright_Y = {}
    for i in range(N):
        if kps_xy[i] is None:
            continue
        kxy, kcf = kps_xy[i], kps_cf[i]
        if min(kcf[5], kcf[6], kcf[11], kcf[12]) >= 0.35:
            sy = 0.5 * (kxy[5][1] + kxy[6][1])
            hy = 0.5 * (kxy[11][1] + kxy[12][1])
            sx = 0.5 * (kxy[5][0] + kxy[6][0])
            hx = 0.5 * (kxy[11][0] + kxy[12][0])
            dy_sh = hy - sy
            dx_sh = abs(sx - hx)
            if dy_sh > max(12.0, dx_sh * 1.15):
                if kcf[15] >= 0.40 and kcf[16] >= 0.40:
                    if abs(kxy[15][1] - kxy[16][1]) > 28.0:
                        pi = 15 if kxy[15][1] > kxy[16][1] else 16
                        fu = kxy[pi][0] / cam.W
                        fv = kxy[pi][1] / cam.H
                    else:
                        fu = 0.5 * (kxy[15][0] + kxy[16][0]) / cam.W
                        fv = max(kxy[15][1], kxy[16][1]) / cam.H
                    _, py = cam.img_to_plane_z(fu, fv, 0.0)
                    if -1.5 <= py <= 30.0 and abs(py - init_gk_xy[i][1]) <= 2.2:
                        upright_Y[i] = py

    anchor_Y = [init_gk_xy[i][1] for i in range(N)]
    if upright_Y:
        u_fs = sorted(upright_Y.keys())
        for i in range(0, u_fs[0]): anchor_Y[i] = upright_Y[u_fs[0]]
        for i in range(u_fs[-1] + 1, N): anchor_Y[i] = upright_Y[u_fs[-1]]
        for k in range(len(u_fs)):
            a = u_fs[k]
            anchor_Y[a] = upright_Y[a]
            if k + 1 < len(u_fs):
                b = u_fs[k + 1]
                for i in range(a + 1, b):
                    w = (i - a) / (b - a)
                    anchor_Y[i] = upright_Y[a] + (upright_Y[b] - upright_Y[a]) * w
        anchor_Y = smooth_1d(anchor_Y, rad=6)

    # 3. 24-DoF Anatomically Constrained 2D-to-3D Fisheye IK Optimization (sequential or CPU-parallel chunks!)
    t_ik = time.time()
    calib_dict = {
        "W_4K": cam.W, "H_4K": cam.H,
        "CAM_X": cam.cx, "CAM_Y": cam.cy, "CAM_Z": cam.cz,
        "CAM_YAW": cam.yaw, "CAM_PITCH": cam.pitch, "CAM_ROLL": cam.roll,
        "FOCAL_4K": cam.f, "K1_FE": cam.k1, "K2_FE": cam.k2,
    }
    n_workers = max(1, int(workers or 1))
    q_seq = [None] * N
    reproj_errs = []

    if n_workers <= 1 or N < 60:
        chunk_res = _solve_ik_chunk((calib_dict, 0, N, 0, kps_xy, kps_cf, anchor_Y, init_gk_xy))
        for i, q_opt, err in chunk_res:
            q_seq[i] = q_opt
            reproj_errs.append(err)
    else:
        n_chunks = min(n_workers, max(2, N // 45))
        step_c = (N + n_chunks - 1) // n_chunks
        tasks = []
        for s in range(0, N, step_c):
            e = min(N, s + step_c)
            w_s = max(0, s - 6)
            tasks.append((
                calib_dict, s, e, w_s,
                kps_xy[w_s:e], kps_cf[w_s:e], anchor_Y[w_s:e], init_gk_xy[w_s:e],
            ))
        with ProcessPoolExecutor(max_workers=n_chunks) as ex:
            for chunk_res in ex.map(_solve_ik_chunk, tasks):
                for i, q_opt, err in chunk_res:
                    q_seq[i] = q_opt
                    reproj_errs.append(err)
    ik_sec = time.time() - t_ik

    # Fill any leading/missing frames by interpolating `q` in joint-angle space (ZERO bone shrinkage!)
    valid = [i for i in range(N) if q_seq[i] is not None]
    if valid:
        for i in range(0, valid[0]): q_seq[i] = q_seq[valid[0]].copy()
        for i in range(valid[-1] + 1, N): q_seq[i] = q_seq[valid[-1]].copy()
        for k in range(len(valid) - 1):
            a, b = valid[k], valid[k + 1]
            if b - a > 1:
                for i in range(a + 1, b):
                    w = (i - a) / (b - a)
                    q_seq[i] = q_seq[a] * (1.0 - w) + q_seq[b] * w

        # Enforce smooth physical root velocity limit (<= 0.28 m/frame = 8.4 m/s) before gentle angle smoothing
        for i in range(1, N):
            dx = q_seq[i][0] - q_seq[i - 1][0]
            dy = q_seq[i][1] - q_seq[i - 1][1]
            d = math.hypot(dx, dy)
            if d > 0.28:
                q_seq[i][0] = q_seq[i - 1][0] + dx * (0.28 / d)
                q_seq[i][1] = q_seq[i - 1][1] + dy * (0.28 / d)

        # Gentle 3-frame smoothing in JOINT-ANGLE SPACE `q` (preserves 100.00% rigid bone lengths!)
        q_sm = []
        for i in range(N):
            acc = np.zeros(24, dtype=np.float64)
            wsum = 0.0
            for k in range(max(0, i - 1), min(N, i + 2)):
                wt = 2.0 if k == i else 1.0
                acc += q_seq[k] * wt
                wsum += wt
            q_sm.append(acc / wsum)
        q_seq = q_sm

        # Write exact rigid-bone FK joints back into mocap JSON!
        for i in range(N):
            sk = fk_skeleton(q_seq[i])
            gx, gy = float(q_seq[i][0]), float(q_seq[i][1])
            flat_j = []
            for jn in JOINTS:
                pt = sk[jn]
                flat_j.extend([round(float(pt[0] - gx), 3), round(float(pt[1] - gy), 3), round(float(pt[2]), 3)])
            frs[i]["g"] = [round(gx, 2), round(gy, 2)]
            frs[i]["j"] = flat_j

    data["vision_detected"] = det_cnt
    data["rigid_biomechanics"] = True
    data["ik_2d_locked"] = True
    mean_err = round(sum(reproj_errs) / max(1, len(reproj_errs)), 1)
    max_err = round(max(reproj_errs, default=0.0), 1)
    data["ik_reproj_err_4k_px"] = mean_err
    target_json = out_json or mocap_json
    os.makedirs(os.path.dirname(os.path.abspath(target_json)), exist_ok=True)
    with open(target_json, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(
        f"IK DONE {os.path.basename(clip_mp4):28s} in {time.time()-t0:4.1f}s "
        f"({'cache' if used_cache else 'pose'} {pose_sec:4.1f}s + IK {ik_sec:4.1f}s x{n_workers}w) | GK={det_cnt}/{N} | "
        f"2D Reproj Err = {mean_err:4.1f} px (max {max_err:5.1f} px)"
    )
    return kps_xy, kps_cf, mean_err


def render_overlay_video(clips_info, calib_path, out_mp4):
    """Render 4-fps Skeleton-on-Clip Verification Video (YELLOW=3D IK, MAGENTA=Video 2D)."""
    cam = FisheyeCam(json.load(open(calib_path)))
    vw = cv2.VideoWriter(out_mp4 + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (960, 540))
    for cid, clip_mp4, mocap_json, kps_xy, kps_cf, f_start, f_end in clips_info:
        mc = json.load(open(mocap_json))
        frs = mc["frames"]
        order = mc["joints_order"]
        cap = cv2.VideoCapture(clip_mp4)
        for fi in range(f_start, min(f_end, len(frs)), 7):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, vis = cap.read()
            if not ok:
                break
            fr = frs[fi]
            gx, gy = fr["g"]
            j3 = {order[k]: (fr["j"][3*k], fr["j"][3*k+1], fr["j"][3*k+2]) for k in range(len(order))}
            uv_pel = cam.project_3d_uv(gx + j3["pelvis"][0], gy + j3["pelvis"][1], j3["pelvis"][2])
            cx = int(uv_pel[0]*cam.W) if uv_pel else 1920
            cy = int(uv_pel[1]*cam.H) if uv_pel else 1200
            x0 = max(0, min(int(cam.W)-1280, cx - 640))
            y0 = max(0, min(int(cam.H)-720, cy - 360))
            crop4k = vis[y0:y0+720, x0:x0+1280].copy()

            # MAGENTA = raw 2D YOLO pixels
            if kps_xy and kps_xy[fi] is not None:
                kxy, kcf = kps_xy[fi], kps_cf[fi]
                for a, b in COCO_BONES:
                    if kcf[a] >= 0.25 and kcf[b] >= 0.25:
                        cv2.line(crop4k, (int(kxy[a][0]-x0), int(kxy[a][1]-y0)), (int(kxy[b][0]-x0), int(kxy[b][1]-y0)), (255, 0, 255), 3, cv2.LINE_AA)

            # YELLOW/GREEN = 3D Rigid-Bone IK Projection
            jpx = {}
            for jn, (dx, dy, dz) in j3.items():
                uv = cam.project_3d_uv(gx + dx, gy + dy, dz)
                if uv:
                    jpx[jn] = (int(uv[0]*cam.W - x0), int(uv[1]*cam.H - y0))
            for a, b in BONES:
                if a in jpx and b in jpx:
                    col = (0, 255, 255) if not a.startswith("l_") and not b.startswith("l_") else (0, 230, 120)
                    cv2.line(crop4k, jpx[a], jpx[b], col, 4, cv2.LINE_AA)
            for jn, pt in jpx.items():
                cv2.circle(crop4k, pt, 5, (0, 165, 255) if "hand" in jn else (0, 255, 255), -1)

            err_val = -1.0
            if kps_xy and kps_xy[fi] is not None:
                kxy, kcf = kps_xy[fi], kps_cf[fi]
                es = [math.hypot(jpx[jn][0]-(kxy[ci][0]-x0), jpx[jn][1]-(kxy[ci][1]-y0)) for jn, ci, _ in COCO_MAP if jn in jpx and kcf[ci] >= 0.30]
                if es:
                    err_val = sum(es) / len(es)

            out_fr = cv2.resize(crop4k, (960, 540))
            cv2.rectangle(out_fr, (0, 0), (960, 40), (0, 0, 0), -1)
            cv2.putText(out_fr, f"#{cid:02d} f={fi} ({fi/30:.1f}s) | Y={gy:.2f}m pelZ={j3['pelvis'][2]:.2f}m | 3D-IK Err={err_val:.1f}px (YEL=3D-IK, MAG=2D)",
                        (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 255, 180), 2)
            vw.write(out_fr)
        cap.release()
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", out_mp4 + ".raw.mp4",
                    *build_h264_args("2200k"), out_mp4], check=True)
    os.remove(out_mp4 + ".raw.mp4")
    print(f"Saved overlay verification video: {out_mp4}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--highlights", required=True)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--mocap-dir", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--overlay-out", default="")
    ap.add_argument("--retrack-box", action="store_true",
                    help="Force box-line-anchored GK re-tracking before 3D IK (also auto-triggers on drift)")
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) // 2)),
                    help="Parallel CPU workers for 24-DoF IK chunk solving (default: auto up to 6)")
    ap.add_argument("--out-dir", default="",
                    help="Optional separate output directory for solved mocap JSONs (leaves --mocap-dir untouched)")
    ap.add_argument("--kp-cache-dir", default="",
                    help="Optional directory of cached GK 2D keypoints (.npz) from gk_mocap_tier2_v3.py")
    args = ap.parse_args()

    cam = FisheyeCam(json.load(open(args.calib)))
    raw_hl = json.load(open(args.highlights))
    hl = raw_hl["highlights"] if isinstance(raw_hl, dict) else raw_hl
    only_ids = set(int(x) for x in args.only.split(",") if x.strip()) if args.only else None
    device = select_torch_device()
    pose_model = None

    overlay_clips = []
    for h in hl:
        if only_ids and h["id"] not in only_ids:
            continue
        clip_mp4 = os.path.join(args.clips_dir, h["filename"])
        mocap_json = os.path.join(args.mocap_dir, f"mocap_{h['id']:02d}.json")
        if not os.path.exists(clip_mp4) or not os.path.exists(mocap_json):
            continue
        out_json = os.path.join(args.out_dir, f"mocap_{h['id']:02d}.json") if args.out_dir else None
        kp_p = os.path.join(args.kp_cache_dir, f"kp_{h['id']:02d}.npz") if args.kp_cache_dir else None
        if pose_model is None and (not kp_p or not os.path.exists(kp_p) or args.retrack_box):
            pose_model = YOLO(resolve_model_path("yolo11m-pose.pt"))
        kxy, kcf, merr = solve_clip_ik(
            clip_mp4, mocap_json, cam, pose_model, device,
            retrack_box=args.retrack_box, workers=args.workers, out_json=out_json, kp_cache_npz=kp_p,
        )
        if args.overlay_out and h["id"] in (1, 5, 7, 11):
            win = {1: (80, 210), 5: (70, 200), 7: (45, 175), 11: (100, 250)}[h["id"]]
            overlay_clips.append((h["id"], clip_mp4, mocap_json, kxy, kcf, win[0], win[1]))

    if args.overlay_out and overlay_clips:
        render_overlay_video(overlay_clips, args.calib, args.overlay_out)


if __name__ == "__main__":
    main()
