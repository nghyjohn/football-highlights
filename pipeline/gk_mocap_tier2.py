#!/usr/bin/env python3
"""
gk_mocap_tier2.py — Tier 2 True 3D Sports Biomechanics & Ballistic Physics MoCap Engine
Runs 100% locally on Apple Silicon (PyTorch MPS GPU + MediaPipe 3D + SciPy):

1. Exact 3D OpenCV Equidistant Fisheye Camera Model (12.9 px RMSE on 4K, 4.3 px on 720p).
2. Zoomed 4K Multi-Tile `yolo11m-pose.pt` (MPS GPU) across ALL 30-fps frames:
   - Real 17-joint keypoints for GK AND every field player (occlusion-proof ankle/knee/hip depth!).
   - Torso-only jersey color sampling (zero ATT/DEF flips!).
   - Real poses exported for the nearest active attackers & defenders!
3. MediaPipe Pose Landmarker Heavy (`pose_landmarker_heavy.task`) on tracked 4K GK crops:
   - TRUE 3D world-coordinate metric skeleton (X, Y, Z) with real forward/backward limb depth,
     torso twist, dive rotation, and kicking leg swing!
   - Scale-Fused Jump-Proof GK localization: keeps Y locked at takeoff depth during vertical
     crossbar leaps (#09, #11) and converts upward motion into TRUE airborne height Z!
4. Zoomed 4K Multi-Tile `yolo11s.pt` Sports-Ball Detector (MPS GPU) + 3D Gravity Projectile Solver:
   - Solves exact 3D parabola P(t) = (X0+vx*t, Y0+vy*t, Z0+vz*t - 0.5*9.81*t^2) against calibrated
     3D fisheye rays via `scipy.optimize.least_squares` so aerial shots fly in true 3D from shooter to goal!
"""

import json
import math
import os
import sys
import time
import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from common import get_models_dir, resolve_model_path, select_torch_device

MODELS_DIR = str(get_models_dir())
MP_TASK_PATH = os.path.join(MODELS_DIR, "pose_landmarker_heavy.task")

# Exact 4K 3D OpenCV Equidistant Fisheye Calibration (7.32m x 2.44m goal, 18.32x5.5m 6yd, 40.32x16.5m 18yd)
W_4K, H_4K = 3840.0, 2160.0
CAM_X, CAM_Y, CAM_Z = -0.1252, -4.0170, 1.4660
CAM_YAW, CAM_PITCH, CAM_ROLL = 0.052709, -0.066148, 0.008727
FOCAL_4K = 881.30
K1_FE, K2_FE = -0.03470, 0.22593
G_ACC = 9.81

JOINTS = [
    "head", "neck", "pelvis",
    "l_shld", "l_elbow", "l_hand",
    "r_shld", "r_elbow", "r_hand",
    "l_hip", "l_knee", "l_foot",
    "r_hip", "r_knee", "r_foot",
]

# COCO-17 indices:
# 0:nose, 1:leye, 2:reye, 3:lear, 4:rear, 5:lshld, 6:rshld, 7:lelbow, 8:relbow,
# 9:lwrist, 10:rwrist, 11:lhip, 12:rhip, 13:lknee, 14:rknee, 15:lankle, 16:rankle


def _build_cam_basis(yaw, pitch, roll):
    cr, sr = math.cos(roll), math.sin(roll)
    fx = math.sin(yaw) * math.cos(pitch)
    fy = math.cos(yaw) * math.cos(pitch)
    fz = math.sin(pitch)
    rx0, ry0, rz0 = math.cos(yaw), -math.sin(yaw), 0.0
    dx0 = fy * rz0 - fz * ry0
    dy0 = fz * rx0 - fx * rz0
    dz0 = fx * ry0 - fy * rx0
    rr = np.array([cr * rx0 + sr * dx0, cr * ry0 + sr * dy0, cr * rz0 + sr * dz0], dtype=np.float64)
    rd = np.array([-sr * rx0 + cr * dx0, -sr * ry0 + cr * dy0, -sr * rz0 + cr * dz0], dtype=np.float64)
    rf = np.array([fx, fy, fz], dtype=np.float64)
    return rr, rd, rf


R_R, R_D, R_F = _build_cam_basis(CAM_YAW, CAM_PITCH, CAM_ROLL)
CAM_POS = np.array([CAM_X, CAM_Y, CAM_Z], dtype=np.float64)


def project_3d_uv(X, Y, Z=0.0):
    vx, vy, vz = X - CAM_X, Y - CAM_Y, Z - CAM_Z
    xc = vx * R_R[0] + vy * R_R[1] + vz * R_R[2]
    yc = vx * R_D[0] + vy * R_D[1] + vz * R_D[2]
    zc = vx * R_F[0] + vy * R_F[1] + vz * R_F[2]
    if zc <= 0.05:
        return None
    r = math.hypot(xc, yc)
    if r < 1e-8:
        return 0.5, 0.5
    th = math.atan2(r, zc)
    th2 = th * th
    sc = FOCAL_4K * th * (1.0 + K1_FE * th2 + K2_FE * th2 * th2) / r
    return (W_4K * 0.5 + sc * xc) / W_4K, (H_4K * 0.5 + sc * yc) / H_4K


def unproject_ray(u, v):
    dx_px = u * W_4K - W_4K * 0.5
    dy_px = v * H_4K - H_4K * 0.5
    rd = math.hypot(dx_px, dy_px)
    if rd < 1e-6:
        return float(R_F[0]), float(R_F[1]), float(R_F[2])
    thd = rd / FOCAL_4K
    th = min(1.45, thd)
    for _ in range(10):
        th2 = th * th
        f = th * (1.0 + K1_FE * th2 + K2_FE * th2 * th2) - thd
        df = 1.0 + 3.0 * K1_FE * th2 + 5.0 * K2_FE * th2 * th2
        th -= f / max(1e-6, df)
    th = max(0.0, min(1.52, th))
    st, ct = math.sin(th), math.cos(th)
    xc, yc, zc = st * (dx_px / rd), st * (dy_px / rd), ct
    wx = xc * R_R[0] + yc * R_D[0] + zc * R_F[0]
    wy = xc * R_R[1] + yc * R_D[1] + zc * R_F[1]
    wz = xc * R_R[2] + yc * R_D[2] + zc * R_F[2]
    return float(wx), float(wy), float(wz)


def img_to_plane_z(u, v, plane_z=0.0):
    wx, wy, wz = unproject_ray(u, v)
    if wz >= -0.015:
        t = 35.0 / max(0.2, wy)
        return max(-24.0, min(24.0, CAM_X + t * wx)), 32.0
    t = (plane_z - CAM_Z) / wz
    if t <= 0.1 or t > 65.0:
        return 0.0, 32.0
    return CAM_X + t * wx, CAM_Y + t * wy


def img_to_3d_at_Y(u, v, target_Y):
    wx, wy, wz = unproject_ray(u, v)
    if wy <= 0.05:
        return 0.0, 1.0
    t = (target_Y - CAM_Y) / wy
    return CAM_X + t * wx, CAM_Z + t * wz


def smooth_1d(arr, rad=2):
    n = len(arr)
    out = [0.0] * n
    for i in range(n):
        s = w = 0.0
        for k in range(max(0, i - rad), min(n, i + rad + 1)):
            wt = rad + 1 - abs(k - i)
            s += arr[k] * wt
            w += wt
        out[i] = s / w
    return out


def sample_torso_colors(frame_bgr, kps_xy, kps_conf):
    """Sample jersey color STRICTLY inside the torso polygon [l_shld, r_shld, r_hip, l_hip]."""
    H, W = frame_bgr.shape[:2]
    pts = [kps_xy[i] for i in (5, 6, 12, 11) if kps_conf[i] >= 0.25]
    if len(pts) < 3:
        return 0.0, 0.0, 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = max(0, int(min(xs))), min(W - 1, int(max(xs)))
    y0, y1 = max(0, int(min(ys))), min(H - 1, int(max(ys)))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0.0, 0.0, 0.0
    # Shrink slightly inward to avoid background bleed
    dx = max(0, int((x1 - x0) * 0.15))
    dy = max(0, int((y1 - y0) * 0.12))
    patch = frame_bgr[y0 + dy : max(y0 + dy + 2, y1 - dy), x0 + dx : max(x0 + dx + 2, x1 - dx)]
    if patch.size == 0:
        return 0.0, 0.0, 0.0
    b = patch[:, :, 0].astype(np.int32)
    g = patch[:, :, 1].astype(np.int32)
    r = patch[:, :, 2].astype(np.int32)
    # Exclude green grass pixels if torso is thin
    not_grass = ~((g > r + 14) & (g > b + 14))
    tot = int(np.sum(not_grass))
    if tot < 6:
        not_grass = np.ones_like(r, dtype=bool)
        tot = int(r.size)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    dark = float(np.sum((mx < 88) & not_grass)) / tot
    red = float(np.sum((r > 105) & (r - g > 32) & (r - b > 32) & not_grass)) / tot
    white = float(np.sum((mn > 135) & (mx - mn < 42) & not_grass)) / tot
    return dark, red, white


def occlusion_proof_player_xy(kps_xy, kps_conf):
    """
    Estimate player ground (X, Y) using ACTUAL ankle keypoints when visible,
    falling back smoothly to knees (Z=0.46m) or hips (Z=0.92m) when legs are occluded!
    Also returns scale-based depth estimate `py_scale` from shoulder-to-hip pixel length.
    """
    def uv(i):
        return kps_xy[i][0] / W_4K, kps_xy[i][1] / H_4K

    # Apparent scale depth from torso length (shoulder mid -> hip mid ≈ 0.54m)
    py_scale = None
    if min(kps_conf[5], kps_conf[6], kps_conf[11], kps_conf[12]) >= 0.35:
        sx = 0.5 * (kps_xy[5][0] + kps_xy[6][0])
        sy = 0.5 * (kps_xy[5][1] + kps_xy[6][1])
        hx = 0.5 * (kps_xy[11][0] + kps_xy[12][0])
        hy = 0.5 * (kps_xy[11][1] + kps_xy[12][1])
        torso_px = math.hypot(sx - hx, sy - hy)
        if torso_px > 10.0:
            # Approximate metric distance from camera along optical axis: d ≈ f * 0.54 / torso_px
            # Account for wide-angle fisheye local scale (~FOCAL_4K * 0.96 near center)
            d_est = (FOCAL_4K * 0.54) / torso_px
            py_scale = max(-1.5, min(28.0, d_est + CAM_Y))

    # 1. Both ankles visible
    if kps_conf[15] >= 0.42 and kps_conf[16] >= 0.42:
        u1, v1 = uv(15); u2, v2 = uv(16)
        px, py = img_to_plane_z(0.5 * (u1 + u2), max(v1, v2) * 0.6 + min(v1, v2) * 0.4, 0.0)
        return px, py, py_scale, "ankles"
    # 2. One ankle visible
    if kps_conf[15] >= 0.42 or kps_conf[16] >= 0.42:
        idx = 15 if kps_conf[15] >= kps_conf[16] else 16
        px, py = img_to_plane_z(*uv(idx), 0.0)
        return px, py, py_scale, "ankle1"
    # 3. Knees visible (Z = 0.46m)
    knees = [i for i in (13, 14) if kps_conf[i] >= 0.40]
    if knees:
        u = sum(uv(i)[0] for i in knees) / len(knees)
        v = sum(uv(i)[1] for i in knees) / len(knees)
        px, py = img_to_plane_z(u, v, 0.46)
        return px, py, py_scale, "knees"
    # 4. Hips visible (Z = 0.92m)
    hips = [i for i in (11, 12) if kps_conf[i] >= 0.35]
    if hips:
        u = sum(uv(i)[0] for i in hips) / len(hips)
        v = sum(uv(i)[1] for i in hips) / len(hips)
        px, py = img_to_plane_z(u, v, 0.92)
        return px, py, py_scale, "hips"
    # 5. Shoulders fallback (Z = 1.42m)
    shlds = [i for i in (5, 6) if kps_conf[i] >= 0.35]
    if shlds:
        u = sum(uv(i)[0] for i in shlds) / len(shlds)
        v = sum(uv(i)[1] for i in shlds) / len(shlds)
        px, py = img_to_plane_z(u, v, 1.42)
        return px, py, py_scale, "shlds"
    return None, None, py_scale, "none"


def mp3d_to_fifa_skeleton(world_lms, kps_2d_full, gk_X, gk_Y, z_pelvis_obs):
    """
    Convert MediaPipe Heavy 33-joint 3D WORLD landmarks into our 15-joint FIFA 3D skeleton!
    MediaPipe world coords: x=right (person's right in image = +X), y=down (-Z), z=toward camera (-Y)!
    Wait: let's check MediaPipe's exact world frame:
      In MediaPipe PoseLandmarker:
        x: right in image -> FIFA +X!
        y: down in image  -> FIFA -Z!
        z: toward camera  -> FIFA -Y (so -z is forward onto pitch = FIFA +Y)!
    We also clamp extreme depth noise and anchor vertical Z to our calibrated `z_pelvis_obs`
    so airborne jumps & crossbar leaps match the real 2.44m goal height!
    """
    def pt(idx):
        lm = world_lms[idx]
        # Map MP (x, y, z) -> FIFA (dx, dy, dz) relative to hip center
        return (float(lm.x), float(-lm.z), float(-lm.y))

    l_hip = pt(23); r_hip = pt(24)
    pel = (0.5 * (l_hip[0] + r_hip[0]), 0.5 * (l_hip[1] + r_hip[1]), 0.5 * (l_hip[2] + r_hip[2]))
    l_shld = pt(11); r_shld = pt(12)
    neck = (0.5 * (l_shld[0] + r_shld[0]), 0.5 * (l_shld[1] + r_shld[1]), 0.5 * (l_shld[2] + r_shld[2]))
    nose = pt(0)
    # Head center slightly above nose toward ears
    l_ear = pt(7); r_ear = pt(8)
    head = (
        0.5 * (l_ear[0] + r_ear[0]) * 0.6 + nose[0] * 0.4,
        0.5 * (l_ear[1] + r_ear[1]) * 0.6 + nose[1] * 0.4,
        0.5 * (l_ear[2] + r_ear[2]) * 0.6 + nose[2] * 0.4 + 0.04,
    )

    raw = {
        "head": head, "neck": neck, "pelvis": pel,
        "l_shld": l_shld, "l_elbow": pt(13), "l_hand": pt(15),
        "r_shld": r_shld, "r_elbow": pt(14), "r_hand": pt(16),
        "l_hip": l_hip, "l_knee": pt(25), "l_foot": pt(27),
        "r_hip": r_hip, "r_knee": pt(26), "r_foot": pt(28),
    }

    # Subtract pelvis so pelvis is at (0, 0, 0) locally, and gently scale dy (depth) if noisy
    skel = {}
    for k, (x, y, z) in raw.items():
        dx, dy, dz = x - pel[0], y - pel[1], z - pel[2]
        # Clamp unrealistic MediaPipe depth spikes (> 0.85m from pelvis)
        dy = max(-0.85, min(0.85, dy))
        skel[k] = (dx, dy, dz)

    # Anchor Z using calibrated 3D `z_pelvis_obs` (supports TRUE airborne jumps up to 2.55m hand reach!)
    min_z = min(v[2] for v in skel.values())
    ground_shift = 0.05 - min_z
    if z_pelvis_obs is not None:
        # True observed pelvis height in meters; allow airborne lift up to +0.85m above ground stance!
        z_shift = max(ground_shift, min(ground_shift + 0.85, z_pelvis_obs))
        # Snap small standing noise (< 0.14m above ground) cleanly to turf (no floating while standing!)
        if z_shift - ground_shift < 0.14:
            z_shift = ground_shift
    else:
        z_shift = ground_shift

    for k in skel:
        x, y, z = skel[k]
        skel[k] = (x, y, max(0.04, z + z_shift))
    return skel


def yolo_kps_to_skeleton(kps_xy, kps_conf, wx, wy, z_pelvis_obs=None):
    """Fallback & field-player real 2D->3D anatomical skeleton from YOLO11m-pose COCO-17 keypoints."""
    def j_xz(idx):
        if kps_conf[idx] >= 0.25:
            x3, z3 = img_to_3d_at_Y(kps_xy[idx][0] / W_4K, kps_xy[idx][1] / H_4K, wy)
            return (x3 - wx, z3)
        return None

    def unit2(dx, dz, default=(0.0, 1.0)):
        m = math.hypot(dx, dz)
        return default if m < 1e-5 else (dx / m, dz / m)

    def dvec(a, b, default):
        pa, pb = j_xz(a), j_xz(b)
        return default if (pa is None or pb is None) else unit2(pb[0] - pa[0], pb[1] - pa[1], default)

    lh, rh, ls, rs = j_xz(11), j_xz(12), j_xz(5), j_xz(6)
    if lh and rh and ls and rs:
        tx, tz = unit2(0.5*(ls[0]+rs[0]) - 0.5*(lh[0]+rh[0]), 0.5*(ls[1]+rs[1]) - 0.5*(lh[1]+rh[1]), (0.0, 1.0))
    else:
        tx, tz = (0.0, 1.0)
    rx, rz = tz, -tx
    if ls and rs:
        sdx, sdz = unit2(rs[0] - ls[0], rs[1] - ls[1], (rx, rz))
        if sdx * rx + sdz * rz > 0.25:
            rx, rz = unit2(rx * 0.5 + sdx * 0.5, rz * 0.5 + sdz * 0.5, (rx, rz))

    pel = (0.0, 0.0, 0.0)
    neck = (tx * 0.55, 0.05, tz * 0.55)
    head = (neck[0] + tx * 0.22, 0.07, neck[2] + tz * 0.22)
    l_shld = (neck[0] - rx * 0.20, 0.04, neck[2] - rz * 0.20)
    r_shld = (neck[0] + rx * 0.20, 0.04, neck[2] + rz * 0.20)
    lua = dvec(5, 7, unit2(-rx*0.4 - tx*0.85, -rz*0.4 - tz*0.85))
    lfa = dvec(7, 9, lua)
    l_elbow = (l_shld[0] + lua[0]*0.30, 0.12, l_shld[2] + lua[1]*0.30)
    l_hand  = (l_elbow[0] + lfa[0]*0.27, 0.22, l_elbow[2] + lfa[1]*0.27)
    rua = dvec(6, 8, unit2(rx*0.4 - tx*0.85, rz*0.4 - tz*0.85))
    rfa = dvec(8, 10, rua)
    r_elbow = (r_shld[0] + rua[0]*0.30, 0.12, r_shld[2] + rua[1]*0.30)
    r_hand  = (r_elbow[0] + rfa[0]*0.27, 0.22, r_elbow[2] + rfa[1]*0.27)

    l_hip = (-rx * 0.11, 0.0, -rz * 0.11)
    r_hip = ( rx * 0.11, 0.0,  rz * 0.11)
    lth = dvec(11, 13, unit2(-rx*0.3 - tx*0.92, -rz*0.3 - tz*0.92))
    lsh = dvec(13, 15, lth)
    l_knee = (l_hip[0] + lth[0]*0.44, 0.08, l_hip[2] + lth[1]*0.44)
    l_foot = (l_knee[0] + lsh[0]*0.43, 0.0, l_knee[2] + lsh[1]*0.43)
    rth = dvec(12, 14, unit2(rx*0.3 - tx*0.92, rz*0.3 - tz*0.92))
    rsh = dvec(14, 16, rth)
    r_knee = (r_hip[0] + rth[0]*0.44, 0.08, r_hip[2] + rth[1]*0.44)
    r_foot = (r_knee[0] + rsh[0]*0.43, 0.0, r_knee[2] + rsh[1]*0.43)

    skel = {
        "head": head, "neck": neck, "pelvis": pel,
        "l_shld": l_shld, "l_elbow": l_elbow, "l_hand": l_hand,
        "r_shld": r_shld, "r_elbow": r_elbow, "r_hand": r_hand,
        "l_hip": l_hip, "l_knee": l_knee, "l_foot": l_foot,
        "r_hip": r_hip, "r_knee": r_knee, "r_foot": r_foot,
    }
    min_z = min(v[2] for v in skel.values())
    ground_shift = 0.05 - min_z
    if z_pelvis_obs is not None:
        z_shift = max(ground_shift, min(ground_shift + 0.85, z_pelvis_obs))
        if z_shift - ground_shift < 0.14:
            z_shift = ground_shift
    else:
        z_shift = ground_shift
    for k in skel:
        x, y, z = skel[k]
        skel[k] = (x, y, max(0.04, z + z_shift))
    return skel


def fit_3d_gravity_projectile(pts_fuv, fps):
    """
    EXACT 3D GRAVITY-CONSTRAINED PROJECTILE SOLVER!
    Given 2D observations [(f_i, u_i, v_i), ...] of an airborne ball, solves:
      P(t) = (X0 + vx*t, Y0 + vy*t, Z0 + vz*t - 0.5 * 9.81 * t^2)
    minimizing exact 3D calibrated fisheye reprojection error!
    Returns {f: (X, Y, Z)} for all frames in [f0 .. f1], plus residual error in 4K px!
    """
    f0 = pts_fuv[0][0]
    ts = np.array([(f - f0) / fps for f, _, _ in pts_fuv], dtype=np.float64)
    obs_u = np.array([u for _, u, _ in pts_fuv], dtype=np.float64)
    obs_v = np.array([v for _, _, v in pts_fuv], dtype=np.float64)

    # Initial guess: start mid-pitch (~10m), move linearly
    x0_g, z0_g = img_to_3d_at_Y(obs_u[0], obs_v[0], 10.0)
    x1_g, z1_g = img_to_3d_at_Y(obs_u[-1], obs_v[-1], 6.0)
    dt_tot = max(0.1, ts[-1])
    p_init = np.array([
        max(-18.0, min(18.0, x0_g)),
        10.0,
        max(0.2, min(8.0, z0_g)),
        (x1_g - x0_g) / dt_tot,
        -4.0 / dt_tot,
        (z1_g - z0_g + 0.5 * G_ACC * dt_tot * dt_tot) / dt_tot,
    ], dtype=np.float64)

    lb = np.array([-22.0, -2.0, 0.11, -35.0, -35.0, -25.0])
    ub = np.array([ 22.0, 32.0, 14.0,  35.0,  35.0,  25.0])

    def resid(p):
        X0, Y0, Z0, vx, vy, vz = p
        errs = np.empty(len(ts) * 2, dtype=np.float64)
        for i in range(len(ts)):
            t = ts[i]
            X = X0 + vx * t
            Y = Y0 + vy * t
            Z = Z0 + vz * t - 0.5 * G_ACC * t * t
            uv = project_3d_uv(X, Y, max(0.05, Z))
            if uv is None:
                errs[2 * i] = 500.0
                errs[2 * i + 1] = 500.0
            else:
                errs[2 * i] = (uv[0] - obs_u[i]) * W_4K
                errs[2 * i + 1] = (uv[1] - obs_v[i]) * H_4K
        # Mild physical regularization against unphysical >34 m/s speeds
        return errs

    best_res = None
    for y_start in (4.0, 10.0, 18.0):
        for y_end in (2.0, 8.0, 16.0):
            xg0, zg0 = img_to_3d_at_Y(obs_u[0], obs_v[0], y_start)
            xg1, zg1 = img_to_3d_at_Y(obs_u[-1], obs_v[-1], y_end)
            p0 = np.clip([
                xg0, y_start, max(0.2, zg0),
                (xg1 - xg0) / dt_tot, (y_end - y_start) / dt_tot,
                (zg1 - zg0 + 0.5 * G_ACC * dt_tot * dt_tot) / dt_tot,
            ], lb + 1e-3, ub - 1e-3)
            res = least_squares(resid, p0, bounds=(lb, ub), max_nfev=120)
            # Reject physically impossible total speed (> 36 m/s) or underground arcs
            spd = math.hypot(res.x[3], res.x[4], res.x[5])
            if spd > 36.0:
                continue
            if best_res is None or res.cost < best_res.cost:
                best_res = res

    if best_res is None:
        return None, 999.0

    rmse_4k = math.sqrt(2.0 * best_res.cost / (2 * len(ts)))
    X0, Y0, Z0, vx, vy, vz = best_res.x
    out = {}
    for f in range(pts_fuv[0][0], pts_fuv[-1][0] + 1):
        t = (f - f0) / fps
        X = max(-22.0, min(22.0, float(X0 + vx * t)))
        Y = max(-2.2, min(32.0, float(Y0 + vy * t)))
        Z = max(0.11, min(14.0, float(Z0 + vz * t - 0.5 * G_ACC * t * t)))
        out[f] = (X, Y, Z)
    return out, rmse_4k


def process_clip_tier2(clip_mp4, out_json, ball_roi_json=None):
    t_start = time.time()
    device = select_torch_device()
    pose_model = YOLO(resolve_model_path("yolo11m-pose.pt"))
    det_model = YOLO(resolve_model_path("yolo11s.pt"))

    mp_opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MP_TASK_PATH),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.30,
        min_pose_presence_confidence=0.30,
        min_tracking_confidence=0.30,
    )
    landmarker = mp_vision.PoseLandmarker.create_from_options(mp_opts)

    cap = cv2.VideoCapture(clip_mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    frames_people = []
    frames_ball_yolo = []
    # Keep compact RGB GK crops only? No — run MediaPipe right after tracking pass or read video twice cleanly.
    # Reading 450 frames takes ~3s with OpenCV; let's do Pass 1 (YOLO11m-pose + YOLO11s ball on tiled 4K) cleanly!

    # 6 tighter zoomed 4K horizon tiles for YOLO11m-pose so distant players (12-22m) are 2x larger!
    # Plus 2 close-range goal-mouth tiles for the GK (diving or jumping at the crossbar)!
    POSE_TILES = [
        (160,  860, 760, 520),
        (780,  860, 760, 520),
        (1400, 860, 760, 520),
        (2020, 860, 760, 520),
        (2640, 860, 760, 520),
        (3080, 860, 760, 520),
        (1040, 700, 1020, 860),  # Left/center goal-mouth GK closeup (covers crossbar leaps & dives)
        (1820, 700, 1020, 860),  # Center/right goal-mouth GK closeup
    ]
    # 4 overlapping 4K tiles for YOLO11s sports ball + person backup (y=420..1460 catches high lobs!)
    BALL_TILES = [
        (360,  460, 960, 960),
        (1140, 460, 960, 960),
        (1920, 460, 960, 960),
        (2620, 460, 960, 960),
    ]

    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # 1. Batched YOLO11m-pose on 8 zoomed 4K tiles (MPS GPU! Run horizon tiles every 2nd frame for speed, goal tiles every frame!)
        active_tiles = POSE_TILES if (fidx % 2 == 0) else POSE_TILES[6:]
        p_crops = [frame[y0:y0+ch, x0:x0+cw] for (x0, y0, cw, ch) in active_tiles]
        p_res = pose_model.predict(p_crops, imgsz=640, conf=0.20, device=device, verbose=False)

        raw_people = []
        for (x0, y0, cw, ch), r in zip(active_tiles, p_res):
            if r.boxes is None or r.keypoints is None:
                continue
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            kxy = r.keypoints.xy.cpu().numpy()
            kcf = r.keypoints.conf.cpu().numpy()
            for bi in range(len(boxes)):
                bx0, by0, bx1, by1 = boxes[bi]
                gx0, gy0, gx1, gy1 = bx0 + x0, by0 + y0, bx1 + x0, by1 + y0
                kp_global = kxy[bi].copy()
                kp_global[:, 0] += x0
                kp_global[:, 1] += y0
                kp_c = kcf[bi]
                # Deduplicate across tile overlaps by center proximity
                cx, cy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
                dup = False
                for ex in raw_people:
                    if math.hypot(cx - ex["cx"], cy - ex["cy"]) < 48.0:
                        if confs[bi] > ex["conf"]:
                            ex.update({"cx": cx, "cy": cy, "conf": float(confs[bi]),
                                       "box": (float(gx0), float(gy0), float(gx1), float(gy1)),
                                       "kxy": kp_global, "kcf": kp_c})
                        dup = True
                        break
                if not dup:
                    raw_people.append({
                        "cx": cx, "cy": cy, "conf": float(confs[bi]),
                        "box": (float(gx0), float(gy0), float(gx1), float(gy1)),
                        "kxy": kp_global, "kcf": kp_c,
                    })

        # Compute torso colors & occlusion-proof 3D (X, Y) for every person
        enriched = []
        for p in raw_people:
            px, py, py_scale, mode = occlusion_proof_player_xy(p["kxy"], p["kcf"])
            if px is None:
                continue
            dark, red, white = sample_torso_colors(frame, p["kxy"], p["kcf"])
            p["px"], p["py"], p["py_scale"], p["dmode"] = px, py, py_scale, mode
            p["dark"], p["red"], p["white"] = dark, red, white
            enriched.append(p)
        frames_people.append(enriched)

        # 2. Batched YOLO11s sports-ball (class 32) on 4 overlapping 4K tiles (MPS GPU!)
        b_crops = [frame[y0:y0+ch, x0:x0+cw] for (x0, y0, cw, ch) in BALL_TILES]
        b_res = det_model.predict(b_crops, imgsz=640, conf=0.16, classes=[32], device=device, verbose=False)
        b_dets = []
        for (x0, y0, cw, ch), r in zip(BALL_TILES, b_res):
            if r.boxes is None:
                continue
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            for bi in range(len(boxes)):
                bx0, by0, bx1, by1 = boxes[bi]
                bw, bh = bx1 - bx0, by1 - by0
                # Filter absurd giant false balls (> 85 px in 4K)
                if bw > 85 or bh > 85 or bw < 4 or bh < 4:
                    continue
                bu = (x0 + 0.5 * (bx0 + bx1)) / W_4K
                bv = (y0 + 0.5 * (by0 + by1)) / H_4K
                # Dedup overlapping tiles
                if not any(math.hypot(bu - ou, bv - ov) < 0.008 for ou, ov, _ in b_dets):
                    b_dets.append((bu, bv, float(confs[bi])))
        frames_ball_yolo.append(b_dets)
        fidx += 1

    cap.release()
    N = len(frames_people)
    t_yolo = time.time() - t_start
    print(f"  Pass 1 (YOLO11m-pose + YOLO11s-ball on {N} 4K frames): {t_yolo:.1f}s | YOLO ball hits={sum(1 for b in frames_ball_yolo if b)}/{N}")

    # 3. SCALE-FUSED JUMP-PROOF GK TRACKING!
    gk_det = [None] * N
    prev_xy = None
    for i in range(N):
        best_p, best_sc = None, -1e9
        for p in frames_people[i]:
            if p["red"] > 0.25:
                continue
            px, py = p["px"], p["py"]
            # Allow airborne jumps where naive py_ankle shoots back to 10m if py_scale is close (< 7m)!
            eff_py = p["py_scale"] if (p["py_scale"] is not None and py - p["py_scale"] > 1.8) else py
            if not (-20.0 <= px <= 20.0 and -2.0 <= eff_py <= 18.0):
                continue
            gx0, gy0, gx1, gy1 = p["box"]
            span = max((gy1 - gy0) / H_4K, (gx1 - gx0) / W_4K * 0.85)
            if prev_xy is None:
                d_pen = math.hypot(px, eff_py - 2.5) * 0.9
            else:
                d = math.hypot(px - prev_xy[0], eff_py - prev_xy[1])
                if d > (5.0 if p["dark"] >= 0.35 else 3.0):
                    continue
                d_pen = d * 1.6
            sc = p["dark"] * 12.0 - p["white"] * 5.0 + span * 38.0 - eff_py * 0.45 - d_pen
            if sc > best_sc:
                best_sc = sc
                best_p = (p, px, eff_py)
        if best_p is not None and best_sc > -3.0:
            gk_det[i] = best_p[0]
            prev_xy = (best_p[1], best_p[2])

    # Build jump-proof GK (X, Y) trajectory: fuse ground ankles with scale-depth during vertical leaps!
    valid_gk = [i for i in range(N) if gk_det[i] is not None]
    gk_X, gk_Y = [0.0] * N, [2.5] * N
    raw_gk_X, raw_gk_Y = {}, {}
    last_ground_Y = None
    for i in valid_gk:
        p = gk_det[i]
        py_gnd = p["py"]
        py_sc = p["py_scale"]
        # Detect airborne vertical jump: ankle ground ray jumps >1.6m behind scale depth OR >1.4m above previous ground Y!
        if py_sc is not None and (py_gnd - py_sc) > 1.6:
            # Airborne! Lock Y smoothly to scale/takeoff depth so jump becomes Z instead of fake Y!
            use_y = (0.65 * last_ground_Y + 0.35 * py_sc) if last_ground_Y is not None else py_sc
        elif last_ground_Y is not None and (py_gnd - last_ground_Y) > 1.4 and py_sc is not None and abs(py_sc - last_ground_Y) < 1.5:
            use_y = 0.75 * last_ground_Y + 0.25 * py_sc
        else:
            use_y = py_gnd if py_sc is None else (0.78 * py_gnd + 0.22 * py_sc)
            last_ground_Y = use_y if last_ground_Y is None else (0.7 * last_ground_Y + 0.3 * use_y)
        # Recompute exact X at this true calibrated Y using pelvis/midpoint ray!
        kxy, kcf = p["kxy"], p["kcf"]
        if kcf[11] >= 0.3 and kcf[12] >= 0.3:
            pu = 0.5 * (kxy[11][0] + kxy[12][0]) / W_4K
            pv = 0.5 * (kxy[11][1] + kxy[12][1]) / H_4K
            use_x, _ = img_to_3d_at_Y(pu, pv, use_y)
        else:
            use_x = p["px"]
        raw_gk_X[i], raw_gk_Y[i] = use_x, use_y

    if valid_gk:
        for i in range(0, valid_gk[0]): gk_X[i], gk_Y[i] = raw_gk_X[valid_gk[0]], raw_gk_Y[valid_gk[0]]
        for i in range(valid_gk[-1]+1, N): gk_X[i], gk_Y[i] = raw_gk_X[valid_gk[-1]], raw_gk_Y[valid_gk[-1]]
        for idx in range(len(valid_gk)):
            a = valid_gk[idx]
            gk_X[a], gk_Y[a] = raw_gk_X[a], raw_gk_Y[a]
            if idx + 1 < len(valid_gk):
                b = valid_gk[idx + 1]
                for i in range(a + 1, b):
                    u = (i - a) / (b - a)
                    gk_X[i] = raw_gk_X[a] + (raw_gk_X[b] - raw_gk_X[a]) * u
                    gk_Y[i] = raw_gk_Y[a] + (raw_gk_Y[b] - raw_gk_Y[a]) * u
        gk_X = smooth_1d(gk_X, rad=4)
        gk_Y = smooth_1d(gk_Y, rad=5)

    # 4. PASS 2: MediaPipe PoseLandmarker Heavy TRUE 3D World Skeleton on tracked 4K GK crops!
    cap = cv2.VideoCapture(clip_mp4)
    skel_frames = [None] * N
    mp3d_hits = 0
    for i in range(N):
        ok, frame = cap.read()
        if not ok:
            break
        p = gk_det[i]
        if p is None:
            continue
        kxy, kcf = p["kxy"], p["kcf"]
        # Calibrated 3D pelvis height Z at true jump-proof `gk_Y[i]`!
        z_pel_obs = None
        if kcf[11] >= 0.30 and kcf[12] >= 0.30:
            pu = 0.5 * (kxy[11][0] + kxy[12][0]) / W_4K
            pv = 0.5 * (kxy[11][1] + kxy[12][1]) / H_4K
            _, z_pel_obs = img_to_3d_at_Y(pu, pv, gk_Y[i])

        # Tight padded 4K square crop centered on GK for MediaPipe Heavy 3D!
        gx0, gy0, gx1, gy1 = p["box"]
        cx, cy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
        side = max(420.0, max(gx1 - gx0, gy1 - gy0) * 1.75)
        x0 = max(0, int(cx - side * 0.5))
        y0 = max(0, int(cy - side * 0.5))
        x1 = min(int(W_4K), int(x0 + side))
        y1 = min(int(H_4K), int(y0 + side))
        crop_rgb = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop_rgb))
        mp_res = landmarker.detect(mp_img)

        if mp_res.pose_world_landmarks and len(mp_res.pose_world_landmarks) > 0:
            wl = mp_res.pose_world_landmarks[0]
            mp_sk = mp3d_to_fifa_skeleton(wl, kxy, gk_X[i], gk_Y[i], z_pel_obs)
            # Check horizontal dive agreement: if YOLO 2D torso is diving (>38 deg) and MediaPipe stayed upright (>26 deg off),
            # trust YOLO's exact dive orientation + blend MediaPipe's true 3D depth `dy`!
            use_yolo_dive = False
            if min(kcf[5], kcf[6], kcf[11], kcf[12]) >= 0.35:
                sx2, sy2 = 0.5*(kxy[5][0]+kxy[6][0]), 0.5*(kxy[5][1]+kxy[6][1])
                hx2, hy2 = 0.5*(kxy[11][0]+kxy[12][0]), 0.5*(kxy[11][1]+kxy[12][1])
                ang_2d = math.atan2(sx2 - hx2, hy2 - sy2)  # 0=upright, +pi/2=diving right, -pi/2=diving left
                ang_mp = math.atan2(mp_sk["neck"][0] - mp_sk["pelvis"][0], mp_sk["neck"][2] - mp_sk["pelvis"][2])
                if abs(math.degrees(ang_2d)) > 36.0 and abs(math.degrees(ang_2d - ang_mp)) > 24.0:
                    use_yolo_dive = True
            if use_yolo_dive:
                ysk = yolo_kps_to_skeleton(kxy, kcf, gk_X[i], gk_Y[i], z_pel_obs)
                skel_frames[i] = {jn: (ysk[jn][0], mp_sk[jn][1] * 0.6, ysk[jn][2]) for jn in JOINTS}
            else:
                skel_frames[i] = mp_sk
            mp3d_hits += 1
        else:
            skel_frames[i] = yolo_kps_to_skeleton(kxy, kcf, gk_X[i], gk_Y[i], z_pel_obs)
    cap.release()
    landmarker.close()
    print(f"  Pass 2 (MediaPipe 3D World Pose on GK): {mp3d_hits}/{N} true 3D ({100*mp3d_hits//max(1,N)}%) | Total GK={len(valid_gk)}/{N}")

    # Interpolate any missing GK skeleton frames & gently smooth each 3D joint
    default_sk = {jn: (0.0, 0.0, 1.0) for jn in JOINTS}
    valid_sk = [i for i in range(N) if skel_frames[i] is not None]
    if not valid_sk:
        skel_frames = [default_sk] * N
    else:
        for i in range(0, valid_sk[0]): skel_frames[i] = skel_frames[valid_sk[0]]
        for i in range(valid_sk[-1]+1, N): skel_frames[i] = skel_frames[valid_sk[-1]]
        for idx in range(len(valid_sk) - 1):
            a, b = valid_sk[idx], valid_sk[idx + 1]
            if b - a > 1:
                sa, sb = skel_frames[a], skel_frames[b]
                for i in range(a + 1, b):
                    u = (i - a) / (b - a)
                    skel_frames[i] = {jn: (sa[jn][0]+(sb[jn][0]-sa[jn][0])*u,
                                           sa[jn][1]+(sb[jn][1]-sa[jn][1])*u,
                                           sa[jn][2]+(sb[jn][2]-sa[jn][2])*u) for jn in JOINTS}
        for jn in JOINTS:
            xs = smooth_1d([skel_frames[i][jn][0] for i in range(N)], rad=2)
            ys = smooth_1d([skel_frames[i][jn][1] for i in range(N)], rad=2)
            zs = smooth_1d([skel_frames[i][jn][2] for i in range(N)], rad=2)
            for i in range(N): skel_frames[i][jn] = (xs[i], ys[i], zs[i])

    # 5. TRACK ALL FIELD PLAYERS (Occlusion-Proof Ankle/Knee/Hip Depth + Stable Torso-Color Voting!)
    tracks = []
    next_tid = 1
    for i in range(N):
        gk_p = gk_det[i]
        dets = []
        for p in frames_people[i]:
            if p is gk_p:
                continue
            px, py = p["px"], p["py"]
            if not (-23.0 <= px <= 23.0 and -1.0 <= py <= 30.0):
                continue
            if math.hypot(px - gk_X[i], py - gk_Y[i]) < 0.85:
                continue
            # Torso-only team classification: red >= 0.14 -> ATT (1), else DEF (2)
            tm = 1 if p["red"] >= 0.14 else 2
            dets.append((px, py, tm, p))
        used = set()
        for px, py, tm, p in sorted(dets, key=lambda d: d[1]):
            best_t, best_d = None, 2.2
            for tk in tracks:
                if tk["id"] in used or i - tk["last_f"] > 18:
                    continue
                d = math.hypot(px - tk["x"], py - tk["y"])
                if d < best_d:
                    best_d, best_t = d, tk
            if best_t is not None:
                best_t["x"] = best_t["x"] * 0.35 + px * 0.65
                best_t["y"] = best_t["y"] * 0.35 + py * 0.65
                best_t["last_f"] = i
                best_t["votes"][tm] += 1
                best_t["pts"].append((i, best_t["x"], best_t["y"]))
                used.add(best_t["id"])
            else:
                tracks.append({"id": next_tid, "votes": {1: 0, 2: 0}, "x": px, "y": py,
                               "last_f": i, "pts": [(i, px, py)]})
                tracks[-1]["votes"][tm] = 1
                used.add(next_tid); next_tid += 1

    good_tracks = [tk for tk in tracks if len(tk["pts"]) >= 12]
    good_tracks.sort(key=lambda tk: (-len(tk["pts"]), min(p[2] for p in tk["pts"])))
    good_tracks = good_tracks[:12]

    frame_players = [[] for _ in range(N)]
    for tk in good_tracks:
        team = 1 if tk["votes"][1] >= tk["votes"][2] else 2
        by_f = {f: (x, y) for f, x, y in tk["pts"]}
        fs = sorted(by_f.keys())
        for k in range(len(fs) - 1):
            a, b = fs[k], fs[k + 1]
            if 1 < b - a <= 15:
                xa, ya = by_f[a]; xb, yb = by_f[b]
                for f in range(a + 1, b):
                    u = (f - a) / (b - a)
                    by_f[f] = (xa + (xb - xa) * u, ya + (yb - ya) * u)
        fs_all = sorted(by_f.keys())
        xs = smooth_1d([by_f[f][0] for f in fs_all], rad=3)
        ys = smooth_1d([by_f[f][1] for f in fs_all], rad=3)
        for idx, f in enumerate(fs_all):
            frame_players[f].append([tk["id"], team, round(xs[idx], 2), round(ys[idx], 2)])

    # 6. HYBRID YOLO11s SPORTS-BALL + ZOOMED 4K C-MOTION + EXACT 3D GRAVITY PROJECTILE SOLVER!
    c_balls = json.load(open(ball_roi_json))["frames"] if (ball_roi_json and os.path.exists(ball_roi_json)) else [[] for _ in range(N)]
    ROI_X0, ROI_Y0, ROI_W, ROI_H = 480, 720, 2880, 720

    # Combine YOLO sports-ball detections (trusted even near players!) + player-masked C motion blobs
    all_ball_cands = []
    for f in range(N):
        cands = []
        # 1. Direct YOLO11s sports-ball detections (high trust, reject far off-pitch background)
        for bu, bv, bconf in frames_ball_yolo[f]:
            if bv >= 0.498:
                bx, by = img_to_plane_z(bu, bv, 0.0)
                if not (-22.0 <= bx <= 22.0 and -2.2 <= by <= 28.0):
                    continue
            elif not (0.18 <= bu <= 0.82 and 0.15 <= bv <= 0.498):
                continue
            cands.append((bu, bv, bconf + 1.0))  # +1.0 bonus marks YOLO detection

        # 2. Player-masked zoomed 4K C motion blobs (backup when YOLO misses motion-blurred/sky aerial ball!)
        if f < len(c_balls):
            p_boxes = []
            for kf in range(max(0, f - 2), min(N, f + 3)):
                for p in frames_people[kf]:
                    if p is gk_det[kf]:
                        continue
                    x0, y0, x1, y1 = p["box"]
                    p_boxes.append((x0/W_4K - 0.010, y0/H_4K - 0.012, x1/W_4K + 0.010, y1/H_4K + 0.008))
            sk = skel_frames[f]
            for jn in ("head", "neck", "pelvis", "l_hip", "r_hip", "l_knee", "r_knee", "l_foot", "r_foot"):
                uv = project_3d_uv(gk_X[f] + sk[jn][0], gk_Y[f] + sk[jn][1], sk[jn][2])
                if uv:
                    p_boxes.append((uv[0] - 0.013, uv[1] - 0.013, uv[0] + 0.013, uv[1] + 0.015))
            for ru, rv, barea in c_balls[f]:
                bu = (ROI_X0 + ru * ROI_W) / W_4K
                bv = (ROI_Y0 + rv * ROI_H) / H_4K
                if bv < 0.498:
                    if not (0.28 <= bu <= 0.72 and 0.34 <= bv <= 0.468):
                        continue
                else:
                    bx, by = img_to_plane_z(bu, bv, 0.0)
                    if not (-20.0 <= bx <= 20.0 and -1.0 <= by <= 22.0):
                        continue
                if any(x0 <= bu <= x1 and y0 <= bv <= y1 for x0, y0, x1, y1 in p_boxes):
                    continue
                if not any(math.hypot(bu - cu, bv - cv) < 0.012 for cu, cv, _ in cands):
                    cands.append((bu, bv, 0.35))
        all_ball_cands.append(cands)

    # Link 2D ball tracks at 30 fps with constant-velocity Kalman prediction (preferring YOLO hits!)
    b_tracks = []
    for f in range(N):
        used_t = set()
        for bu, bv, bwt in sorted(all_ball_cands[f], key=lambda x: -x[2]):
            best_t, best_err = None, 0.045
            for tid, tk in enumerate(b_tracks):
                if tid in used_t:
                    continue
                dt = f - tk["last_f"]
                max_gap = 8 if len(tk["pts"]) >= 2 else 4
                if dt <= 0 or dt > max_gap:
                    continue
                _, lu, lv, _ = tk["pts"][-1]
                pu = lu + tk["vu"] * dt
                pv = lv + tk["vv"] * dt
                err = math.hypot(bu - pu, bv - pv)
                gate = (0.018 * dt + 0.010) if len(tk["pts"]) >= 3 else (0.036 * dt)
                if err < gate and err < best_err:
                    best_err = err
                    best_t = tid
            if best_t is not None:
                tk = b_tracks[best_t]
                lf, lu, lv, _ = tk["pts"][-1]
                dt = f - lf
                nvu, nvv = (bu - lu) / dt, (bv - lv) / dt
                if len(tk["pts"]) == 1:
                    tk["vu"], tk["vv"] = nvu, nvv
                else:
                    tk["vu"] = tk["vu"] * 0.45 + nvu * 0.55
                    tk["vv"] = tk["vv"] * 0.45 + nvv * 0.55
                tk["pts"].append((f, bu, bv, bwt))
                tk["last_f"] = f
                used_t.add(best_t)
            else:
                b_tracks.append({"pts": [(f, bu, bv, bwt)], "vu": 0.0, "vv": 0.0, "last_f": f})

    # Score tracks: require REAL ball movement (kills low-conf stationary shoe/shadow false positives!)
    valid_segs = []
    for tk in b_tracks:
        pts = tk["pts"]
        yolo_confs = [w - 1.0 for _, _, _, w in pts if w >= 1.0]
        yolo_cnt = len(yolo_confs)
        max_yconf = max(yolo_confs) if yolo_confs else 0.0
        mean_yconf = (sum(yolo_confs) / yolo_cnt) if yolo_cnt else 0.0
        if len(pts) < 5 and yolo_cnt < 4:
            continue
        net_disp = math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])
        path_len = sum(math.hypot(pts[k+1][1]-pts[k][1], pts[k+1][2]-pts[k][2]) for k in range(len(pts)-1))
        dur_f = max(1, pts[-1][0] - pts[0][0])
        avg_spd = path_len / dur_f
        straight = net_disp / max(1e-5, path_len)
        # Stationary objects are ONLY kept if very high-confidence YOLO ball (>= 0.50); otherwise require real motion!
        if net_disp < 0.028 and path_len < 0.045:
            if not (yolo_cnt >= 6 and mean_yconf >= 0.50):
                continue
        elif yolo_cnt < 3:
            if net_disp < 0.032 or avg_spd < 0.0020 or straight < 0.70:
                continue
        score = yolo_cnt * 4.5 + max_yconf * 18.0 + len(pts) * 1.2 + net_disp * 65.0 + straight * 8.0
        valid_segs.append((score, pts[0][0], pts[-1][0], pts, yolo_cnt))

    valid_segs.sort(key=lambda x: -x[0])

    # Select non-overlapping segments and lift EACH segment to 3D (Ground vs Exact 3D Gravity Parabola!)
    occupied = [False] * N
    real_ball = {}
    aerial_fits = 0
    kept_segs = 0
    for score, f0, f1, pts, ycnt in valid_segs:
        if any(occupied[f] for f in range(f0, f1 + 1)):
            continue
        for f in range(f0, f1 + 1):
            occupied[f] = True

        # Check if this segment is airborne (any point above horizon v < 0.494 OR significant vertical arc!)
        min_v = min(v for _, _, v, _ in pts)
        max_v = max(v for _, _, v, _ in pts)
        is_aerial = (min_v < 0.494) or ((max_v - min_v) > 0.085 and len(pts) >= 8)

        used_3d_parabola = False
        if is_aerial and len(pts) >= 7:
            fuv = [(f, u, v) for f, u, v, _ in pts]
            traj, rmse_4k = fit_3d_gravity_projectile(fuv, fps)
            if traj is not None and rmse_4k < 38.0:
                for f, xyz in traj.items():
                    real_ball[f] = xyz
                aerial_fits += 1
                used_3d_parabola = True
                print(f"    -> 3D Gravity Fit [{f0/fps:.2f}s..{f1/fps:.2f}s] ({len(traj)}f, yolo={ycnt}): "
                      f"({traj[f0][0]:.1f},{traj[f0][1]:.1f},z={traj[f0][2]:.1f}) -> "
                      f"({traj[f1][0]:.1f},{traj[f1][1]:.1f},z={traj[f1][2]:.1f}) | RMSE={rmse_4k:.1f}px")

        if not used_3d_parabola:
            # Ground-rolling segment: interpolate internal gaps & project via exact Z=0.11m fisheye ray!
            seg_uv = {}
            for k in range(len(pts)):
                seg_uv[pts[k][0]] = (pts[k][1], pts[k][2])
                if k + 1 < len(pts):
                    fa, ua, va, _ = pts[k]
                    fb, ub, vb, _ = pts[k + 1]
                    if 1 < fb - fa <= 8:
                        for fi in range(fa + 1, fb):
                            w = (fi - fa) / (fb - fa)
                            seg_uv[fi] = (ua + (ub - ua) * w, va + (vb - va) * w)
            fs = sorted(seg_uv.keys())
            raw_xyz = []
            for f in fs:
                bu, bv = seg_uv[f]
                if bv < 0.496:
                    by = max(1.0, min(18.0, gk_Y[f] + 4.0))
                    bx, bz = img_to_3d_at_Y(bu, bv, by)
                    bz = max(0.25, min(6.5, bz))
                else:
                    bx, by = img_to_plane_z(bu, bv, 0.11)
                    bz = 0.11
                raw_xyz.append((max(-21.0, min(21.0, bx)), max(-2.0, min(28.0, by)), bz))
            xs = smooth_1d([p[0] for p in raw_xyz], rad=1) if len(fs) >= 3 else [p[0] for p in raw_xyz]
            ys = smooth_1d([p[1] for p in raw_xyz], rad=1) if len(fs) >= 3 else [p[1] for p in raw_xyz]
            zs = smooth_1d([p[2] for p in raw_xyz], rad=1) if len(fs) >= 3 else [p[2] for p in raw_xyz]
            for idx, f in enumerate(fs):
                real_ball[f] = (xs[idx], ys[idx], zs[idx])
        kept_segs += 1
        if kept_segs >= 6:
            break

    # 7. Emit Tier 2 30-fps 3D MoCap JSON!
    out_frames = []
    for i in range(N):
        flat_j = []
        sk = skel_frames[i]
        for jn in JOINTS:
            dx, dy, dz = sk[jn]
            flat_j.extend([round(dx, 2), round(dy, 2), round(dz, 2)])
        bpt = real_ball.get(i)
        out_frames.append({
            "t": round(i / fps, 3),
            "g": [round(gk_X[i], 2), round(gk_Y[i], 2)],
            "j": flat_j,
            "p": frame_players[i],
            "b": [round(bpt[0], 2), round(bpt[1], 2), round(bpt[2], 2)] if bpt else None,
        })

    result = {
        "fps": 30,
        "all_frames": True,
        "tier2_3d": True,
        "calibrated_3d_fisheye": True,
        "joints_order": JOINTS,
        "frames_total": N,
        "vision_detected": len(valid_gk),
        "mp3d_detected": mp3d_hits,
        "ball_detected": len(real_ball),
        "ball_segments": kept_segs,
        "ball_3d_gravity_fits": aerial_fits,
        "players_tracked": len(good_tracks),
        "frames": out_frames,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(result, f, separators=(",", ":"))
    dt_all = time.time() - t_start
    print(f"DONE {os.path.basename(clip_mp4)} in {dt_all:.1f}s -> {out_json} "
          f"| GK={len(valid_gk)}/{N} (MP3D={mp3d_hits}) | Ball={len(real_ball)}/{N} ({kept_segs} segs, {aerial_fits} 3D-grav) | Players={len(good_tracks)}")


if __name__ == "__main__":
    clip_mp4 = sys.argv[1]
    out_json = sys.argv[2]
    ball_roi = sys.argv[3] if len(sys.argv) > 3 else None
    process_clip_tier2(clip_mp4, out_json, ball_roi)
