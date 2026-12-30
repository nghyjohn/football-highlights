#!/usr/bin/env python3
"""
gk_mocap_tier2_v3.py — Calibrated Single-Camera 3D GK Biomechanics & Zoomed Multi-Player MoCap
Combines Tier 2 (3D Equidistant Fisheye + MediaPipe Heavy 3D World Skeleton + 3D Gravity Ball)
with Tier 3 v2 / Match-Tactics upgrades:
  - Dynamic JSON calibration (--calib)
  - 1.5x zoomed far-box YOLO11m-pose tiling + 2D IoU NMS + conf>=0.34 / mean_conf>=0.42 ghost filter
  - Lighting-invariant LAB Light (White/Orange/Red = ATT) vs Dark (Black/Navy/Blue = DEF) torso classifier
  - Spectator-stand & off-pitch spatial masking + GK 2D-box self-exclusion
  - Bounce-ray physics cleaner eliminating ground-projection ball depth yo-yos
  - Automatic visual verification contact sheet across all clips
"""
import argparse
import glob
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
from gk_biomechanics import enforce_human_biomechanics

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from common import get_models_dir, resolve_model_path, select_torch_device

MODELS_DIR = str(get_models_dir())
MP_TASK_PATH = os.path.join(MODELS_DIR, "pose_landmarker_heavy.task")
G_ACC = 9.81

JOINTS = [
    "head", "neck", "pelvis",
    "l_shld", "l_elbow", "l_hand",
    "r_shld", "r_elbow", "r_hand",
    "l_hip", "l_knee", "l_foot",
    "r_hip", "r_knee", "r_foot",
]


class FisheyeCam:
    def __init__(self, calib_dict):
        self.W = float(calib_dict.get("W_4K", 3840.0))
        self.H = float(calib_dict.get("H_4K", 2160.0))
        self.cx = float(calib_dict["CAM_X"])
        self.cy = float(calib_dict["CAM_Y"])
        self.cz = float(calib_dict["CAM_Z"])
        self.yaw = float(calib_dict["CAM_YAW"])
        self.pitch = float(calib_dict["CAM_PITCH"])
        self.roll = float(calib_dict["CAM_ROLL"])
        self.f = float(calib_dict["FOCAL_4K"])
        self.k1 = float(calib_dict["K1_FE"])
        self.k2 = float(calib_dict["K2_FE"])

        cr, sr = math.cos(self.roll), math.sin(self.roll)
        fx = math.sin(self.yaw) * math.cos(self.pitch)
        fy = math.cos(self.yaw) * math.cos(self.pitch)
        fz = math.sin(self.pitch)
        rx0, ry0, rz0 = math.cos(self.yaw), -math.sin(self.yaw), 0.0
        dx0 = fy * rz0 - fz * ry0
        dy0 = fz * rx0 - fx * rz0
        dz0 = fx * ry0 - fy * rx0
        self.rr = np.array([cr * rx0 + sr * dx0, cr * ry0 + sr * dy0, cr * rz0 + sr * dz0], dtype=np.float64)
        self.rd = np.array([-sr * rx0 + cr * dx0, -sr * ry0 + cr * dy0, -sr * rz0 + cr * dz0], dtype=np.float64)
        self.rf = np.array([fx, fy, fz], dtype=np.float64)
        # Compute horizon v at center u=0.5
        uv_inf = self.project_3d_uv(0.0, 200.0, self.cz)
        self.v_horizon = uv_inf[1] if uv_inf else 0.50

    def project_3d_uv(self, X, Y, Z=0.0):
        vx, vy, vz = X - self.cx, Y - self.cy, Z - self.cz
        xc = vx * self.rr[0] + vy * self.rr[1] + vz * self.rr[2]
        yc = vx * self.rd[0] + vy * self.rd[1] + vz * self.rd[2]
        zc = vx * self.rf[0] + vy * self.rf[1] + vz * self.rf[2]
        if zc <= 0.05:
            return None
        r = math.hypot(xc, yc)
        if r < 1e-8:
            return 0.5, 0.5
        th = math.atan2(r, zc)
        th2 = th * th
        sc = self.f * th * (1.0 + self.k1 * th2 + self.k2 * th2 * th2) / r
        return (self.W * 0.5 + sc * xc) / self.W, (self.H * 0.5 + sc * yc) / self.H

    def unproject_ray(self, u, v):
        dx_px = u * self.W - self.W * 0.5
        dy_px = v * self.H - self.H * 0.5
        rd = math.hypot(dx_px, dy_px)
        if rd < 1e-6:
            return float(self.rf[0]), float(self.rf[1]), float(self.rf[2])
        thd = rd / self.f
        th = min(1.45, thd)
        for _ in range(12):
            th2 = th * th
            f_val = th * (1.0 + self.k1 * th2 + self.k2 * th2 * th2) - thd
            df = 1.0 + 3.0 * self.k1 * th2 + 5.0 * self.k2 * th2 * th2
            th -= f_val / max(1e-6, df)
        th = max(0.0, min(1.52, th))
        st, ct = math.sin(th), math.cos(th)
        xc, yc, zc = st * (dx_px / rd), st * (dy_px / rd), ct
        wx = xc * self.rr[0] + yc * self.rd[0] + zc * self.rf[0]
        wy = xc * self.rr[1] + yc * self.rd[1] + zc * self.rf[1]
        wz = xc * self.rr[2] + yc * self.rd[2] + zc * self.rf[2]
        return float(wx), float(wy), float(wz)

    def img_to_plane_z(self, u, v, plane_z=0.0):
        wx, wy, wz = self.unproject_ray(u, v)
        if wz >= -0.012:
            t = 36.0 / max(0.2, wy)
            return max(-26.0, min(26.0, self.cx + t * wx)), 34.0
        t = (plane_z - self.cz) / wz
        if t <= 0.1 or t > 70.0:
            return 0.0, 34.0
        return self.cx + t * wx, self.cy + t * wy

    def img_to_3d_at_Y(self, u, v, target_Y):
        wx, wy, wz = self.unproject_ray(u, v)
        if wy <= 0.05:
            return 0.0, 1.0
        t = (target_Y - self.cy) / wy
        return self.cx + t * wx, self.cz + t * wz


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


def box_iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def sample_torso_light_dark(frame_bgr, box, kps_xy, kps_conf):
    """
    Lighting-invariant Light (White/Red/Orange = ATT) vs Dark (Black/Navy/Blue = DEF) torso classifier!
    Samples strictly inside torso keypoints [l_shld, r_shld, r_hip, l_hip] (falling back to upper box),
    comparing 30th-percentile torso LAB lightness against local turf lightness below feet!
    Returns (light_ev, dark_ev, red_ev, L_30).
    """
    H, W = frame_bgr.shape[:2]
    bx0, by0, bx1, by1 = [int(v) for v in box]
    pts = [kps_xy[i] for i in (5, 6, 12, 11) if kps_conf[i] >= 0.25]
    if len(pts) >= 3:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        tx0, tx1 = max(0, int(min(xs))), min(W - 1, int(max(xs)))
        ty0, ty1 = max(0, int(min(ys))), min(H - 1, int(max(ys)))
        dx = max(0, int((tx1 - tx0) * 0.18))
        dy = max(0, int((ty1 - ty0) * 0.14))
        tx0, tx1 = tx0 + dx, max(tx0 + dx + 3, tx1 - dx)
        ty0, ty1 = ty0 + dy, max(ty0 + dy + 3, ty1 - dy)
    else:
        bw, bh = bx1 - bx0, by1 - by0
        tx0, tx1 = max(0, bx0 + int(bw * 0.28)), min(W - 1, bx1 - int(bw * 0.28))
        ty0, ty1 = max(0, by0 + int(bh * 0.18)), min(H - 1, by0 + int(bh * 0.44))

    if tx1 - tx0 < 3 or ty1 - ty0 < 3:
        return 0.0, 0.5, 0.0, 100.0
    patch = frame_bgr[ty0:ty1, tx0:tx1]
    if patch.size == 0:
        return 0.0, 0.5, 0.0, 100.0

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    L_ch = lab[:, :, 0].astype(np.float32)

    # Exclude green turf bleed inside thin torsos
    b_ch = patch[:, :, 0].astype(np.int32)
    g_ch = patch[:, :, 1].astype(np.int32)
    r_ch = patch[:, :, 2].astype(np.int32)
    not_grass = ~((g_ch > r_ch + 16) & (g_ch > b_ch + 16))
    if int(np.sum(not_grass)) >= 8:
        L_use = L_ch[not_grass]
        h_use, s_use, v_use = h[not_grass], s[not_grass], v[not_grass]
    else:
        L_use = L_ch.ravel()
        h_use, s_use, v_use = h.ravel(), s.ravel(), v.ravel()

    # Local turf lightness reference below player's feet
    gy0, gy1 = min(H - 2, by1 + 4), min(H, by1 + 26)
    gx0, gx1 = max(0, bx0 - 12), min(W, bx1 + 12)
    grass = frame_bgr[gy0:gy1, gx0:gx1]
    if grass.size:
        g_lab = cv2.cvtColor(grass, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        grass_L = float(np.percentile(g_lab, 40))
    else:
        grass_L = 135.0
    grass_L = max(65.0, min(180.0, grass_L))

    warm = float(np.mean(((h_use <= 20) | (h_use >= 164)) & (s_use >= 82) & (v_use >= 55)))
    L_30 = float(np.percentile(L_use, 35))
    L_50 = float(np.percentile(L_use, 50))
    dL = L_30 - grass_L
    # White/Light jerseys under floodlights have L_50 >= 135 (dL >= -12); Black/Dark jerseys have L_50 <= 95 (dL <= -38)
    wht_rel = max(0.0, min(1.0, (dL + 12.0) / 38.0))
    wht_abs = max(0.0, min(1.0, (L_50 - 112.0) / 42.0))
    wht = 0.5 * wht_rel + 0.5 * wht_abs
    light_ev = max(warm, wht)
    dark_ev = max(0.0, min(1.0, (118.0 - L_50) / 45.0)) * (1.0 - min(1.0, warm * 2.5))
    return light_ev, dark_ev, warm, L_30


def occlusion_proof_player_xy(cam, kps_xy, kps_conf):
    def uv(i):
        return kps_xy[i][0] / cam.W, kps_xy[i][1] / cam.H

    py_scale = None
    if min(kps_conf[5], kps_conf[6], kps_conf[11], kps_conf[12]) >= 0.35:
        sx = 0.5 * (kps_xy[5][0] + kps_xy[6][0])
        sy = 0.5 * (kps_xy[5][1] + kps_xy[6][1])
        hx = 0.5 * (kps_xy[11][0] + kps_xy[12][0])
        hy = 0.5 * (kps_xy[11][1] + kps_xy[12][1])
        torso_px = math.hypot(sx - hx, sy - hy)
        if torso_px > 10.0:
            d_est = (cam.f * 0.54) / torso_px
            py_scale = max(-1.5, min(32.0, d_est + cam.cy))

    if kps_conf[15] >= 0.42 and kps_conf[16] >= 0.42:
        u1, v1 = uv(15); u2, v2 = uv(16)
        px, py = cam.img_to_plane_z(0.5 * (u1 + u2), max(v1, v2) * 0.6 + min(v1, v2) * 0.4, 0.0)
        return px, py, py_scale, "ankles"
    if kps_conf[15] >= 0.42 or kps_conf[16] >= 0.42:
        idx = 15 if kps_conf[15] >= kps_conf[16] else 16
        px, py = cam.img_to_plane_z(*uv(idx), 0.0)
        return px, py, py_scale, "ankle1"
    knees = [i for i in (13, 14) if kps_conf[i] >= 0.40]
    if knees:
        u = sum(uv(i)[0] for i in knees) / len(knees)
        v = sum(uv(i)[1] for i in knees) / len(knees)
        px, py = cam.img_to_plane_z(u, v, 0.46)
        return px, py, py_scale, "knees"
    hips = [i for i in (11, 12) if kps_conf[i] >= 0.35]
    if hips:
        u = sum(uv(i)[0] for i in hips) / len(hips)
        v = sum(uv(i)[1] for i in hips) / len(hips)
        px, py = cam.img_to_plane_z(u, v, 0.92)
        return px, py, py_scale, "hips"
    shlds = [i for i in (5, 6) if kps_conf[i] >= 0.35]
    if shlds:
        u = sum(uv(i)[0] for i in shlds) / len(shlds)
        v = sum(uv(i)[1] for i in shlds) / len(shlds)
        px, py = cam.img_to_plane_z(u, v, 1.42)
        return px, py, py_scale, "shlds"
    return None, None, py_scale, "none"


def mp3d_to_fifa_skeleton(world_lms, z_pelvis_obs):
    def pt(idx):
        lm = world_lms[idx]
        return (float(lm.x), float(-lm.z), float(-lm.y))

    l_hip = pt(23); r_hip = pt(24)
    pel = (0.5 * (l_hip[0] + r_hip[0]), 0.5 * (l_hip[1] + r_hip[1]), 0.5 * (l_hip[2] + r_hip[2]))
    l_shld = pt(11); r_shld = pt(12)
    neck = (0.5 * (l_shld[0] + r_shld[0]), 0.5 * (l_shld[1] + r_shld[1]), 0.5 * (l_shld[2] + r_shld[2]))
    nose = pt(0)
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
    skel = {}
    for k, (x, y, z) in raw.items():
        skel[k] = (x - pel[0], max(-0.85, min(0.85, y - pel[1])), z - pel[2])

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


def yolo_kps_to_skeleton(cam, kps_xy, kps_conf, wx, wy, z_pelvis_obs=None):
    def j_xz(idx):
        if kps_conf[idx] >= 0.25:
            x3, z3 = cam.img_to_3d_at_Y(kps_xy[idx][0] / cam.W, kps_xy[idx][1] / cam.H, wy)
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


def fit_3d_gravity_projectile(cam, pts_fuv, fps):
    f0 = pts_fuv[0][0]
    ts = np.array([(f - f0) / fps for f, _, _ in pts_fuv], dtype=np.float64)
    obs_u = np.array([u for _, u, _ in pts_fuv], dtype=np.float64)
    obs_v = np.array([v for _, _, v in pts_fuv], dtype=np.float64)
    dt_tot = max(0.1, ts[-1])
    lb = np.array([-22.0, -2.0, 0.11, -35.0, -35.0, -25.0])
    ub = np.array([ 22.0, 32.0, 14.0,  35.0,  35.0,  25.0])

    def resid(p):
        X0, Y0, Z0, vx, vy, vz = p
        errs = np.empty(len(ts) * 2, dtype=np.float64)
        for i in range(len(ts)):
            t = ts[i]
            uv = cam.project_3d_uv(X0 + vx * t, Y0 + vy * t, max(0.05, Z0 + vz * t - 0.5 * G_ACC * t * t))
            if uv is None:
                errs[2 * i] = errs[2 * i + 1] = 500.0
            else:
                errs[2 * i] = (uv[0] - obs_u[i]) * cam.W
                errs[2 * i + 1] = (uv[1] - obs_v[i]) * cam.H
        return errs

    best_res = None
    for y_start in (4.0, 10.0, 18.0):
        for y_end in (1.5, 8.0, 16.0):
            xg0, zg0 = cam.img_to_3d_at_Y(obs_u[0], obs_v[0], y_start)
            xg1, zg1 = cam.img_to_3d_at_Y(obs_u[-1], obs_v[-1], y_end)
            p0 = np.clip([
                xg0, y_start, max(0.2, zg0),
                (xg1 - xg0) / dt_tot, (y_end - y_start) / dt_tot,
                (zg1 - zg0 + 0.5 * G_ACC * dt_tot * dt_tot) / dt_tot,
            ], lb + 1e-3, ub - 1e-3)
            res = least_squares(resid, p0, bounds=(lb, ub), max_nfev=100)
            if math.hypot(res.x[3], res.x[4], res.x[5]) > 36.0:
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
        out[f] = (
            max(-22.0, min(22.0, float(X0 + vx * t))),
            max(-2.2, min(32.0, float(Y0 + vy * t))),
            max(0.11, min(14.0, float(Z0 + vz * t - 0.5 * G_ACC * t * t))),
        )
    return out, rmse_4k


def clean_ball_bounce_rays(cam, raw_b):
    """Bounce-ray physics cleaner: turns ground-projection |dY/dt| spikes into smooth true 3D height Z(t)."""
    if not raw_b:
        return {}
    raw_uv = {}
    for f, (x, y, z) in raw_b.items():
        uv = cam.project_3d_uv(x, y, z)
        if uv is not None:
            raw_uv[f] = uv

    fs_all = sorted(raw_uv.keys())
    runs = []
    for f in fs_all:
        if not runs:
            runs.append([f]); continue
        pf = runs[-1][-1]
        if f - pf <= 2 and math.hypot(raw_uv[f][0]-raw_uv[pf][0], raw_uv[f][1]-raw_uv[pf][1]) < 0.08 and math.hypot(raw_b[f][0]-raw_b[pf][0], raw_b[f][1]-raw_b[pf][1]) < 4.5:
            runs[-1].append(f)
        else:
            runs.append([f])

    cleaned = {}
    for run in runs:
        if len(run) < 3:
            continue
        ys = [raw_b[f][1] for f in run]
        dys = [abs(ys[k+1] - ys[k]) / max(1, run[k+1] - run[k]) for k in range(len(run)-1)]
        if max(dys, default=0.0) > 1.10:
            anchors = [0, len(run) - 1]
            for k in range(1, len(run) - 1):
                dl = abs(ys[k]-ys[k-1]) / max(1, run[k]-run[k-1])
                dr = abs(ys[k+1]-ys[k]) / max(1, run[k+1]-run[k])
                if dl < 0.65 and dr < 0.65 and raw_b[run[k]][2] <= 0.25:
                    anchors.append(k)
            anchors = sorted(set(anchors))
            y_interp = [0.0] * len(run)
            for ai in range(len(anchors) - 1):
                k0, k1 = anchors[ai], anchors[ai + 1]
                f0, f1 = run[k0], run[k1]
                for k in range(k0, k1 + 1):
                    w = (run[k] - f0) / max(1, f1 - f0)
                    y_interp[k] = ys[k0] + (ys[k1] - ys[k0]) * w
            for k, f in enumerate(run):
                bu, bv = raw_uv[f]
                bx, bz = cam.img_to_3d_at_Y(bu, bv, y_interp[k])
                cleaned[f] = (max(-22.0, min(22.0, bx)), max(-2.2, min(32.0, y_interp[k])), max(0.11, min(10.0, bz)))
        else:
            for f in run:
                cleaned[f] = raw_b[f]
    return cleaned


def is_warm_cleat_patch(frame_bgr, gx0, gy0, gx1, gy1):
    """Reject neon-pink/red/orange/yellow cleats & socks mistaken for a white match ball."""
    H, W = frame_bgr.shape[:2]
    bw, bh = gx1 - gx0, gy1 - gy0
    px, py = max(1, int(bw * 0.16)), max(1, int(bh * 0.16))
    patch = frame_bgr[max(0, int(gy0) + py):min(H, int(gy1) - py),
                      max(0, int(gx0) + px):min(W, int(gx1) - px)]
    if patch.size < 9:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    warm = float(np.mean(((hsv[:, :, 0] <= 38) | (hsv[:, :, 0] >= 150)) & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 100)))
    return warm >= 0.22


def process_clip(clip_mp4, out_json, cam, pose_model, det_model, device, verify_out=None, clip_label="", skip_mp=False, kp_cache_npz=None, att_kit="light"):
    t0 = time.time()
    landmarker = None
    if not skip_mp:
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

    # 6 zoomed far-box tiles + 2 close wing tiles + 2 close goal-mouth tiles (zero left/right wing blind spots!)
    POSE_TILES = [
        (0,    940,  760, 560),
        (640,  940,  760, 560),
        (1280, 940,  760, 560),
        (1920, 940,  760, 560),
        (2560, 940,  760, 560),
        (3080, 940,  760, 560),
        (140,  820, 1080, 760),  # Close left-wing / near-post closeup (1v1 sweeps & cutbacks!)
        (980,  740, 1080, 880),  # Left/center goal-mouth GK closeup
        (1780, 740, 1080, 880),  # Center/right goal-mouth GK closeup
        (2620, 820, 1080, 760),  # Close right-wing / near-post closeup
    ]
    BALL_TILES = [
        (80,   520, 1060, 1060),
        (980,  520, 1040, 1060),
        (1840, 520, 1040, 1060),
        (2700, 520, 1060, 1060),
    ]

    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Run horizon tiles every 2nd frame + close GK tiles every frame
        active_tiles = POSE_TILES if (fidx % 2 == 0) else POSE_TILES[6:]
        p_crops = [frame[y0:y0+ch, x0:x0+cw] for (x0, y0, cw, ch) in active_tiles]
        p_res = pose_model.predict(p_crops, imgsz=768, conf=0.22, device=device, verbose=False)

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
                # Drop truncated boxes right against internal tile edges
                if x0 > 0 and bx0 < 5: continue
                if x0 + cw < cam.W - 5 and bx1 > cw - 5: continue
                gx0, gy0, gx1, gy1 = float(bx0 + x0), float(by0 + y0), float(bx1 + x0), float(by1 + y0)
                u_c = 0.5 * (gx0 + gx1) / cam.W
                v_bot = gy1 / cam.H
                # Strict mask: exclude elevated spectator stands & far-left building above turf horizon (v_bot < 0.490)
                if (u_c > 0.72 and v_bot < 0.510) or (u_c < 0.20 and v_bot < 0.490):
                    continue
                if v_bot > 0.88:
                    continue
                kp_global = kxy[bi].copy()
                kp_global[:, 0] += x0
                kp_global[:, 1] += y0
                kp_c = kcf[bi]
                cx, cy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
                box_g = (gx0, gy0, gx1, gy1)
                dup = False
                for ex in raw_people:
                    if box_iou(box_g, ex["box"]) > 0.25 or math.hypot(cx - ex["cx"], cy - ex["cy"]) < 42.0:
                        if confs[bi] > ex["conf"]:
                            ex.update({"cx": cx, "cy": cy, "conf": float(confs[bi]),
                                       "box": box_g, "kxy": kp_global, "kcf": kp_c})
                        dup = True
                        break
                if not dup:
                    raw_people.append({
                        "cx": cx, "cy": cy, "conf": float(confs[bi]),
                        "box": box_g, "kxy": kp_global, "kcf": kp_c,
                    })

        # Compute torso Light/Dark evidence & occlusion-proof 3D (X, Y)
        enriched = []
        for idx_p, p in enumerate(raw_people):
            px, py, py_scale, mode = occlusion_proof_player_xy(cam, p["kxy"], p["kcf"])
            if px is None:
                continue
            light_ev, dark_ev, red_ev, L30 = sample_torso_light_dark(frame, p["box"], p["kxy"], p["kcf"])
            iso = not any(j != idx_p and box_iou(p["box"], raw_people[j]["box"]) > 0.08 for j in range(len(raw_people)))
            p.update({"px": px, "py": py, "py_scale": py_scale, "dmode": mode,
                      "light": light_ev, "dark": dark_ev, "red": red_ev, "L30": L30, "iso": iso})
            enriched.append(p)
        frames_people.append(enriched)

        # Batched YOLO11s sports-ball (32) + far-sweeper person (0) backup on 4 overlapping 4K tiles
        b_crops = [frame[y0:y0+ch, x0:x0+cw] for (x0, y0, cw, ch) in BALL_TILES]
        b_res = det_model.predict(b_crops, imgsz=768, conf=0.16, classes=[0, 32], device=device, verbose=False)
        b_dets = []
        for (x0, y0, cw, ch), r in zip(BALL_TILES, b_res):
            if r.boxes is None:
                continue
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            for bi in range(len(boxes)):
                bx0, by0, bx1, by1 = boxes[bi]
                bw, bh = bx1 - bx0, by1 - by0
                if clss[bi] == 32:
                    if bw > 88 or bh > 88 or bw < 4 or bh < 4:
                        continue
                    gx0_b, gy0_b, gx1_b, gy1_b = x0 + bx0, y0 + by0, x0 + bx1, y0 + by1
                    if is_warm_cleat_patch(frame, gx0_b, gy0_b, gx1_b, gy1_b):
                        continue  # reject neon-pink/red/orange/yellow cleats & socks!
                    bu = (x0 + 0.5 * (bx0 + bx1)) / cam.W
                    bv = (y0 + 0.5 * (by0 + by1)) / cam.H
                    if (bu > 0.72 and bv < 0.510) or (bu < 0.20 and bv < 0.490):
                        continue
                    if not any(math.hypot(bu - ou, bv - ov) < 0.008 for ou, ov, _ in b_dets):
                        b_dets.append((bu, bv, float(confs[bi])))
                elif clss[bi] == 0 and confs[bi] >= 0.20:
                    gx0, gy0, gx1, gy1 = float(bx0 + x0), float(by0 + y0), float(bx1 + x0), float(by1 + y0)
                    u_c = 0.5 * (gx0 + gx1) / cam.W
                    v_bot = gy1 / cam.H
                    if (u_c > 0.72 and v_bot < 0.510) or (u_c < 0.20 and v_bot < 0.490) or v_bot > 0.88 or v_bot < 0.490:
                        continue
                    box_g = (gx0, gy0, gx1, gy1)
                    # Add ONLY if not already detected by pose model on this frame
                    if not any(box_iou(box_g, ex["box"]) > 0.20 for ex in enriched):
                        px, py = cam.img_to_plane_z(u_c, v_bot, 0.0)
                        kxy_z = np.zeros((17, 2), dtype=np.float32)
                        kcf_z = np.zeros((17,), dtype=np.float32)
                        light_ev, dark_ev, red_ev, L30 = sample_torso_light_dark(frame, box_g, kxy_z, kcf_z)
                        enriched.append({
                            "cx": 0.5*(gx0+gx1), "cy": 0.5*(gy0+gy1), "conf": float(confs[bi]),
                            "box": box_g, "kxy": kxy_z, "kcf": kcf_z,
                            "px": px, "py": py, "py_scale": None, "dmode": "det_box",
                            "light": light_ev, "dark": dark_ev, "red": red_ev, "L30": L30, "iso": True,
                        })
        frames_ball_yolo.append(b_dets)
        fidx += 1

    cap.release()
    N = len(frames_people)

    # 3. SCALE-FUSED JUMP-PROOF GK TRACKING (expanded envelope for wide sweeper runs!)
    gk_det = [None] * N
    prev_xy = None
    for i in range(N):
        best_p, best_sc = None, -1e9
        for p in frames_people[i]:
            # GK wears black long-sleeve top -> reject bright white/red jerseys!
            if p["light"] > 0.45:
                continue
            px, py = p["px"], p["py"]
            eff_py = p["py_scale"] if (p["py_scale"] is not None and py - p["py_scale"] > 1.8) else py
            if not (-32.0 <= px <= 32.0 and -1.8 <= eff_py <= 30.0):
                continue
            gx0, gy0, gx1, gy1 = p["box"]
            span = max((gy1 - gy0) / cam.H, (gx1 - gx0) / cam.W * 0.85)
            if prev_xy is None:
                # Start nearest to goal center / lowest Y (capped so far sweeper starts at Y=25m still lock!)
                d_pen = min(8.0, math.hypot(px * 0.50, max(0.0, eff_py - 2.5)) * 0.35)
            else:
                d = math.hypot(px - prev_xy[0], eff_py - prev_xy[1])
                if d > (6.0 if p["dark"] >= 0.35 else 3.5):
                    continue
                d_pen = d * 1.4
            sc = p["dark"] * 12.0 - p["light"] * 8.0 + span * 38.0 - min(10.0, eff_py * 0.32) - d_pen
            if sc > best_sc:
                best_sc = sc
                best_p = (p, px, eff_py)
        if best_p is not None and best_sc > -10.0:
            gk_det[i] = best_p[0]
            prev_xy = (best_p[1], best_p[2])

    valid_gk = [i for i in range(N) if gk_det[i] is not None]
    gk_X, gk_Y = [0.0] * N, [2.5] * N
    raw_gk_X, raw_gk_Y = {}, {}
    last_ground_Y = None
    for i in valid_gk:
        p = gk_det[i]
        py_gnd, py_sc = p["py"], p["py_scale"]
        if py_sc is not None and (py_gnd - py_sc) > 1.6:
            use_y = (0.65 * last_ground_Y + 0.35 * py_sc) if last_ground_Y is not None else py_sc
        elif last_ground_Y is not None and (py_gnd - last_ground_Y) > 1.4 and py_sc is not None and abs(py_sc - last_ground_Y) < 1.5:
            use_y = 0.75 * last_ground_Y + 0.25 * py_sc
        else:
            use_y = py_gnd if py_sc is None else (0.78 * py_gnd + 0.22 * py_sc)
            last_ground_Y = use_y if last_ground_Y is None else (0.7 * last_ground_Y + 0.3 * use_y)
        kxy, kcf = p["kxy"], p["kcf"]
        if kcf[11] >= 0.3 and kcf[12] >= 0.3:
            pu = 0.5 * (kxy[11][0] + kxy[12][0]) / cam.W
            pv = 0.5 * (kxy[11][1] + kxy[12][1]) / cam.H
            use_x, _ = cam.img_to_3d_at_Y(pu, pv, use_y)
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

    # 4. PASS 2: MediaPipe PoseLandmarker Heavy (skipped when --skip-mp feeds directly into 2D-IK solver!)
    skel_frames = [None] * N
    mp3d_hits = 0
    mid_idx = N // 2
    if skip_mp:
        for i in range(N):
            p = gk_det[i]
            if p is None:
                continue
            kxy, kcf = p["kxy"], p["kcf"]
            z_pel_obs = None
            if kcf[11] >= 0.30 and kcf[12] >= 0.30:
                pu = 0.5 * (kxy[11][0] + kxy[12][0]) / cam.W
                pv = 0.5 * (kxy[11][1] + kxy[12][1]) / cam.H
                _, z_pel_obs = cam.img_to_3d_at_Y(pu, pv, gk_Y[i])
            skel_frames[i] = yolo_kps_to_skeleton(cam, kxy, kcf, gk_X[i], gk_Y[i], z_pel_obs)
    else:
        cap = cv2.VideoCapture(clip_mp4)
        for i in range(N):
            ok, frame = cap.read()
            if not ok:
                break
            p = gk_det[i]
            if p is None:
                continue
            kxy, kcf = p["kxy"], p["kcf"]
            z_pel_obs = None
            if kcf[11] >= 0.30 and kcf[12] >= 0.30:
                pu = 0.5 * (kxy[11][0] + kxy[12][0]) / cam.W
                pv = 0.5 * (kxy[11][1] + kxy[12][1]) / cam.H
                _, z_pel_obs = cam.img_to_3d_at_Y(pu, pv, gk_Y[i])

            gx0, gy0, gx1, gy1 = p["box"]
            cx, cy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
            side = max(420.0, max(gx1 - gx0, gy1 - gy0) * 1.75)
            x0 = max(0, int(cx - side * 0.5))
            y0 = max(0, int(cy - side * 0.5))
            x1 = min(int(cam.W), int(x0 + side))
            y1 = min(int(cam.H), int(y0 + side))
            crop_rgb = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop_rgb))
            mp_res = landmarker.detect(mp_img)

            if mp_res.pose_world_landmarks and len(mp_res.pose_world_landmarks) > 0:
                wl = mp_res.pose_world_landmarks[0]
                mp_sk = mp3d_to_fifa_skeleton(wl, z_pel_obs)
                use_yolo_dive = False
                if min(kcf[5], kcf[6], kcf[11], kcf[12]) >= 0.35:
                    sx2, sy2 = 0.5*(kxy[5][0]+kxy[6][0]), 0.5*(kxy[5][1]+kxy[6][1])
                    hx2, hy2 = 0.5*(kxy[11][0]+kxy[12][0]), 0.5*(kxy[11][1]+kxy[12][1])
                    ang_2d = math.atan2(sx2 - hx2, hy2 - sy2)
                    ang_mp = math.atan2(mp_sk["neck"][0] - mp_sk["pelvis"][0], mp_sk["neck"][2] - mp_sk["pelvis"][2])
                    if abs(math.degrees(ang_2d)) > 36.0 and abs(math.degrees(ang_2d - ang_mp)) > 24.0:
                        use_yolo_dive = True
                if use_yolo_dive:
                    ysk = yolo_kps_to_skeleton(cam, kxy, kcf, gk_X[i], gk_Y[i], z_pel_obs)
                    skel_frames[i] = {jn: (ysk[jn][0], mp_sk[jn][1] * 0.6, ysk[jn][2]) for jn in JOINTS}
                else:
                    skel_frames[i] = mp_sk
                mp3d_hits += 1
            else:
                skel_frames[i] = yolo_kps_to_skeleton(cam, kxy, kcf, gk_X[i], gk_Y[i], z_pel_obs)
        cap.release()
        landmarker.close()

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

    # 5. HIGH-CONFIDENCE MULTI-PLAYER TRACKING (conf>=0.34, mean>=0.42, Light vs Dark, GK self-excluded!)
    tracks = []
    next_tid = 1
    for i in range(N):
        gk_p = gk_det[i]
        gk_box = gk_p["box"] if gk_p is not None else None
        dets = []
        for p in frames_people[i]:
            if p is gk_p or p["conf"] < 0.30:
                continue
            px, py = p["px"], p["py"]
            if not (-24.0 <= px <= 24.0 and -1.0 <= py <= 32.0):
                continue
            d_gk = math.hypot(px - gk_X[i], py - gk_Y[i])
            # Only reject true GK self-duplicates (never delete a 1v1 striker dribbling 0.7-2.0m past the GK!)
            if gk_box is not None and (box_iou(p["box"], gk_box) > 0.50 or
               (gk_box[0] <= p["cx"] <= gk_box[2] and gk_box[1] <= p["cy"] <= gk_box[3] and d_gk < 0.85)):
                continue
            if d_gk < 0.60:
                continue
            dets.append(p)

        pairs = []
        for di, p in enumerate(dets):
            det_light = (p["light"] >= 0.30 and p["light"] > p["dark"] * 1.1)
            det_dark = (p["dark"] >= 0.45 and p["light"] < 0.15)
            for ti, tk in enumerate(tracks):
                dt = i - tk["last_f"]
                if dt <= 0 or dt > 30:
                    continue
                pred_x = tk["x"] + tk["vx"] * min(dt, 10)
                pred_y = tk["y"] + tk["vy"] * min(dt, 10)
                d = math.hypot(p["px"] - pred_x, p["py"] - pred_y)
                pen = 0.0
                if tk["w_sum"] >= 8.0 and (det_light or det_dark):
                    tl = tk["light_sum"] / tk["w_sum"]
                    td = tk["dark_sum"] / tk["w_sum"]
                    tk_light = (tl >= 0.25 and tl > td * 0.95)
                    tk_dark = (td >= 0.35 and tl < 0.18)
                    if (tk_light and det_dark) or (tk_dark and det_light):
                        pen = 4.0
                if d + pen < 1.8 + 0.14 * min(dt, 18):
                    pairs.append((d + pen, di, ti))
        pairs.sort(key=lambda x: x[0])

        used_d, used_t = set(), set()
        for d, di, ti in pairs:
            if di in used_d or ti in used_t:
                continue
            p = dets[di]; tk = tracks[ti]
            dt = max(1, i - tk["last_f"])
            nvx, nvy = (p["px"] - tk["x"]) / dt, (p["py"] - tk["y"]) / dt
            spd = math.hypot(nvx, nvy)
            if spd > 0.32:
                nvx *= 0.32 / spd; nvy *= 0.32 / spd
            tk["vx"] = tk["vx"] * 0.65 + nvx * 0.35
            tk["vy"] = tk["vy"] * 0.65 + nvy * 0.35
            tk["x"] = tk["x"] * 0.30 + p["px"] * 0.70
            tk["y"] = tk["y"] * 0.30 + p["py"] * 0.70
            tk["last_f"] = i
            tk["pts"].append((i, tk["x"], tk["y"]))
            wc = 4.0 if p["iso"] else 0.25
            tk["light_sum"] += p["light"] * wc
            tk["dark_sum"] += p["dark"] * wc
            tk["w_sum"] += wc
            tk["conf_sum"] += p["conf"]
            if math.hypot(p["px"] - gk_X[i], p["py"] - gk_Y[i]) < 0.95:
                tk["near_gk"] += 1
            used_d.add(di); used_t.add(ti)

        for di, p in enumerate(dets):
            if di in used_d:
                continue
            wc = 4.0 if p["iso"] else 0.25
            tracks.append({
                "id": next_tid, "x": p["px"], "y": p["py"], "vx": 0.0, "vy": 0.0,
                "last_f": i, "pts": [(i, p["px"], p["py"])],
                "light_sum": p["light"] * wc, "dark_sum": p["dark"] * wc, "w_sum": wc,
                "conf_sum": p["conf"],
                "near_gk": 1 if math.hypot(p["px"] - gk_X[i], p["py"] - gk_Y[i]) < 0.95 else 0,
            })
            next_tid += 1

    # Merge fragmented tracklets of the SAME kit tone (Light vs Dark)
    def _kit_hint(tk_obj):
        if tk_obj["w_sum"] < 2.0:
            return 0
        la = tk_obj["light_sum"] / tk_obj["w_sum"]
        da = tk_obj["dark_sum"] / tk_obj["w_sum"]
        if la >= 0.25 and la > da * 0.95:
            return 1
        if da >= 0.35 and la < 0.18:
            return 2
        return 0

    tracks.sort(key=lambda tk: tk["pts"][0][0])
    merged = []
    for tk in tracks:
        if len(tk["pts"]) < 3:
            continue
        f0, x0, y0 = tk["pts"][0]
        k_tk = _kit_hint(tk)
        best_m, best_d = None, 3.0
        for m in merged:
            k_m = _kit_hint(m)
            if k_tk != 0 and k_m != 0 and k_tk != k_m:
                continue
            fe, xe, ye = m["pts"][-1]
            gap = f0 - fe
            if 1 <= gap <= 40:
                d = math.hypot(x0 - xe, y0 - ye)
                if d < best_d and d <= 0.20 * gap + 1.4:
                    best_d, best_m = d, m
        if best_m is not None:
            best_m["pts"].extend(tk["pts"])
            best_m["light_sum"] += tk["light_sum"]
            best_m["dark_sum"] += tk["dark_sum"]
            best_m["w_sum"] += tk["w_sum"]
            best_m["conf_sum"] += tk["conf_sum"]
            best_m["near_gk"] += tk["near_gk"]
        else:
            merged.append(tk)

    # Filter ghosts & assign Light (1 ATT) vs Dark (2 DEF)
    good_tracks = []
    for tk in merged:
        if len(tk["pts"]) < 10:
            continue
        if tk["conf_sum"] / len(tk["pts"]) < 0.42:
            continue
        l_avg = tk["light_sum"] / max(1e-5, tk["w_sum"])
        d_avg = tk["dark_sum"] / max(1e-5, tk["w_sum"])
        is_light = (l_avg >= 0.22 and l_avg > d_avg * 0.85)
        if att_kit == "dark":
            team = 2 if is_light else 1
        else:
            team = 1 if is_light else 2
        if (not is_light) and tk["near_gk"] / len(tk["pts"]) > 0.72:
            continue
        tk["team"] = team
        good_tracks.append(tk)

    # Deduplicate overlapping same-team tracks + strict <=10 outfield per team
    good_tracks.sort(key=lambda tk: -len(tk["pts"]))
    deduped = []
    for tk in good_tracks:
        by_f = {f: (x, y) for f, x, y in tk["pts"]}
        absorbed = False
        for keep in deduped:
            if keep["team"] != tk["team"]:
                continue
            km = keep["_by_f"]
            common = [f for f in by_f if f in km]
            if len(common) >= 8:
                close_n = sum(1 for f in common if math.hypot(by_f[f][0]-km[f][0], by_f[f][1]-km[f][1]) < 1.6)
                if close_n / len(common) > 0.55:
                    absorbed = True
                    break
        if not absorbed:
            tk["_by_f"] = by_f
            deduped.append(tk)

    t1 = sorted([tk for tk in deduped if tk["team"] == 1], key=lambda tk: (-len(tk["pts"]), min(p[2] for p in tk["pts"])))[:10]
    t2 = sorted([tk for tk in deduped if tk["team"] == 2], key=lambda tk: (-len(tk["pts"]), min(p[2] for p in tk["pts"])))[:10]
    good_tracks = t1 + t2

    frame_players = [[] for _ in range(N)]
    for tk in good_tracks:
        by_f = dict(tk["_by_f"])
        fs = sorted(by_f.keys())
        for k in range(len(fs) - 1):
            a, b = fs[k], fs[k + 1]
            if 1 < b - a <= 45:
                xa, ya = by_f[a]; xb, yb = by_f[b]
                if math.hypot(xb - xa, yb - ya) / ((b - a) / max(1.0, float(fps))) <= 9.5:
                    for f in range(a + 1, b):
                        u = (f - a) / (b - a)
                        by_f[f] = (xa + (xb - xa) * u, ya + (yb - ya) * u)
        fs_all = sorted(by_f.keys())
        xs = smooth_1d([by_f[f][0] for f in fs_all], rad=3)
        ys = smooth_1d([by_f[f][1] for f in fs_all], rad=3)
        for idx, f in enumerate(fs_all):
            frame_players[f].append([tk["id"], tk["team"], round(xs[idx], 2), round(ys[idx], 2)])

    # 6. BALL TRACKING (YOLO11s multi-tile + 3D gravity projectile + bounce-ray cleaner!)
    b_tracks = []
    for f in range(N):
        used_t = set()
        for bu, bv, bconf in sorted(frames_ball_yolo[f], key=lambda x: -x[2]):
            if bv >= cam.v_horizon + 0.002:
                bx, by = cam.img_to_plane_z(bu, bv, 0.11)
                if not (-24.0 <= bx <= 24.0 and -2.2 <= by <= 30.0):
                    continue
            elif not (0.14 <= bu <= 0.86 and 0.15 <= bv <= cam.v_horizon + 0.002):
                continue
            best_t, best_err = None, 0.055
            for tid, tk in enumerate(b_tracks):
                if tid in used_t:
                    continue
                dt = f - tk["last_f"]
                max_gap = 10 if len(tk["pts"]) >= 2 else 5
                if dt <= 0 or dt > max_gap:
                    continue
                _, lu, lv, _ = tk["pts"][-1]
                pu, pv = lu + tk["vu"] * dt, lv + tk["vv"] * dt
                err = math.hypot(bu - pu, bv - pv)
                gate = (0.020 * dt + 0.012) if len(tk["pts"]) >= 3 else (0.040 * dt)
                if err < gate and err < best_err:
                    best_err, best_t = err, tid
            if best_t is not None:
                tk = b_tracks[best_t]
                lf, lu, lv, _ = tk["pts"][-1]
                dt = f - lf
                nvu, nvv = (bu - lu) / dt, (bv - lv) / dt
                tk["vu"] = nvu if len(tk["pts"]) == 1 else tk["vu"] * 0.45 + nvu * 0.55
                tk["vv"] = nvv if len(tk["pts"]) == 1 else tk["vv"] * 0.45 + nvv * 0.55
                tk["pts"].append((f, bu, bv, bconf))
                tk["last_f"] = f
                used_t.add(best_t)
            else:
                b_tracks.append({"pts": [(f, bu, bv, bconf)], "vu": 0.0, "vv": 0.0, "last_f": f})

    valid_segs = []
    for tk in b_tracks:
        pts = tk["pts"]
        if len(pts) < 3:
            continue
        confs = [w for _, _, _, w in pts]
        net_disp = math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])
        path_len = sum(math.hypot(pts[k+1][1]-pts[k][1], pts[k+1][2]-pts[k][2]) for k in range(len(pts)-1))
        if net_disp < 0.020 and path_len < 0.035 and (len(pts) < 5 or sum(confs)/len(confs) < 0.42):
            continue
        score = len(pts) * 4.0 + max(confs) * 18.0 + net_disp * 65.0
        valid_segs.append((score, pts[0][0], pts[-1][0], pts))
    valid_segs.sort(key=lambda x: -x[0])

    occupied = [False] * N
    real_ball = {}
    accepted_seg_bounds = []  # (f0, x0, y0, f1, x1, y1) for physical cross-segment teleportation guard
    aerial_fits = 0
    kept_segs = 0
    for score, f0, f1, pts in valid_segs:
        if any(occupied[f] for f in range(f0, f1 + 1)):
            continue
        # Estimate ground endpoints of candidate segment to reject teleporting cleat/sock islands!
        sx0, sy0 = cam.img_to_plane_z(pts[0][1], max(cam.v_horizon + 0.005, pts[0][2]), 0.11)
        sx1, sy1 = cam.img_to_plane_z(pts[-1][1], max(cam.v_horizon + 0.005, pts[-1][2]), 0.11)
        teleport_outlier = False
        for af0, ax0, ay0, af1, ax1, ay1 in accepted_seg_bounds:
            if f0 > af1:
                dt_s = max(0.1, (f0 - af1) / fps)
                jump_d = math.hypot(sx0 - ax1, sy0 - ay1)
            elif af0 > f1:
                dt_s = max(0.1, (af0 - f1) / fps)
                jump_d = math.hypot(ax0 - sx1, ay0 - sy1)
            else:
                continue
            if dt_s <= 1.8 and jump_d >= 7.5 and (jump_d / dt_s) > 22.0:
                d_gk_seg = min(math.hypot(sx0 - gk_X[f0], sy0 - gk_Y[f0]), math.hypot(sx1 - gk_X[f1], sy1 - gk_Y[f1]))
                if d_gk_seg > 5.0:
                    teleport_outlier = True
                    break
        if teleport_outlier:
            continue
        for f in range(f0, f1 + 1):
            occupied[f] = True
        accepted_seg_bounds.append((f0, sx0, sy0, f1, sx1, sy1))
        min_v = min(v for _, _, v, _ in pts)
        max_v = max(v for _, _, v, _ in pts)
        is_aerial = (min_v < cam.v_horizon - 0.006) or ((max_v - min_v) > 0.085 and len(pts) >= 7)
        used_grav = False
        if is_aerial and len(pts) >= 6:
            traj, rmse_4k = fit_3d_gravity_projectile(cam, [(f, u, v) for f, u, v, _ in pts], fps)
            if traj is not None and rmse_4k < 42.0:
                real_ball.update(traj)
                aerial_fits += 1
                used_grav = True
        if not used_grav:
            seg_uv = {}
            for k in range(len(pts)):
                seg_uv[pts[k][0]] = (pts[k][1], pts[k][2])
                if k + 1 < len(pts):
                    fa, ua, va, _ = pts[k]; fb, ub, vb, _ = pts[k + 1]
                    if 1 < fb - fa <= 8:
                        for fi in range(fa + 1, fb):
                            w = (fi - fa) / (fb - fa)
                            seg_uv[fi] = (ua + (ub - ua) * w, va + (vb - va) * w)
            fs = sorted(seg_uv.keys())
            raw_xyz = []
            for f in fs:
                bu, bv = seg_uv[f]
                if bv < cam.v_horizon + 0.002:
                    by = max(1.0, min(18.0, gk_Y[f] + 3.0))
                    bx, bz = cam.img_to_3d_at_Y(bu, bv, by)
                    bz = max(0.22, min(6.5, bz))
                else:
                    bx, by = cam.img_to_plane_z(bu, bv, 0.11)
                    bz = 0.11
                raw_xyz.append((max(-22.0, min(22.0, bx)), max(-2.2, min(30.0, by)), bz))
            xs = smooth_1d([p[0] for p in raw_xyz], rad=1) if len(fs) >= 3 else [p[0] for p in raw_xyz]
            ys = smooth_1d([p[1] for p in raw_xyz], rad=1) if len(fs) >= 3 else [p[1] for p in raw_xyz]
            zs = smooth_1d([p[2] for p in raw_xyz], rad=1) if len(fs) >= 3 else [p[2] for p in raw_xyz]
            for idx, f in enumerate(fs):
                real_ball[f] = (xs[idx], ys[idx], zs[idx])
        kept_segs += 1
        if kept_segs >= 6:
            break

    # Apply bounce-ray physics cleaner
    real_ball = clean_ball_bounce_rays(cam, real_ball)

    # Emit JSON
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
        "rigid_biomechanics": True,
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
    if not skip_mp:
        enforce_human_biomechanics(out_frames, fps=float(fps))
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(result, f, separators=(",", ":"))

    # Cache 4K GK 2D keypoints for instant reuse in gk_ik_3d_solver.py (skips 2nd 4K video decode + YOLO pass!)
    if kp_cache_npz:
        os.makedirs(os.path.dirname(os.path.abspath(kp_cache_npz)), exist_ok=True)
        xy_arr = np.zeros((N, 17, 2), dtype=np.float32)
        cf_arr = np.zeros((N, 17), dtype=np.float32)
        bx_arr = np.zeros((N, 4), dtype=np.float32)
        val_arr = np.zeros((N,), dtype=np.bool_)
        for i in range(N):
            p = gk_det[i]
            if p is not None and p.get("kxy") is not None:
                xy_arr[i] = p["kxy"][:17]
                cf_arr[i] = p["kcf"][:17]
                bx_arr[i] = p["box"][:4]
                val_arr[i] = True
        np.savez_compressed(kp_cache_npz, kps_xy=xy_arr, kps_cf=cf_arr, boxes=bx_arr, valid=val_arr)

    # Render verification overlay frame (choose peak frame with ball near GK or mid-clip!)
    v_frame_out = None
    if verify_out is not None:
        # Pick frame closest to middle where ball is detected (if any), else mid_idx
        best_f = mid_idx
        if real_ball:
            best_f = min(real_ball.keys(), key=lambda f: abs(f - int(N * 0.48)))
        cap2 = cv2.VideoCapture(clip_mp4)
        cap2.set(cv2.CAP_PROP_POS_FRAMES, best_f)
        ok, vis = cap2.read()
        cap2.release()
        if ok:
            # Draw projected GK 3D skeleton (yellow)
            sk = skel_frames[best_f]
            gx, gy = gk_X[best_f], gk_Y[best_f]
            BONES = [
                ("pelvis","neck"),("neck","head"),
                ("neck","l_shld"),("l_shld","l_elbow"),("l_elbow","l_hand"),
                ("neck","r_shld"),("r_shld","r_elbow"),("r_elbow","r_hand"),
                ("pelvis","l_hip"),("l_hip","l_knee"),("l_knee","l_foot"),
                ("pelvis","r_hip"),("r_hip","r_knee"),("r_knee","r_foot"),
            ]
            j_px = {}
            for jn in JOINTS:
                uv = cam.project_3d_uv(gx + sk[jn][0], gy + sk[jn][1], sk[jn][2])
                if uv:
                    j_px[jn] = (int(uv[0] * cam.W), int(uv[1] * cam.H))
            for a, b in BONES:
                if a in j_px and b in j_px:
                    cv2.line(vis, j_px[a], j_px[b], (0, 255, 255), 5, cv2.LINE_AA)
            for pt in j_px.values():
                cv2.circle(vis, pt, 6, (0, 200, 255), -1)

            # Draw projected field players (Orange=ATT team 1, Cyan/Blue=DEF team 2)
            for pid, tm, px, py in frame_players[best_f]:
                uv_f = cam.project_3d_uv(px, py, 0.0)
                uv_h = cam.project_3d_uv(px, py, 1.75)
                if uv_f and uv_h:
                    fx_p, fy_p = int(uv_f[0]*cam.W), int(uv_f[1]*cam.H)
                    hx_p, hy_p = int(uv_h[0]*cam.W), int(uv_h[1]*cam.H)
                    col = (0, 140, 255) if tm == 1 else (255, 160, 40)
                    bw = max(16, int((fy_p - hy_p) * 0.25))
                    cv2.rectangle(vis, (fx_p - bw, hy_p), (fx_p + bw, fy_p), col, 4)
                    cv2.putText(vis, f"{'A' if tm==1 else 'D'}{pid}", (fx_p - bw, max(20, hy_p - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)

            # Draw projected ball (bright green ring)
            bpt = real_ball.get(best_f)
            if bpt:
                uv_b = cam.project_3d_uv(bpt[0], bpt[1], bpt[2])
                if uv_b:
                    cv2.circle(vis, (int(uv_b[0]*cam.W), int(uv_b[1]*cam.H)), 22, (0, 255, 0), 5)

            # Crop to goal+box (2560x1440 centered at 640,560 -> scale 960x540)
            crop = cv2.resize(vis[560:2000, 640:3200], (960, 540))
            n_att = sum(1 for tk in good_tracks if tk["team"] == 1)
            n_def = sum(1 for tk in good_tracks if tk["team"] == 2)
            cv2.rectangle(crop, (0, 0), (960, 42), (0, 0, 0), -1)
            cv2.putText(crop, f"{clip_label} f={best_f}/{N} | GK={len(valid_gk)}/{N} (MP3D={mp3d_hits}) | ATT={n_att} DEF={n_def} | Ball={len(real_ball)}f",
                        (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
            v_frame_out = crop

    print(f"DONE {os.path.basename(clip_mp4)} in {time.time()-t0:.1f}s | GK={len(valid_gk)}/{N} (MP3D={mp3d_hits}) | ATT={len(t1)} DEF={len(t2)} | Ball={len(real_ball)}/{N} ({kept_segs}s, {aerial_fits}g)")
    return v_frame_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--highlights", required=True)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--verify-sheet", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-mp", action="store_true",
                    help="Skip CPU MediaPipe Heavy pass when feeding directly into gk_ik_3d_solver.py")
    ap.add_argument("--kp-cache-dir", default="",
                    help="Optional directory to cache 4K GK 2D keypoints (.npz) for fast reuse in gk_ik_3d_solver.py")
    ap.add_argument("--att-kit", choices=["light", "dark"], default="light",
                    help="Which jersey lightness corresponds to Attackers/Opponents (team=1): 'light' (default) or 'dark'")
    args = ap.parse_args()

    cam = FisheyeCam(json.load(open(args.calib)))
    raw_hl = json.load(open(args.highlights))
    hl = raw_hl["highlights"] if isinstance(raw_hl, dict) else raw_hl
    only_ids = set(int(x) for x in args.only.split(",") if x.strip()) if args.only else None
    device = select_torch_device()
    print(f"Tier 2 v3 Single-Cam 3D MoCap on {device} | skip_mp={args.skip_mp} | Calib RMSE={json.load(open(args.calib)).get('rmse_4k_px')}px | {len(hl)} clips")
    pose_model = YOLO(resolve_model_path("yolo11m-pose.pt"))
    det_model = YOLO(resolve_model_path("yolo11s.pt"))

    v_tiles = []
    for h in hl:
        if only_ids and h["id"] not in only_ids:
            continue
        clip_p = os.path.join(args.clips_dir, h["filename"])
        out_p = os.path.join(args.out_dir, f"mocap_{h['id']:02d}.json")
        kp_p = os.path.join(args.kp_cache_dir, f"kp_{h['id']:02d}.npz") if args.kp_cache_dir else None
        label = f"#{h['id']:02d} {h['type'].upper()}"
        tile = process_clip(
            clip_p, out_p, cam, pose_model, det_model, device,
            verify_out=True, clip_label=label, skip_mp=args.skip_mp, kp_cache_npz=kp_p, att_kit=args.att_kit,
        )
        if tile is not None:
            v_tiles.append(tile)

    if v_tiles:
        # Arrange into 2 columns x ceil(N/2) rows
        if len(v_tiles) % 2 == 1:
            v_tiles.append(np.zeros_like(v_tiles[0]))
        rows = [np.hstack(v_tiles[i:i+2]) for i in range(0, len(v_tiles), 2)]
        sheet = np.vstack(rows)
        os.makedirs(os.path.dirname(args.verify_sheet), exist_ok=True)
        cv2.imwrite(args.verify_sheet, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"Saved visual verification sheet: {args.verify_sheet} ({sheet.shape})")


if __name__ == "__main__":
    main()
