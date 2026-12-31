#!/usr/bin/env python3
"""
match_tactics_tracker.py — Reusable Full-Pitch 11v11 Tactical Player & Ball Tracker
Runs 100% locally on Apple Silicon (PyTorch MPS + OpenCV SIFT + YOLO11s):
  - Uses 3-anchor full-pitch calibration (Left / Midfield / Right) from a single fixed tripod.
  - Tracks player (X, Y) ground coordinates across the full 101.2m x 68.0m FIFA pitch at 10 fps
    (60fps interpolated in the side-by-side HTML5 Tactical Board!).
  - Shadow-proof HSV Orange vs Blue team classification voting only on non-overlapping frames.
  - Strict pitch-interior filtering automatically excludes all sideline/bench substitutes.
  - Computes real spatial tactical metrics per clip (defensive line depth, compactness LxW,
    final-third overload, space behind defense) for automated tactical coaching breakdowns.
"""

import json
import math
import os
import subprocess
import sys
import time
import cv2
import numpy as np
from scipy.optimize import least_squares
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import build_h264_args, get_models_dir, resolve_model_path, select_torch_device

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = str(get_models_dir())


def smooth_1d(vals, rad=2):
    n = len(vals)
    if n < 3 or rad <= 0:
        return list(vals)
    out = []
    for i in range(n):
        lo, hi = max(0, i - rad), min(n, i + rad + 1)
        out.append(sum(vals[lo:hi]) / (hi - lo))
    return out


def sample_light_dark(frame_bgr, box):
    """
    Lighting-invariant Light (White/Orange/Yellow/Light) vs Dark (Blue/Navy/Black) jersey classifier.
    Uses tight center torso core + local turf lightness reference so white shirts in sun OR deep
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

    # Local turf lightness just below feet (40th pct ignores white pitch lines)
    gy0, gy1 = min(H - 2, by1 + 3), min(H, by1 + 22)
    gx0, gx1 = max(0, bx0 - 10), min(W, bx1 + 10)
    grass = frame_bgr[gy0:gy1, gx0:gx1]
    if grass.size:
        g_lab = cv2.cvtColor(grass, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        grass_L = float(np.percentile(g_lab, 40))
    else:
        grass_L = 130.0
    grass_L = max(55.0, min(170.0, grass_L))

    # 1. Saturated warm jersey (Orange/Red/Yellow; S>=88 rejects skin & concrete!)
    warm = float(np.mean(((h <= 24) | (h >= 162)) & (s >= 88) & (v >= 45)))
    # 2. Relative lightness at 30th pct of core torso (immune to thin-profile bright backgrounds!)
    L_30 = float(np.percentile(L_ch, 30))
    dL = L_30 - grass_L
    wht = 0.0 if L_30 > 242.0 else max(0.0, min(1.0, (dL - 10.0) / 32.0))
    light_ev = max(warm, wht)
    dark_ev = max(0.0, min(1.0, (10.0 - dL) / 38.0)) * (1.0 - min(1.0, warm * 2.5))
    return light_ev, dark_ev, float(np.mean(v))


def sample_orange_blue(frame_bgr, box, allow_gk_yellow=False):
    """
    HSV Orange (Team 1) vs Sky-Blue/Blue (Team 2) jersey classifier for matches where
    Team 1 wears bright Orange and Team 2 wears Sky Blue / Royal Blue.
    Returns (org_ev, blu_ev, mean_v, gk_kit_ev, raw_blu).
    Yellow/cream Referee & Assistant Referee return mean_v = -1.0 outside the GK box.
    """
    H, W = frame_bgr.shape[:2]
    bx0, by0, bx1, by1 = [int(v) for v in box]
    bw, bh = bx1 - bx0, by1 - by0
    tx0, tx1 = max(0, bx0 + int(bw * 0.28)), min(W - 1, bx1 - int(bw * 0.28))
    ty0, ty1 = max(0, by0 + int(bh * 0.18)), min(H - 1, by0 + int(bh * 0.46))
    if tx1 - tx0 < 3 or ty1 - ty0 < 3:
        return 0.0, 0.0, 100.0, 0.0, 0.0
    patch = frame_bgr[ty0:ty1, tx0:tx1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    org = float(np.mean(((h <= 20) | (h >= 165)) & (s >= 80) & (v >= 55)))
    raw_blu = float(np.mean((h >= 82) & (h <= 124) & (s >= 18) & (v >= 45)))
    # Distinct neon lime / yellow-green goalkeeper jersey (H 30..62, vivid S >= 35)
    gk_kit = float(np.mean((h >= 30) & (h <= 62) & (s >= 35) & (v >= 120)))
    # AR yellow (H 22..32) + Main Referee pale cream-yellow / sunlit cream-white — never touches GK box!
    yel = float(np.mean((h >= 22) & (h <= 32) & (s >= 40) & (v >= 135)))
    pale_yel = float(np.mean((h >= 10) & (h <= 31) & (s >= 10) & (s <= 55) & (v >= 140)))
    bright_cream = float(np.mean((s <= 48) & (v >= 165)))
    if (not allow_gk_yellow) and (
        (yel > 0.24 and org < 0.28)
        or (pale_yel > 0.28 and org < 0.14 and raw_blu < 0.10)
        or (bright_cream > 0.48 and org < 0.08 and raw_blu < 0.08 and gk_kit < 0.10)
    ):
        return 0.0, 0.0, -1.0, 0.0, 0.0  # referee / assistant referee yellow/cream kit
    return org, max(raw_blu, 0.25 * (1.0 - org)), float(np.mean(v)), gk_kit, raw_blu


def complete_occluded_ball_paths(ball_by_f, frame_players, L, W, clip_meta=None):
    """
    Reasonable physics + player-coupled ball completion for camera-occluded moments:
      1. Pass / Carry Gap Bridging: bridges occluded gaps (<= 1.4s) between consecutive tracked
         segments when straight-line travel speed is physically realistic (<= 26 m/s).
      2. Short Player-Arrival Coasting: if a moving ball vanishes just before reaching a player
         along its forward ray (<= 0.5s, <= 2.4m), extends smoothly into that player's feet.
      3. Verified Goal-Finish Completion: on confirmed `type == "goal"` clips where the ball
         vanishes inside the attacking box before crossing the goal line (e.g. white ball blending
         into net/players), checks if a nearby attacking finisher intercepts the ball's ray and
         completes the straight finishing shot cleanly across the goal line into the net.
    """
    N = len(frame_players)
    if not ball_by_f or N == 0:
        return ball_by_f
    out = {int(f): [float(v[0]), float(v[1])] for f, v in ball_by_f.items()}
    cy_mid = W * 0.5

    # 1. Bridge physically valid occluded pass/carry gaps between consecutive segments (<= 2.2s)
    fs = sorted(out.keys())
    for k in range(len(fs) - 1):
        fa, fb = fs[k], fs[k + 1]
        dt = fb - fa
        if dt <= 1 or dt > 22:
            continue
        xa, ya = out[fa]
        xb, yb = out[fb]
        dist = math.hypot(xb - xa, yb - ya)
        spd = dist / (dt * 0.1)
        if (0.2 <= spd <= (26.0 if dt <= 14 else 18.0)) or (dist <= 3.5 and dt <= 16):
            # Smooth straight pass or close control with gentle turf drag
            for f in range(fa + 1, fb):
                u = (f - fa) / float(dt)
                s = u + (0.12 * u * (1.0 - u) if spd >= 3.0 else 0.0)
                out[f] = [
                    round(max(0.0, min(L, xa + (xb - xa) * s)), 2),
                    round(max(0.0, min(W, ya + (yb - ya) * s)), 2),
                ]

    # 1B. Possession-Carrier Memory Bridging (1.4s..4.2s occluded dribble by the SAME tracked player ID!)
    fs = sorted(out.keys())
    for k in range(len(fs) - 1):
        fa, fb = fs[k], fs[k + 1]
        dt = fb - fa
        if 14 < dt <= 42:
            xa, ya = out[fa]
            xb, yb = out[fb]
            pa = min(frame_players[fa], key=lambda p: math.hypot(p[3] - xa, p[4] - ya), default=None)
            pb = min(frame_players[fb], key=lambda p: math.hypot(p[3] - xb, p[4] - yb), default=None)
            if pa is not None and pb is not None and pa[0] == pb[0]:
                if math.hypot(pa[3] - xa, pa[4] - ya) <= 2.8 and math.hypot(pb[3] - xb, pb[4] - yb) <= 3.2:
                    pid_c = pa[0]
                    c_pts = {}
                    for f in range(fa, fb + 1):
                        hit = [p for p in frame_players[f] if p[0] == pid_c]
                        if hit:
                            c_pts[f] = (hit[0][3], hit[0][4])
                    if len(c_pts) >= max(4, int(dt * 0.55)):
                        cfs = sorted(c_pts.keys())
                        for f in range(fa + 1, fb):
                            if f in c_pts:
                                cx, cy = c_pts[f]
                            else:
                                prev_f = max((cf for cf in cfs if cf < f), default=cfs[0])
                                next_f = min((cf for cf in cfs if cf > f), default=cfs[-1])
                                u = (f - prev_f) / max(1.0, float(next_f - prev_f))
                                cx = c_pts[prev_f][0] + (c_pts[next_f][0] - c_pts[prev_f][0]) * u
                                cy = c_pts[prev_f][1] + (c_pts[next_f][1] - c_pts[prev_f][1]) * u
                            f_fwd = min(fb, f + 3)
                            if f_fwd in c_pts:
                                dvx, dvy = c_pts[f_fwd][0] - cx, c_pts[f_fwd][1] - cy
                                dn = math.hypot(dvx, dvy)
                                if dn > 0.2:
                                    cx += (dvx / dn) * 0.45
                                    cy += (dvy / dn) * 0.45
                            out[f] = [round(max(0.0, min(L, cx)), 2), round(max(0.0, min(W, cy)), 2)]

    # 1C. Carrier Dribble + Long Cross-Field Pass Bridging (2.2s..5.5s gap when a player carries
    #     across a camera pan and switches the ball cleanly to the opposite wing!)
    fs = sorted(out.keys())
    for k in range(len(fs) - 1):
        fa, fb = fs[k], fs[k + 1]
        dt = fb - fa
        if 22 < dt <= 55:
            xa, ya = out[fa]
            xb, yb = out[fb]
            dist_tot = math.hypot(xb - xa, yb - ya)
            avg_spd = dist_tot / (dt * 0.1)
            if dist_tot < 15.0 or not (4.5 <= avg_spd <= 22.0):
                continue
            pa = min(
                (p for p in frame_players[fa] if p[2] == 0),
                key=lambda p: math.hypot(p[3] - xa, p[4] - ya),
                default=None,
            )
            if pa is None or math.hypot(pa[3] - xa, pa[4] - ya) > 3.2:
                continue
            # Trace carrier forward (with pan handoff) up to fb - 12 frames
            cid, cteam = pa[0], pa[1]
            c_pts = {fa: (xa, ya)}
            lcx, lcy, lcf = pa[3], pa[4], fa
            for f in range(fa + 1, fb - 10):
                hit = [p for p in frame_players[f] if p[0] == cid]
                if hit:
                    lcx, lcy, lcf = hit[0][3], hit[0][4], f
                    c_pts[f] = (lcx, lcy)
                elif f - lcf <= 10:
                    cands_h = [
                        p for p in frame_players[f]
                        if p[1] == cteam and p[2] == 0
                        and math.hypot(p[3] - lcx, p[4] - lcy) <= 10.0
                    ]
                    if cands_h:
                        nxt = min(cands_h, key=lambda p: math.hypot(p[3] - lcx, p[4] - lcy))
                        cid = nxt[0]
                        lcx, lcy, lcf = nxt[3], nxt[4], f
                        c_pts[f] = (lcx, lcy)
            # Pick optimal pass-release frame f_kick where pass speed to (xb, yb) is closest to ~16 m/s
            best_fk, best_err = None, 1e9
            for fk, (kx, ky) in c_pts.items():
                dt_p = (fb - fk) * 0.1
                if dt_p < 1.2:
                    continue
                p_spd = math.hypot(xb - kx, yb - ky) / dt_p
                if 11.5 <= p_spd <= 25.0:
                    err = abs(p_spd - 16.0)
                    if err < best_err:
                        best_err = err
                        best_fk = fk
            if best_fk is not None:
                # 1) Carrier dribble phase: fa -> best_fk
                cfs = sorted(f for f in c_pts.keys() if f <= best_fk)
                for kc in range(len(cfs) - 1):
                    f1c, f2c = cfs[kc], cfs[kc + 1]
                    x1c, y1c = c_pts[f1c]
                    x2c, y2c = c_pts[f2c]
                    for f in range(f1c + 1, f2c + 1):
                        u = (f - f1c) / max(1.0, float(f2c - f1c))
                        out[f] = [
                            round(max(0.0, min(L, x1c + (x2c - x1c) * u)), 2),
                            round(max(0.0, min(W, y1c + (y2c - y1c) * u)), 2),
                        ]
                # 2) Diagonal pass flight phase: best_fk -> fb
                xk, yk = out[best_fk]
                dt_pass = fb - best_fk
                for f in range(best_fk + 1, fb):
                    u = (f - best_fk) / float(dt_pass)
                    s = u + 0.10 * u * (1.0 - u)
                    out[f] = [
                        round(max(0.0, min(L, xk + (xb - xk) * s)), 2),
                        round(max(0.0, min(W, yk + (yb - yk) * s)), 2),
                    ]

    # 2. Short ballistic coasting to a receiving player on non-goal occlusions (<= 0.5s)
    def seg_velocity(f_end):
        f_prev = max(0, f_end - 3)
        while f_prev < f_end and f_prev not in out:
            f_prev += 1
        if f_prev >= f_end or f_end not in out:
            return 0.0, 0.0
        dt_s = (f_end - f_prev) * 0.1
        return (out[f_end][0] - out[f_prev][0]) / dt_s, (out[f_end][1] - out[f_prev][1]) / dt_s

    # Identify segment ends
    fs = sorted(out.keys())
    seg_ends = [fs[k] for k in range(len(fs)) if (k == len(fs) - 1 or fs[k + 1] - fs[k] > 1)]
    for fe in seg_ends:
        vx, vy = seg_velocity(fe)
        spd = math.hypot(vx, vy)
        if spd < 3.5:
            continue
        xe, ye = out[fe]
        ux, uy = vx / spd, vy / spd
        # Look up to 5 frames (0.5s) ahead for a player intercepting the forward ray
        hit_f, hit_xy = None, None
        for step in range(1, 6):
            f2 = fe + step
            if f2 >= N or f2 in out:
                break
            t_s = step * 0.1
            px = xe + vx * t_s * 0.92
            py = ye + vy * t_s * 0.92
            best_p = min(frame_players[f2], key=lambda p: math.hypot(p[3] - px, p[4] - py), default=None)
            if best_p is not None:
                d_ray = math.hypot(best_p[3] - px, best_p[4] - py)
                if d_ray <= 2.2:
                    hit_f, hit_xy = f2, (best_p[3], best_p[4])
                    break
        if hit_f is not None:
            for f in range(fe + 1, hit_f + 1):
                u = (f - fe) / float(hit_f - fe)
                out[f] = [
                    round(max(0.0, min(L, xe + (hit_xy[0] - xe) * u)), 2),
                    round(max(0.0, min(W, ye + (hit_xy[1] - ye) * u)), 2),
                ]

    # 3. Verified Goal-Finish Completion (when `type == "goal"` and ball disappears in attacking box!)
    meta = clip_meta or {}
    if meta.get("type") == "goal" and not meta.get("off_camera_goal"):
        home_nm = meta.get("home_name", "Orange")
        att_team_id = 1 if meta.get("team", home_nm) == home_nm else 2
        # Determine attacking goal X: prefer explicit `side`, else infer from GK side or final ball X
        side = str(meta.get("side", "")).lower()
        if side == "right":
            att_right = True
        elif side == "left":
            att_right = False
        elif "left_gk_team" in meta:
            att_right = (int(meta["left_gk_team"]) == att_team_id)
        else:
            last_f_tmp = max(out.keys())
            att_right = (out[last_f_tmp][0] >= L * 0.5)

        goal_x = L if att_right else 0.0
        # Step 3A: If the ball reappears right at the goal net after a 1.0–3.0s shot occlusion
        # (e.g. HL#08 shot at 14.2s -> ball rolling out of net at 16.6s), bridge shot -> net cleanly!
        bridged_goal = False
        fs_now = sorted(out.keys())
        for k in range(len(fs_now) - 1):
            fa, fb = fs_now[k], fs_now[k + 1]
            dt = fb - fa
            if 2 <= dt <= 30:
                xa, ya = out[fa]
                xb, yb = out[fb]
                in_box_a = (xa >= L - 26.0 and xa < L - 2.0) if att_right else (xa <= 26.0 and xa > 2.0)
                at_net_b = ((xb >= L - 2.2) if att_right else (xb <= 2.2)) and abs(yb - cy_mid) <= 5.0
                if in_box_a and at_net_b:
                    shot_d = math.hypot(goal_x - xa, yb - ya)
                    shot_f = max(4, min(dt, int(round((shot_d / 14.5) * 10.0))))
                    for step in range(1, dt):
                        f2 = fa + step
                        if step <= shot_f:
                            u = step / float(shot_f)
                            s = u + 0.08 * u * (1.0 - u)
                            out[f2] = [
                                round(max(0.0, min(L, xa + (goal_x - xa) * s)), 2),
                                round(max(0.0, min(W, ya + (yb - ya) * s)), 2),
                            ]
                        else:
                            out[f2] = [round(goal_x, 2), round(yb, 2)]
                    bridged_goal = True
                    break

        # Step 3B: Otherwise, if the ball vanishes (or stalls dead on a post-shot shoe/shorts marker)
        # inside the attacking box — or at a breakaway attacker who sprints into the box — complete the finish!
        box_fs = [
            f for f in sorted(out.keys())
            if ((out[f][0] >= L - 28.0) if att_right else (out[f][0] <= 28.0))
        ]
        # Ball-carrier breakaway memory: if the last pre-celebration ball ended on an attacker who sprints into the box
        # (including pan handoff when carrier's ID splits across a fast camera pan)!
        if (not bridged_goal) and (not box_fs) and out:
            pre_fs = [f for f in sorted(out.keys()) if f < int(N * 0.85)]
            f_end_all = pre_fs[-1] if pre_fs else max(out.keys())
            xe, ye = out[f_end_all]
            att_near = [
                p for p in frame_players[f_end_all]
                if p[1] == att_team_id and p[2] == 0 and math.hypot(p[3] - xe, p[4] - ye) <= 3.5
            ]
            if att_near:
                carrier = min(att_near, key=lambda p: math.hypot(p[3] - xe, p[4] - ye))
                cid = carrier[0]
                c_run = []
                last_cx, last_cy, last_cf = xe, ye, f_end_all
                for f in range(f_end_all + 1, min(N, int(N * 0.88))):
                    hit = [p for p in frame_players[f] if p[0] == cid]
                    if hit:
                        last_cx, last_cy, last_cf = hit[0][3], hit[0][4], f
                        c_run.append((f, last_cx, last_cy))
                    elif f - last_cf <= 10:
                        cands_h = [
                            p for p in frame_players[f]
                            if p[1] == att_team_id and p[2] == 0
                            and math.hypot(p[3] - last_cx, p[4] - last_cy) <= 10.0
                            and ((p[3] > last_cx - 1.0) if att_right else (p[3] < last_cx + 1.0))
                        ]
                        if cands_h:
                            nxt = min(cands_h, key=lambda p: math.hypot(p[3] - last_cx, p[4] - last_cy))
                            cid = nxt[0]
                            last_cx, last_cy, last_cf = nxt[3], nxt[4], f
                            c_run.append((f, last_cx, last_cy))
                in_box_run = [q for q in c_run if ((q[1] >= L - 17.5) if att_right else (q[1] <= 17.5))]
                if not in_box_run:
                    in_box_run = [q for q in c_run if ((q[1] >= L - 22.0) if att_right else (q[1] <= 22.0))]
                if in_box_run:
                    f_shot_c = in_box_run[min(len(in_box_run) - 1, 14)][0]
                    for f_del in [f for f in list(out.keys()) if f > f_end_all]:
                        del out[f_del]
                    c_map = {q[0]: (q[1], q[2]) for q in c_run if q[0] <= f_shot_c}
                    c_map[f_end_all] = (xe, ye)
                    cfs = sorted(c_map.keys())
                    for k_c in range(len(cfs) - 1):
                        fa_c, fb_c = cfs[k_c], cfs[k_c + 1]
                        xa_c, ya_c = c_map[fa_c]
                        xb_c, yb_c = c_map[fb_c]
                        for f in range(fa_c + 1, fb_c + 1):
                            u = (f - fa_c) / max(1.0, float(fb_c - fa_c))
                            out[f] = [
                                round(max(0.0, min(L, xa_c + (xb_c - xa_c) * u)), 2),
                                round(max(0.0, min(W, ya_c + (yb_c - ya_c) * u)), 2),
                            ]
                    box_fs = [
                        f for f in sorted(out.keys())
                        if ((out[f][0] >= L - 28.0) if att_right else (out[f][0] <= 28.0))
                    ]
        if (not bridged_goal) and box_fs:
            # Trim any long dead-stationary tail (>= 1.2s moving < 0.65m) back to the exact kick moment!
            if len(box_fs) >= 13:
                f_tail = box_fs[-1]
                xt, yt = out[f_tail]
                not_at_goal = (xt < L - 2.5) if att_right else (xt > 2.5)
                if not_at_goal:
                    # Find earliest frame in contiguous stationary plateau around (xt, yt)
                    k_start = len(box_fs) - 1
                    while k_start > 0 and math.hypot(out[box_fs[k_start - 1]][0] - xt, out[box_fs[k_start - 1]][1] - yt) < 0.55:
                        k_start -= 1
                    if (len(box_fs) - k_start) >= 12:
                        for f_rm in box_fs[k_start + 1:]:
                            del out[f_rm]
                        box_fs = box_fs[:k_start + 1]
            f_last = box_fs[-1]
            xl, yl = out[f_last]
            already_in_goal = (xl >= L - 0.6) if att_right else (xl <= 0.6)
            if not already_in_goal and f_last < N - 4:
                vx, vy = seg_velocity(f_last)
                # Check if an attacking-team finisher intercepts the ball in the next 1..8 frames!
                fin_f, fin_xy = f_last, (xl, yl)
                best_score = 1e9
                for step in range(1, 9):
                    f2 = f_last + step
                    if f2 >= N:
                        break
                    t_s = step * 0.1
                    pred_x = xl + vx * t_s * 0.85
                    pred_y = yl + vy * t_s * 0.85
                    for p in frame_players[f2]:
                        if p[1] != att_team_id or p[2] == 1:
                            continue
                        d_pred = math.hypot(p[3] - pred_x, p[4] - pred_y)
                        d_last = math.hypot(p[3] - xl, p[4] - yl)
                        # Finisher meets the rolling pass/cutback near the box
                        if d_pred <= 2.6 and d_last <= 8.5:
                            sc = d_pred + 0.15 * step
                            if sc < best_score:
                                best_score = sc
                                fin_f, fin_xy = f2, (p[3], p[4])
                # Smoothly roll ball to finisher's feet if intercepted ahead of f_last
                if fin_f > f_last:
                    for f in range(f_last + 1, fin_f + 1):
                        u = (f - f_last) / float(fin_f - f_last)
                        out[f] = [
                            round(max(0.0, min(L, xl + (fin_xy[0] - xl) * u)), 2),
                            round(max(0.0, min(W, yl + (fin_xy[1] - yl) * u)), 2),
                        ]

                # Pick target spot inside goal mouth [cy_mid - 2.6, cy_mid + 2.6], away from defending GK!
                fx, fy = fin_xy
                gk_ys = [
                    p[4] for f_chk in range(max(0, fin_f - 2), min(N, fin_f + 6))
                    for p in frame_players[f_chk]
                    if p[2] == 1 and ((p[3] >= L - 16.0) if att_right else (p[3] <= 16.0))
                ]
                if gk_ys:
                    gk_y = float(np.median(gk_ys))
                    # Aim into the more open side of the 7.32m goal
                    target_y = (cy_mid + 2.1) if gk_y < cy_mid else (cy_mid - 2.1)
                else:
                    # Natural angle from finisher's position toward goal center
                    target_y = max(cy_mid - 2.4, min(cy_mid + 2.4, cy_mid + (fy - cy_mid) * 0.25))

                shot_dist = math.hypot(goal_x - fx, target_y - fy)
                shot_frames = max(3, min(12, int(round((shot_dist / 15.5) * 10.0))))
                # Clear any stray late detections after goal shot starts
                for f_del in [f for f in list(out.keys()) if f > fin_f]:
                    del out[f_del]
                for step in range(1, shot_frames + 1):
                    f2 = fin_f + step
                    if f2 >= N:
                        break
                    u = step / float(shot_frames)
                    s = u + 0.08 * u * (1.0 - u)
                    out[f2] = [
                        round(max(0.0, min(L, fx + (goal_x - fx) * s)), 2),
                        round(max(0.0, min(W, fy + (target_y - fy) * s)), 2),
                    ]
                # Let ball rest briefly at the goal line / net for 0.6s so goal finish is unmistakable
                f_net = fin_f + shot_frames
                for step in range(1, 7):
                    if f_net + step < N:
                        out[f_net + step] = [round(goal_x, 2), round(target_y, 2)]

    return out


def solve_physics_ball_trajectory(frame_raw_balls, frame_players, L, W, clip_meta=None):
    """
    Physics + Player-Coupled Global Ball Trajectory Solver (2nd-Order Edge Viterbi DP).
    Core football-physics invariants enforced:
      1. Static turf-marker / spare-ball rejection (stationary detections far from all players).
      2. ZERO mid-air / open-turf zigzags: when no player is within 2.8m (and not at goalposts),
         a ball in free flight CANNOT change direction > 32 deg or self-accelerate!
      3. Player-coupled direction changes: passes, cutbacks, dribbles, and shots are allowed to
         change angle/speed at player contacts (<= 2.8m), with alignment bonuses toward receivers
         and goal mouths.
      4. Straight-line pass fitting: free-flight pass/shot phases are fitted to a clean straight
         ballistic line with smooth turf-drag deceleration (zero lateral wobble or zigzag!).
    """
    N = len(frame_raw_balls)
    if N == 0:
        return {}
    cy_mid = W * 0.5

    def nearest_player_dist(fi, wx, wy):
        best = 99.0
        for df in (0, -1, 1):
            f2 = fi + df
            if 0 <= f2 < N:
                for p in frame_players[f2]:
                    d = math.hypot(p[3] - wx, p[4] - wy)
                    if d < best:
                        best = d
        return best

    def is_goal_zone(wx, wy):
        return (wx <= 2.4 or wx >= L - 2.4) and abs(wy - cy_mid) <= 5.2

    # Step 1: Collect raw candidates + filter static turf markers / spare balls
    raw_nodes = []
    grid_all = {}
    grid_far = {}
    for fi in range(N):
        for b in frame_raw_balls[fi]:
            wx, wy, cf = float(b[2]), float(b[3]), float(b[4])
            dp = nearest_player_dist(fi, wx, wy)
            gx, gy = int(wx // 1.2), int(wy // 1.2)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    k = (gx + dx, gy + dy)
                    grid_all[k] = grid_all.get(k, 0) + 1
                    if dp > 2.6:
                        grid_far[k] = grid_far.get(k, 0) + 1
            raw_nodes.append((fi, wx, wy, cf, dp))

    static_cells = set()
    cell_pts = {}
    for fi, wx, wy, cf, dp in raw_nodes:
        k0 = (int(wx // 1.2), int(wy // 1.2))
        cell_pts.setdefault(k0, []).append((fi, wx, wy, dp))
    for k, cnt in grid_all.items():
        far_cnt = grid_far.get(k, 0)
        # Reject static spots in empty grass (>=5 hits & >=78% far from players) OR spare balls (>=20% clip)
        if (cnt >= 5 and far_cnt / cnt >= 0.78) or cnt >= max(10, int(N * 0.20)):
            static_cells.add(k)
    # Also reject compact low-count turf stains (3-4 hits in one 1.2m cell spanning >= 1.0s with < 1.2m drift!)
    for k0, pts_c in cell_pts.items():
        if len(pts_c) >= 3:
            t_span = (max(p[0] for p in pts_c) - min(p[0] for p in pts_c)) * 0.1
            far_c = sum(1 for p in pts_c if p[3] > 2.6)
            xs_c = [p[1] for p in pts_c]; ys_c = [p[2] for p in pts_c]
            sp_c = math.hypot(max(xs_c) - min(xs_c), max(ys_c) - min(ys_c))
            if t_span >= 1.0 and sp_c <= 1.2 and far_c / len(pts_c) >= 0.75:
                static_cells.add(k0)

    nodes = []
    for fi, wx, wy, cf, dp in raw_nodes:
        k = (int(wx // 1.2), int(wy // 1.2))
        if k in static_cells:
            continue
        # Deduplicate close detections on same frame (keep highest conf)
        merged_same = False
        for idx in range(len(nodes) - 1, -1, -1):
            if nodes[idx][0] != fi:
                break
            if math.hypot(nodes[idx][1] - wx, nodes[idx][2] - wy) < 1.5:
                if cf > nodes[idx][3]:
                    nodes[idx] = (fi, wx, wy, cf, dp, (dp <= 2.2) or is_goal_zone(wx, wy))
                merged_same = True
                break
        if not merged_same:
            nodes.append((fi, wx, wy, cf, dp, (dp <= 2.2) or is_goal_zone(wx, wy)))

    M = len(nodes)
    if M < 2:
        return {}

    # Step 2: Build physically valid directed edges (i -> j) with 1 <= dt <= 16 frames (1.6s)
    # and run 2nd-order edge Viterbi DP enforcing ZERO free-flight zigzags!
    MAX_DT = 16
    MAX_SPD = 33.0  # m/s
    in_edges = [[] for _ in range(M)]
    out_edges = [[] for _ in range(M)]

    for i in range(M):
        fi, xi, yi, cfi, dpi, turn_i = nodes[i]
        for j in range(i + 1, M):
            fj, xj, yj, cfj, dpj, turn_j = nodes[j]
            dt = fj - fi
            if dt <= 0:
                continue
            if dt > MAX_DT:
                break
            dist = math.hypot(xj - xi, yj - yi)
            spd = dist / (dt * 0.1)
            if spd > MAX_SPD:
                continue
            # Hard limit on jumping blindly across long gaps when speed is suspiciously tiny or huge
            if dt >= 10 and spd < 2.5 and dist > 2.0 and not (turn_i and turn_j):
                continue
            vx = (xj - xi) / (dt * 0.1)
            vy = (yj - yi) / (dt * 0.1)
            e_idx = len(out_edges[i])
            out_edges[i].append((j, dt, dist, spd, vx, vy))
            in_edges[j].append((i, dt, dist, spd, vx, vy))

    # Helper: base reward of starting a trajectory on edge (i -> j)
    def node_val(k):
        _, _, _, cf, dp, can_t = nodes[k]
        # Modest player-proximity bonus (never lets low-conf white socks beat real open-turf balls!)
        p_bon = 0.45 if dp <= 2.2 else (0.15 if dp <= 3.5 else -0.25)
        return cf * 6.0 + p_bon

    def edge_base_val(i, j, dt, dist, spd, vx, vy):
        _, xi, yi, _, dpi, turn_i = nodes[i]
        _, xj, yj, _, dpj, turn_j = nodes[j]
        val = node_val(j) - 0.28 * (dt - 1)
        # Moving ball bonus (real match balls move; static noise doesn't)
        if spd >= 2.2:
            val += min(1.8, spd * 0.14)
        elif not (turn_i or turn_j):
            val -= 1.8
        # Player-to-player pass / shot alignment bonus!
        if turn_i and spd >= 5.5:
            if turn_j and nodes[j][3] >= 0.30:
                val += 1.2  # direct player -> player or player -> goal link!
            else:
                # Check if velocity vector points toward a goal mouth
                if (vx > 3.0 and abs((yi + vy * max(0.0, (L - xi) / vx)) - cy_mid) <= 7.0) or \
                   (vx < -3.0 and abs((yi + vy * max(0.0, (0.0 - xi) / vx)) - cy_mid) <= 7.0):
                    val += 0.9
        return val

    # 2nd-order DP over edges (i -> j): score[(i, j)] = best path score ending on edge (i -> j)
    dp_score = {}
    dp_prev = {}  # (i, j) -> best predecessor p (or None if path starts at i -> j)

    for j in range(M):
        for (i, dt2, dist2, spd2, vx2, vy2) in in_edges[j]:
            _, xi, yi, _, dpi, turn_i = nodes[i]
            base_ij = edge_base_val(i, j, dt2, dist2, spd2, vx2, vy2)
            # Option A: start a fresh trajectory at (i -> j)
            best_sc = node_val(i) + base_ij
            best_p = None

            # Option B: continue from any incoming edge (p -> i)
            for (p, dt1, dist1, spd1, vx1, vy1) in in_edges[i]:
                prev_sc = dp_score.get((p, i))
                if prev_sc is None:
                    continue
                # Compute turn angle between v1=(p->i) and v2=(i->j)
                if spd1 >= 2.2 and spd2 >= 2.2:
                    cos_a = max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (spd1 * spd2)))
                    turn_deg = math.degrees(math.acos(cos_a))
                else:
                    turn_deg = 0.0

                if not turn_i:
                    # === FREE FLIGHT LAW: ZERO ZIGZAGS & NO SELF-ACCELERATION ===
                    if turn_deg > 28.0:
                        continue  # Physically impossible mid-air/turf turn without a player!
                    if spd2 > max(spd1 * 1.28 + 3.0, 6.0):
                        continue  # Ball cannot accelerate on its own in empty grass!
                    if spd1 >= 6.0 and spd2 < spd1 * 0.25 and dt2 <= 4:
                        continue  # Fast pass cannot suddenly stop dead in empty grass!
                    # Strongly reward smooth collinear flight (straight pass/shot!)
                    trans_bon = 2.6 * (1.0 - turn_deg / 28.0)
                    if spd1 >= 4.0 and 0.55 <= spd2 / spd1 <= 1.12:
                        trans_bon += 1.0
                else:
                    # === PLAYER CONTACT / GOALPOST: DIRECTION & SPEED CHANGES ALLOWED ===
                    # Reject blind long-gap teleports from a low-conf sock detection to a distant player!
                    if dt2 >= 7 and spd2 > max(spd1 * 1.6 + 4.0, 12.0) and (nodes[i][3] < 0.50 or nodes[j][3] < 0.50):
                        continue
                    if turn_deg <= 30.0:
                        trans_bon = 2.0
                    elif turn_deg <= 85.0:
                        trans_bon = 0.8 if nodes[j][3] >= 0.28 else -0.6
                    else:
                        # Sharp >85 deg reversal (cutback / tackle / block): require solid confidence
                        if nodes[j][3] < 0.36:
                            continue
                        trans_bon = -0.2 if turn_deg <= 125.0 else -1.0

                cand_sc = prev_sc + base_ij + trans_bon
                if cand_sc > best_sc:
                    best_sc = cand_sc
                    best_p = p

            dp_score[(i, j)] = best_sc
            dp_prev[(i, j)] = best_p

    if not dp_score:
        return {}

    # Step 3: Greedily extract best non-overlapping optimal chains (usually 1 main chain, or 2-3 if long occlusions)
    def trace_chain(end_edge):
        seq = [end_edge[1], end_edge[0]]
        cur = end_edge
        while dp_prev.get(cur) is not None:
            p = dp_prev[cur]
            seq.append(p)
            cur = (p, cur[0])
        seq.reverse()
        return seq

    # Collect all candidate chains ranked by DP score
    ranked_edges = sorted(dp_score.items(), key=lambda kv: -kv[1])
    occ_f = [False] * N
    chosen_chains = []
    for edge, sc in ranked_edges:
        if sc < 6.5:
            break
        seq = trace_chain(edge)
        if len(seq) < 3:
            continue
        f0, f1 = nodes[seq[0]][0], nodes[seq[-1]][0]
        # Allow trimming prefix/suffix if partially overlapping a stronger already-chosen chain
        trimmed = [k for k in seq if not occ_f[nodes[k][0]]]
        if len(trimmed) < 3:
            continue
        # Ensure contiguous sub-blocks after trimming
        sub_blocks = []
        cur_blk = [trimmed[0]]
        for k in trimmed[1:]:
            if nodes[k][0] - nodes[cur_blk[-1]][0] <= MAX_DT:
                cur_blk.append(k)
            else:
                if len(cur_blk) >= 3:
                    sub_blocks.append(cur_blk)
                cur_blk = [k]
        if len(cur_blk) >= 3:
            sub_blocks.append(cur_blk)

        for blk in sub_blocks:
            bf0, bf1 = nodes[blk[0]][0], nodes[blk[-1]][0]
            if any(occ_f[f] for f in range(bf0, bf1 + 1)):
                continue
            pts_xy = [(nodes[k][0], nodes[k][1], nodes[k][2], nodes[k][3], nodes[k][4], nodes[k][5]) for k in blk]
            # Trim isolated empty-grass noise nodes (> 6.5m from all players, not goal mouth, conf < 0.55) at chain ends!
            while len(pts_xy) >= 3 and pts_xy[0][4] > 6.5 and pts_xy[0][3] < 0.55 and not is_goal_zone(pts_xy[0][1], pts_xy[0][2]):
                pts_xy.pop(0)
            while len(pts_xy) >= 3 and pts_xy[-1][4] > 6.5 and pts_xy[-1][3] < 0.55 and not is_goal_zone(pts_xy[-1][1], pts_xy[-1][2]):
                pts_xy.pop()
            if len(pts_xy) < 3:
                continue
            bf0, bf1 = pts_xy[0][0], pts_xy[-1][0]
            disp = math.hypot(pts_xy[-1][1] - pts_xy[0][1], pts_xy[-1][2] - pts_xy[0][2])
            min_dp = min(p[4] for p in pts_xy)
            mean_cf_blk = sum(p[3] for p in pts_xy) / len(pts_xy)
            max_cf_blk = max(p[3] for p in pts_xy)
            far_frac = sum(1 for p in pts_xy if p[4] > 5.5) / len(pts_xy)
            # Reject isolated far-from-all-players low-motion or low-conf open-turf stain noise blocks
            if disp < 3.0 and min_dp > 2.8:
                continue
            if disp < 1.5 and (sum(1 for p in pts_xy if p[4] > 2.4) / len(pts_xy)) >= 0.65:
                continue
            if len(pts_xy) < 4 and min_dp > 4.0 and disp < 5.0:
                continue
            if far_frac >= 0.55 and mean_cf_blk < 0.48 and min_dp > 3.0:
                continue
            # Global cross-chain physical reachability + motion-forecast memory guard!
            teleport = False
            s_f, s_x, s_y, _, s_dp, _ = pts_xy[0]
            e_f, e_x, e_y, _, e_dp, _ = pts_xy[-1]
            # High-confidence verified ball chains (>=4 frames & peak conf >=0.58) can legitimately
            # appear on the opposite wing after a long cross-field pass (>2.5s gap) — never kill them!
            is_verified_ball = (len(pts_xy) >= 4 and max_cf_blk >= 0.58 and mean_cf_blk >= 0.44)
            for prev_ch in chosen_chains:
                pf_e, px_e, py_e = prev_ch[-1][0], prev_ch[-1][1], prev_ch[-1][2]
                pf_s, px_s, py_s = prev_ch[0][0], prev_ch[0][1], prev_ch[0][2]
                if pf_e < s_f:
                    dt_s = (s_f - pf_e) * 0.1
                    jump_d = math.hypot(s_x - px_e, s_y - py_e)
                    if jump_d / dt_s > 34.0:
                        teleport = True
                        break
                    # Motion-forecast guard: only block low-confidence empty-grass noise chains (> 5.5m
                    # from players) that teleport wildly off-forecast within <= 3.5s (never kill verified
                    # cross-field switches to the opposite wing!)
                    if (not is_verified_ball) and s_dp > 5.5 and 0.4 <= dt_s <= 3.5:
                        k_v = max(0, len(prev_ch) - 4)
                        dt_v = max(0.1, (prev_ch[-1][0] - prev_ch[k_v][0]) * 0.1)
                        pvx = (px_e - prev_ch[k_v][1]) / dt_v
                        pvy = (py_e - prev_ch[k_v][2]) / dt_v
                        pspd = math.hypot(pvx, pvy)
                        pred_x = px_e + pvx * min(dt_s, 2.5) * 0.85
                        pred_y = py_e + pvy * min(dt_s, 2.5) * 0.85
                        d_pred = math.hypot(s_x - pred_x, s_y - pred_y)
                        if d_pred > 14.0 + 4.0 * dt_s:
                            teleport = True
                            break
                        if pspd >= 3.5 and jump_d >= 12.0:
                            cos_m = ((s_x - px_e) * pvx + (s_y - py_e) * pvy) / (jump_d * pspd)
                            if cos_m < 0.15:
                                teleport = True
                                break
                elif e_f < pf_s:
                    dt_s = (pf_s - e_f) * 0.1
                    if math.hypot(px_s - e_x, py_s - e_y) / dt_s > 34.0:
                        teleport = True
                        break
            if teleport:
                continue
            for f in range(bf0, bf1 + 1):
                occ_f[f] = True
            chosen_chains.append(pts_xy)

    # Step 4: Fit straight ballistic lines to free-flight pass/shot phases + smooth dribble phases!
    ball_by_f = {}
    for pts in chosen_chains:
        # Partition chain into phases at player-contact kinks (turn > 26 deg or major speed kick)
        breaks = [0]
        for k in range(1, len(pts) - 1):
            f_prev, x_p, y_p, _, _, _ = pts[k - 1]
            f_cur, x_c, y_c, _, _, turn_c = pts[k]
            f_nxt, x_n, y_n, _, _, _ = pts[k + 1]
            dt1 = max(1, f_cur - f_prev) * 0.1
            dt2 = max(1, f_nxt - f_cur) * 0.1
            vx1, vy1 = (x_c - x_p) / dt1, (y_c - y_p) / dt1
            vx2, vy2 = (x_n - x_c) / dt2, (y_n - y_c) / dt2
            s1, s2 = math.hypot(vx1, vy1), math.hypot(vx2, vy2)
            ang = 0.0
            if s1 >= 2.0 and s2 >= 2.0:
                ang = math.degrees(math.acos(max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (s1 * s2)))))
            if turn_c and (ang > 24.0 or abs(s2 - s1) > 6.0):
                breaks.append(k)
        breaks.append(len(pts) - 1)

        seg_pts = {}
        for bi in range(len(breaks) - 1):
            a_i, b_i = breaks[bi], breaks[bi + 1]
            sub = pts[a_i:b_i + 1]
            fa, fb = sub[0][0], sub[-1][0]
            disp = math.hypot(sub[-1][1] - sub[0][1], sub[-1][2] - sub[0][2])
            avg_spd = disp / max(0.1, (fb - fa) * 0.1)
            # Check if this phase is a pass/shot (fast linear flight >= 4.5m & >= 5.0 m/s)
            if len(sub) >= 3 and disp >= 4.5 and avg_spd >= 4.8:
                # Fit straight pass line anchored smoothly to endpoints + weighted least-squares!
                ts = np.array([(p[0] - fa) * 0.1 for p in sub], dtype=np.float64)
                xs = np.array([p[1] for p in sub], dtype=np.float64)
                ys = np.array([p[2] for p in sub], dtype=np.float64)
                ws = np.array([max(0.2, p[3]) for p in sub], dtype=np.float64)
                ws[0] *= 1.8; ws[-1] *= 1.8  # anchor cleanly to passer & receiver!
                # Fit unit line direction from weighted PCA / linear regression in t
                T_tot = max(0.1, ts[-1])
                # Fit 1D progress s(t) along straight line from p_start -> p_end (allows smooth deceleration!)
                # First fit line x(t), y(t) linearly to get crisp direction & endpoints
                A_lin = np.vstack([ts, np.ones_like(ts)]).T
                W_mat = np.diag(ws)
                cx = np.linalg.lstsq(W_mat @ A_lin, W_mat @ xs, rcond=None)[0]
                cy = np.linalg.lstsq(W_mat @ A_lin, W_mat @ ys, rcond=None)[0]
                p0 = np.array([cx[1], cy[1]])
                p1 = np.array([cx[0] * T_tot + cx[1], cy[0] * T_tot + cy[1]])
                vec = p1 - p0
                vlen = max(1e-6, float(np.linalg.norm(vec)))
                u_hat = vec / vlen
                # Project observations onto u_hat -> s_obs, fit smooth non-accelerating quadratic s(t)
                s_obs = (xs - p0[0]) * u_hat[0] + (ys - p0[1]) * u_hat[1]
                if len(sub) >= 4:
                    A_q = np.vstack([ts * ts, ts, np.ones_like(ts)]).T
                    cq = np.linalg.lstsq(W_mat @ A_q, W_mat @ s_obs, rcond=None)[0]
                    # Clamp acceleration <= 0.5 m/s^2 (turf friction decelerates, never turbo-boosts!)
                    if cq[0] > 0.5:
                        cq = np.array([0.0, vlen / T_tot, 0.0])
                else:
                    cq = np.array([0.0, vlen / T_tot, 0.0])
                prev_s = -1e9
                for f in range(fa, fb + 1):
                    t_rel = (f - fa) * 0.1
                    s_val = cq[0] * t_rel * t_rel + cq[1] * t_rel + cq[2]
                    # Enforce monotonic forward travel along the pass ray (zero backtracking!)
                    if s_val < prev_s:
                        s_val = prev_s
                    prev_s = s_val
                    px = p0[0] + u_hat[0] * s_val
                    py = p0[1] + u_hat[1] * s_val
                    seg_pts[f] = (px, py)
            else:
                # Dribble / short-touch phase: interpolate small gaps cleanly & light smooth
                local_map = {}
                for idx_s in range(len(sub)):
                    local_map[sub[idx_s][0]] = (sub[idx_s][1], sub[idx_s][2])
                    if idx_s + 1 < len(sub):
                        f1s, x1s, y1s = sub[idx_s][0], sub[idx_s][1], sub[idx_s][2]
                        f2s, x2s, y2s = sub[idx_s + 1][0], sub[idx_s + 1][1], sub[idx_s + 1][2]
                        if 1 < f2s - f1s <= 12:
                            for f in range(f1s + 1, f2s):
                                u = (f - f1s) / (f2s - f1s)
                                local_map[f] = (x1s + (x2s - x1s) * u, y1s + (y2s - y1s) * u)
                lfs = sorted(local_map.keys())
                lxs = smooth_1d([local_map[f][0] for f in lfs], rad=1)
                lys = smooth_1d([local_map[f][1] for f in lfs], rad=1)
                for kk, f in enumerate(lfs):
                    seg_pts[f] = (lxs[kk], lys[kk])

        for f, (px, py) in seg_pts.items():
            ball_by_f[f] = [round(max(0.0, min(L, float(px))), 2), round(max(0.0, min(W, float(py))), 2)]

    return complete_occluded_ball_paths(ball_by_f, frame_players, L, W, clip_meta=clip_meta)


def is_static_turf_stain(frames_bgr, H_p2i_list, k1_list, fi, wx, wy, bw, bh, cf, bpx=None, bpy=None, dp_nearest=99.0):
    """
    Signed-contrast temporal ground-patch persistence detector for static turf stains!
      1. Flat horizontal oval shape check (oblique turf stains have w/h > 1.50; real spherical balls ~1.0).
      2. Pitch-line guard: detects if the candidate sits on a continuous white painted pitch line so a
         real ball rolling over a box/touchline is NEVER falsely killed by the line's white pixels.
      3. Signed-contrast persistence on the candidate's own foreground pixels (`sig_mask`) across
         reference frames >= 1.0s away (+-1.2s, +-2.4s, +-3.6s):
         - For a real moving ball (even a tiny 7px far-side ball), the ball leaves (wx, wy) within 1.2s,
           so `sig_mask` drops back to grass brightness (`c_f2_sig / c_now_sig ~ 0.0`) -> NEVER killed!
         - For ANY static ground stain (white dot, faded gray blotch, dark mud/rubber patch, 5px..30px),
           the exact same stain pixels remain at the same signed contrast (`c_f2_sig / c_now_sig >= 0.58`)
           across multiple distant frames -> reliably rejected!
    """
    if bh > 0 and (bw / float(bh)) > 1.50 and cf < 0.55:
        return True
    N = len(frames_bgr)
    if N < 10:
        return False

    fr0 = frames_bgr[fi]
    fh0, fw0 = fr0.shape[:2]
    # Use exact self-frame homography inv(H_p2i[fi]) when (bpx, bpy) is known so that
    # H_p2i[f2] @ inv(H_p2i[fi]) cancels multi-anchor blend offsets and lands within 1-3px of the stain!
    wx_proj, wy_proj = float(wx), float(wy)
    if bpx is None or bpy is None:
        if H_p2i_list[fi] is None:
            return False
        q0 = H_p2i_list[fi] @ np.array([wx_proj, wy_proj, 1.0], dtype=np.float64)
        if q0[2] <= 1e-5:
            return False
        u0_u, v0_u = q0[0] / q0[2], q0[1] / q0[2]
        ud0, vd0 = distort_px_batch([u0_u], [v0_u], fw0, fh0, k1_list[fi])
        u0, v0 = int(round(float(ud0[0]))), int(round(float(vd0[0])))
    else:
        u0, v0 = int(round(float(bpx))), int(round(float(bpy)))
        if H_p2i_list[fi] is not None:
            try:
                u0_u, v0_u = undistort_px(float(bpx), float(bpy), fw0, fh0, k1_list[fi], 0.0)
                p_self = np.linalg.inv(H_p2i_list[fi]) @ np.array([u0_u, v0_u, 1.0], dtype=np.float64)
                if abs(p_self[2]) > 1e-8:
                    wx_proj, wy_proj = float(p_self[0] / p_self[2]), float(p_self[1] / p_self[2])
            except np.linalg.LinAlgError:
                pass

    r = max(5, min(14, int(round(0.75 * max(bw, bh)))))
    r_ring = r + 6
    if not (r_ring <= u0 < fw0 - r_ring and r_ring <= v0 < fh0 - r_ring):
        return False

    patch_ring0 = fr0[v0 - r_ring:v0 + r_ring + 1, u0 - r_ring:u0 + r_ring + 1]
    gray_ring0 = cv2.cvtColor(patch_ring0, cv2.COLOR_BGR2GRAY).astype(np.float32)
    T = gray_ring0[r_ring - r:r_ring + r + 1, r_ring - r:r_ring + r + 1]
    t_std = float(np.std(T))

    # Measure surrounding turf baseline + detect if sitting on a continuous white pitch line
    hsv_ring0 = cv2.cvtColor(patch_ring0, cv2.COLOR_BGR2HSV)
    v_ring0 = hsv_ring0[:, :, 2].astype(np.float32)
    s_ring0 = hsv_ring0[:, :, 1]
    outer_mask = np.ones(v_ring0.shape, dtype=bool)
    outer_mask[4:-4, 4:-4] = False
    ring_gray_med0 = float(np.median(gray_ring0[outer_mask]))
    ring_v_med0 = float(np.median(v_ring0[outer_mask]))
    w_ring_bin = (v_ring0 >= max(150.0, ring_v_med0 + 28.0)) & (s_ring0 <= 65)
    outer_white_frac = float(np.mean(w_ring_bin[outer_mask]))
    edges_hit = (
        int(np.any(w_ring_bin[:4, :]))
        + int(np.any(w_ring_bin[-4:, :]))
        + int(np.any(w_ring_bin[:, :4]))
        + int(np.any(w_ring_bin[:, -4:]))
    )
    on_pitch_line = (outer_white_frac >= 0.05 and edges_hit >= 2) or (outer_white_frac >= 0.22)

    # Identify the candidate's OWN foreground pixels inside T_core (ignoring surrounding green grass!)
    rc = max(2, min(r - 1, int(round(0.55 * max(bw, bh)))))
    T_core = T[r - rc:r + rc + 1, r - rc:r + rc + 1]
    delta0 = T_core - ring_gray_med0
    abs_d0 = np.abs(delta0)
    peak_d0 = float(np.max(abs_d0))
    sig_mask = abs_d0 >= max(11.0, 0.50 * peak_d0)
    has_sig = (peak_d0 >= 11.0) and (int(np.sum(sig_mask)) >= 2)
    c_now_sig = float(np.mean(delta0[sig_mask])) if has_sig else 0.0
    if abs(c_now_sig) < 11.0:
        has_sig = False

    # Reference offsets spanning +-0.6s, +-1.2s, +-2.4s (catches stains even right after fast camera pans!)
    cand_offsets = [-24, -12, -6, 6, 12, 24]
    if N < 28:
        cand_offsets = [-12, -6, 6, 12]

    hits_before = 0
    hits_after = 0
    hits_far = 0
    checked_before = 0
    checked_after = 0
    search_pad = 7   # tight +-7px alignment absorbs homography jitter without matching moving balls
    r_w_out = 28
    r_w_in = max(8, min(12, int(round(0.85 * max(bw, bh)))))
    min_wpx = max(4, min(14, int(round(0.16 * max(16.0, float(bw) * float(bh))))))

    for df in cand_offsets:
        f2 = fi + df
        if f2 < 0 or f2 >= N or H_p2i_list[f2] is None:
            continue
        fr2 = frames_bgr[f2]
        fh2, fw2 = fr2.shape[:2]
        q = H_p2i_list[f2] @ np.array([wx_proj, wy_proj, 1.0], dtype=np.float64)
        if q[2] <= 1e-5:
            continue
        uu, vv = q[0] / q[2], q[1] / q[2]
        ud, vd = distort_px_batch([uu], [vv], fw2, fh2, k1_list[f2])
        u2, v2 = int(round(float(ud[0]))), int(round(float(vd[0])))
        win_r = max(r + search_pad, r_w_out)
        if not (win_r <= u2 < fw2 - win_r and win_r <= v2 < fh2 - win_r):
            continue
        if df < 0:
            checked_before += 1
        else:
            checked_after += 1

        # A. Signed-contrast appearance persistence (catches gray/dark/mud/white stains of any color!)
        hit_app = False
        if has_sig:
            w_ncc = r + search_pad
            win_bgr = fr2[v2 - w_ncc:v2 + w_ncc + 1, u2 - w_ncc:u2 + w_ncc + 1]
            win_gray = cv2.cvtColor(win_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if t_std >= 2.0 and float(np.std(win_gray)) >= 2.0:
                res = cv2.matchTemplate(win_gray, T, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                ncc = float(max_val)
                bx, by = max_loc
            else:
                ncc = 0.0
                bx, by = search_pad, search_pad
            P_best = win_gray[by:by + T.shape[0], bx:bx + T.shape[1]]
            P_core = P_best[r - rc:r + rc + 1, r - rc:r + rc + 1]
            w_out_mask = np.ones(win_gray.shape, dtype=bool)
            w_out_mask[4:-4, 4:-4] = False
            ring_gray_med2 = float(np.median(win_gray[w_out_mask]))
            c_f2_sig = float(np.mean(P_core[sig_mask] - ring_gray_med2))
            ratio = c_f2_sig / c_now_sig
            if on_pitch_line:
                hit_app = (ncc >= 0.86 and 0.72 <= ratio <= 1.35 and abs(c_f2_sig - c_now_sig) <= 14.0)
            else:
                hit_app = (ncc >= 0.58 and 0.58 <= ratio <= 1.50 and abs(c_f2_sig - c_now_sig) <= max(18.0, 0.42 * abs(c_now_sig)))

        # B. Size-adaptive neutral white-spot persistence (catches pan-blurred white stains off pitch lines!)
        hit_white = False
        if (not hit_app) and (not on_pitch_line) and cf < 0.72:
            patch_w = fr2[v2 - r_w_out:v2 + r_w_out, u2 - r_w_out:u2 + r_w_out]
            hsv_w = cv2.cvtColor(patch_w, cv2.COLOR_BGR2HSV)
            v_ch = hsv_w[:, :, 2].astype(np.float32)
            s_ch = hsv_w[:, :, 1]
            mask_in = np.zeros(v_ch.shape, dtype=bool)
            mask_in[r_w_out - r_w_in:r_w_out + r_w_in, r_w_out - r_w_in:r_w_out + r_w_in] = True
            ring_med2 = float(np.median(v_ch[~mask_in]))
            white_cnt = int(np.sum((v_ch[mask_in] >= max(145.0, ring_med2 + 25.0)) & (s_ch[mask_in] <= 70)))
            hit_white = (white_cnt >= min_wpx)

        if hit_app or hit_white:
            if df < 0:
                hits_before += 1
            else:
                hits_after += 1
            if abs(df) >= 12:
                hits_far += 1

    # 1. Present BOTH before AND after -> 100% permanent ground stain (even at high YOLO confidence!)
    if hits_before >= 1 and hits_after >= 1:
        return True
    # 2. >= 2 hits (including >= 1 distant hit >=1.2s away) in empty grass (>2.5m from all players)
    # -> static ground stain (handles camera pan-in / pan-out or clip boundaries!)
    if (hits_before + hits_after) >= 2 and hits_far >= 1 and dp_nearest > 2.5:
        return True
    return False


def undistort_px(px, py, W, H, k1=0.0, k2=0.0):
    """Optional radial lens undistortion in normalized image coordinates (no-op when k1=k2=0)."""
    if abs(k1) < 1e-9 and abs(k2) < 1e-9:
        return float(px), float(py)
    cx, cy = W * 0.5, H * 0.5
    s = max(W, H) * 0.5
    xn, yn = (px - cx) / s, (py - cy) / s
    r2 = xn * xn + yn * yn
    fac = 1.0 + k1 * r2 + k2 * r2 * r2
    if fac <= 0.2:
        return float(px), float(py)
    return float(cx + (xn / fac) * s), float(cy + (yn / fac) * s)


def blend_multi_anchor_pitch(wx1, wy1, cx1, wx2, wy2, cx2, L, W, sigma_x=18.0):
    """
    Smoothly blend primary & secondary anchor pitch projections by distance from each anchor's
    calibrated pitch-X center. Only blends when both projections agree closely (<=10m X, <=6m Y),
    reducing wide-angle edge stretching without ever letting a weak secondary match pull Y off.
    """
    if wx1 is None:
        return wx2, wy2
    if wx2 is None or cx1 is None or cx2 is None:
        return wx1, wy1
    if not (-10.0 <= wx2 <= L + 10.0 and -6.0 <= wy2 <= W + 6.0):
        return wx1, wy1
    if abs(wx1 - wx2) > 10.0 or abs(wy1 - wy2) > 6.0:
        return wx1, wy1
    w1 = math.exp(-(((wx1 - cx1) / sigma_x) ** 2))
    w2 = math.exp(-(((wx2 - cx2) / sigma_x) ** 2))
    ws = w1 + w2
    if ws <= 1e-9:
        return wx1, wy1
    return float((wx1 * w1 + wx2 * w2) / ws), float((wy1 * w1 + wy2 * w2) / ws)


def distort_px_batch(uu, vv, W, H, k1=0.0):
    """Exact vectorized inverse of undistort_px (division model): undistorted -> distorted camera pixels."""
    uu_a = np.asarray(uu, dtype=np.float64)
    vv_a = np.asarray(vv, dtype=np.float64)
    if abs(k1) < 1e-8:
        return uu_a, vv_a
    cx, cy = W * 0.5, H * 0.5
    s = max(W, H) * 0.5
    xu, yu = (uu_a - cx) / s, (vv_a - cy) / s
    xd, yd = xu.copy(), yu.copy()
    for _ in range(8):
        fac = np.clip(1.0 + k1 * (xd * xd + yd * yd), 0.35, 2.5)
        xd = xu * fac
        yd = yu * fac
    return cx + xd * s, cy + yd * s


def build_pitch_line_samples(L, W):
    """Dense FIFA painted white line samples (wx, wy, weight): 18-yd boxes, penalty arcs, 6-yd boxes, halfway, circle."""
    pts = []
    segs = [
        ((0.0, 0.0), (L, 0.0), 1.5, 32),
        ((0.0, W), (L, W), 0.8, 22),
        ((0.0, 0.0), (0.0, W), 1.2, 16),
        ((L, 0.0), (L, W), 1.2, 16),
        ((L * 0.5, 0.0), (L * 0.5, W), 2.2, 28),
        # Left 18-yd penalty box
        ((0.0, W * 0.5 - 20.16), (16.5, W * 0.5 - 20.16), 2.0, 14),
        ((0.0, W * 0.5 + 20.16), (16.5, W * 0.5 + 20.16), 2.8, 20),
        ((16.5, W * 0.5 - 20.16), (16.5, W * 0.5 + 20.16), 3.0, 24),
        # Right 18-yd penalty box
        ((L, W * 0.5 - 20.16), (L - 16.5, W * 0.5 - 20.16), 2.0, 14),
        ((L, W * 0.5 + 20.16), (L - 16.5, W * 0.5 + 20.16), 2.8, 20),
        ((L - 16.5, W * 0.5 - 20.16), (L - 16.5, W * 0.5 + 20.16), 3.0, 24),
        # Left & Right 6-yd boxes
        ((0.0, W * 0.5 - 9.16), (5.5, W * 0.5 - 9.16), 1.2, 8),
        ((0.0, W * 0.5 + 9.16), (5.5, W * 0.5 + 9.16), 1.4, 8),
        ((5.5, W * 0.5 - 9.16), (5.5, W * 0.5 + 9.16), 1.6, 12),
        ((L, W * 0.5 - 9.16), (L - 5.5, W * 0.5 - 9.16), 1.2, 8),
        ((L, W * 0.5 + 9.16), (L - 5.5, W * 0.5 + 9.16), 1.4, 8),
        ((L - 5.5, W * 0.5 - 9.16), (L - 5.5, W * 0.5 + 9.16), 1.6, 12),
    ]
    for p1, p2, wt, n in segs:
        for s in np.linspace(0.03, 0.97, n):
            pts.append((p1[0] + (p2[0] - p1[0]) * s, p1[1] + (p2[1] - p1[1]) * s, wt))
    for th in np.linspace(0.0, 2.0 * math.pi, 44, endpoint=False):
        pts.append((L * 0.5 + 9.15 * math.cos(th), W * 0.5 + 9.15 * math.sin(th), 2.0))
    ang_lim = math.acos(5.5 / 9.15)
    for th in np.linspace(-ang_lim, ang_lim, 16):
        pts.append((11.0 + 9.15 * math.cos(th), W * 0.5 + 9.15 * math.sin(th), 2.4))
        pts.append((L - 11.0 - 9.15 * math.cos(th), W * 0.5 + 9.15 * math.sin(th), 2.4))
    return np.array(pts, dtype=np.float64)


def detect_halfres_pitch_lines(small_bgr, H_p2s, L, W):
    """Detect crisp painted white pitch/box lines inside the turf ROI (works on sunny AND overcast desaturated turf)."""
    sh, sw = small_bgr.shape[:2]
    top_pts = []
    for wx in np.linspace(-5.0, L + 5.0, 25):
        q = H_p2s @ np.array([wx, -1.0, 1.0], dtype=np.float64)
        if q[2] > 1e-4:
            top_pts.append((int(round(q[0] / q[2])), max(0, int(round(q[1] / q[2])) - 18)))
    pitch_roi = np.zeros((sh, sw), dtype=np.uint8)
    if len(top_pts) >= 2:
        top_pts.sort(key=lambda p: p[0])
        poly = [(0, top_pts[0][1])] + top_pts + [(sw - 1, top_pts[-1][1]), (sw - 1, sh - 1), (0, sh - 1)]
        cv2.fillPoly(pitch_roi, [np.array(poly, dtype=np.int32)], 255)
    else:
        pitch_roi[int(sh * 0.22):, :] = 255
    pitch_roi[int(sh * 0.86):, int(sw * 0.80):] = 0
    pitch_roi[int(sh * 0.90):, :int(sw * 0.18)] = 0

    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_v = cv2.GaussianBlur(gray, (1, 15), 0)
    bg_h = cv2.GaussianBlur(gray, (15, 1), 0)
    diff = np.maximum(gray - bg_v, gray - bg_h)
    white_raw = ((diff >= 12.0) & (hsv[:, :, 1] <= 66) & (hsv[:, :, 2] >= 125)).astype(np.uint8) * 255
    wm = cv2.bitwise_and(white_raw, pitch_roi)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(wm)
    clean = np.zeros_like(wm)
    for k in range(1, num_l):
        area = stats[k, cv2.CC_STAT_AREA]
        bw, bh = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
        if area >= 28 and max(bw, bh) >= 20:
            clean[labels == k] = 255
    return clean


def refine_homog_with_pitch_lines(frame_bgr, H_p2i_init, L, W, model_pts, init_k1=0.0, is_valid_fn=None):
    """
    Snap SIFT homography + radial barrel lens_k1 directly onto painted FIFA 18-yd box, 6-yd box,
    penalty arcs, halfway line, and center circle to eliminate tree-parallax & wide-angle edge drift!
    Returns (H_p2i_out, k1_out, line_err_px).
    """
    H0, W0 = frame_bgr.shape[:2]
    sw, sh = min(1920, W0), min(1080, H0)
    sx, sy = sw / float(W0), sh / float(H0)
    small = cv2.resize(frame_bgr, (sw, sh)) if (sw != W0 or sh != H0) else frame_bgr
    S_to_s = np.diag([sx, sy, 1.0])
    S_from_s = np.diag([1.0 / sx, 1.0 / sy, 1.0])
    H_p2s0 = S_to_s @ H_p2i_init
    wm = detect_halfres_pitch_lines(small, H_p2s0, L, W)
    if int((wm > 0).sum()) < 350:
        return H_p2i_init, init_k1, 99.0
    dt = cv2.distanceTransform(255 - wm, cv2.DIST_L2, 3).astype(np.float32)

    N_to = np.array([[2.0 / sw, 0.0, -1.0], [0.0, 2.0 / sh, -1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    N_from = np.linalg.inv(N_to)
    H_n0 = N_to @ H_p2s0
    P_hom = np.column_stack([model_pts[:, 0], model_pts[:, 1], np.ones(len(model_pts))])
    wts_all = model_pts[:, 2]

    Q0 = (H_n0 @ P_hom.T).T
    valid0 = Q0[:, 2] > 1e-4
    u0 = ((Q0[:, 0] / np.where(valid0, Q0[:, 2], 1.0)) + 1.0) * 0.5 * sw
    v0 = ((Q0[:, 1] / np.where(valid0, Q0[:, 2], 1.0)) + 1.0) * 0.5 * sh
    vis_mask = valid0 & (u0 >= 20) & (u0 <= sw - 20) & (v0 >= 120) & (v0 <= sh - 20)
    if int(vis_mask.sum()) < 30:
        return H_p2i_init, init_k1, 99.0
    P_vis = P_hom[vis_mask]
    W_vis = np.sqrt(wts_all[vis_mask])

    def _eval_dt(p_vec):
        dH = np.array([
            [1.0 + p_vec[0], p_vec[1],       p_vec[2]],
            [p_vec[3],       1.0 + p_vec[4], p_vec[5]],
            [p_vec[6],       p_vec[7],       1.0],
        ], dtype=np.float64)
        k1 = float(p_vec[8])
        Q = (dH @ H_n0 @ P_vis.T).T
        z = Q[:, 2]
        ok = z > 1e-4
        uu = ((Q[:, 0] / np.where(ok, z, 1.0)) + 1.0) * 0.5 * sw
        vv = ((Q[:, 1] / np.where(ok, z, 1.0)) + 1.0) * 0.5 * sh
        us, vs = distort_px_batch(uu, vv, sw, sh, k1)
        inb = ok & (us >= 2) & (us < sw - 2) & (vs >= 2) & (vs < sh - 2)
        u_c = np.clip(us, 0.0, sw - 1.001)
        v_c = np.clip(vs, 0.0, sh - 1.001)
        ui = u_c.astype(np.int32)
        vi = v_c.astype(np.int32)
        fu = u_c - ui
        fv = v_c - vi
        d_val = (
            dt[vi, ui] * (1.0 - fu) * (1.0 - fv)
            + dt[vi, ui + 1] * fu * (1.0 - fv)
            + dt[vi + 1, ui] * (1.0 - fu) * fv
            + dt[vi + 1, ui + 1] * fu * fv
        )
        return np.where(inb, d_val, 60.0)

    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(np.clip(init_k1, -0.22, 0.05))], dtype=np.float64)
    err0 = float(np.mean(np.minimum(100.0, _eval_dt(np.zeros(9)))))

    def _res(p_vec):
        d_val = _eval_dt(p_vec)
        reg = np.concatenate([
            p_vec[:8] * np.array([14.0, 18.0, 8.0, 18.0, 14.0, 8.0, 22.0, 22.0]),
            np.array([(p_vec[8] - x0[8]) * 10.0]),
        ])
        return np.concatenate([d_val * W_vis, reg])

    lb = np.array([-0.22, -0.22, -0.15, -0.22, -0.22, -0.15, -0.28, -0.28, -0.25], dtype=np.float64)
    ub = np.array([ 0.22,  0.22,  0.15,  0.22,  0.22,  0.15,  0.28,  0.28,  0.08], dtype=np.float64)
    s1 = least_squares(_res, x0, bounds=(lb, ub), loss="soft_l1", f_scale=40.0, max_nfev=35)
    s2 = least_squares(_res, s1.x, bounds=(lb, ub), loss="soft_l1", f_scale=8.0, max_nfev=35)
    err1 = float(np.mean(np.minimum(100.0, _eval_dt(s2.x))))
    p_opt = s2.x
    k1_opt = float(p_opt[8])
    dH = np.array([
        [1.0 + p_opt[0], p_opt[1],       p_opt[2]],
        [p_opt[3],       1.0 + p_opt[4], p_opt[5]],
        [p_opt[6],       p_opt[7],       1.0],
    ], dtype=np.float64)
    H_new = S_from_s @ N_from @ dH @ H_n0
    if abs(H_new[2, 2]) < 1e-8:
        return H_p2i_init, init_k1, err0
    H_new /= H_new[2, 2]
    if is_valid_fn is not None and not is_valid_fn(H_new):
        return H_p2i_init, init_k1, err0
    # Sanity check: center-of-frame ground coordinate must not jump wildly (> 6.5m)
    try:
        Hi0 = np.linalg.inv(H_p2i_init)
        Hi1 = np.linalg.inv(H_new)
        q0 = Hi0 @ np.array([W0 * 0.5, H0 * 0.52, 1.0])
        u_c, v_c = undistort_px(W0 * 0.5, H0 * 0.52, W0, H0, k1_opt, 0.0)
        q1 = Hi1 @ np.array([u_c, v_c, 1.0])
        if abs(q0[2]) < 1e-8 or abs(q1[2]) < 1e-8:
            return H_p2i_init, init_k1, err0
        if math.hypot(q0[0] / q0[2] - q1[0] / q1[2], q0[1] / q0[2] - q1[1] / q1[2]) > 6.5:
            return H_p2i_init, init_k1, err0
    except np.linalg.LinAlgError:
        return H_p2i_init, init_k1, err0
    if err1 >= err0 * 0.90 or err1 > 12.0:
        return H_p2i_init, init_k1, err0
    return H_new, k1_opt, err1


class FullPitchTracker:
    def __init__(self, calib_json, scale=0.35):
        self.cal = json.load(open(calib_json))
        self.L = float(self.cal["pitch_length"])
        self.W = float(self.cal["pitch_width"])
        self.known_stains = []  # self-learned permanent turf stains (wx, wy, count) on this pitch
        self.color_mode = self.cal.get("color_mode", "light_vs_dark")
        self.lens_k1 = float(self.cal.get("lens_k1", 0.0))
        self.lens_k2 = float(self.cal.get("lens_k2", 0.0))
        self._line_pts = build_pitch_line_samples(self.L, self.W)
        self.scale = scale
        self.S = np.diag([scale, scale, 1.0])
        self.S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0])

        self.sift = cv2.SIFT_create(nfeatures=1500)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

        self.anchors = {}
        self.static_mask = None
        for name, a in self.cal["anchors"].items():
            img = cv2.imread(a["img"])
            g = cv2.cvtColor(cv2.resize(img, (0, 0), fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
            if self.static_mask is None:
                gh, gw = g.shape
                self.static_mask = np.full((gh, gw), 255, dtype=np.uint8)
                self.static_mask[0:int(gh * 0.15), 0:int(gw * 0.42)] = 0
                self.static_mask[int(gh * 0.87):gh, int(gw * 0.78):gw] = 0
            kp, des = self.sift.detectAndCompute(g, self.static_mask)
            H_a2p = np.array(a["H_img_to_pitch"], dtype=np.float64)
            ih, iw = img.shape[:2]
            acx, _ = self.px_to_pitch(iw * 0.5, ih * 0.52, H_a2p, iw, ih)
            self.anchors[name] = {
                "kp": kp, "des": des,
                "H_p2a": np.array(a["H_pitch_to_img"], dtype=np.float64),
                "H_a2p": H_a2p,
                "cx": float(acx) if acx is not None else self.L * 0.5,
            }

        self.device = select_torch_device()
        self.det = YOLO(resolve_model_path("yolo11s.pt"))

    def _match(self, kp_s, des_s, kp_d, des_d):
        if des_s is None or des_d is None or len(kp_s) < 12 or len(kp_d) < 12:
            return None, 0
        raw = self.bf.knnMatch(des_s, des_d, k=2)
        good = [m for m, n in raw if m.distance < 0.72 * n.distance]
        if len(good) < 12:
            return None, 0
        pts_s = np.float32([kp_s[m.queryIdx].pt for m in good])
        pts_d = np.float32([kp_d[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(pts_s, pts_d, cv2.RANSAC, 3.0, maxIters=800)
        if H is None or inl is None:
            return None, 0
        if abs(H[2, 2]) > 1e-8:
            H = H / H[2, 2]
        return H, int(inl.sum())

    def _is_valid_homog(self, H_p2i):
        """Local-Jacobian geometric sanity check: works at EVERY pan & zoom angle (left corner, mid, right corner)!"""
        if H_p2i is None or not np.all(np.isfinite(H_p2i)):
            return False
        try:
            H_i2p = np.linalg.inv(H_p2i)
        except np.linalg.LinAlgError:
            return False
        # Test at image center (1920, 1150) — guaranteed inside the camera frustum at ANY pan angle!
        cx, cy = self.px_to_pitch(1920.0, 1150.0, H_i2p)
        if cx is None or not (-25.0 <= cx <= self.L + 25.0 and -25.0 <= cy <= self.W + 25.0):
            return False
        p0 = self.pitch_to_px(cx, cy, H_p2i)
        px = self.pitch_to_px(cx + 2.0, cy, H_p2i)
        py = self.pitch_to_px(cx, cy + 2.0, H_p2i)
        if not (p0 and px and py):
            return False
        dx_u, dx_v = px[0] - p0[0], px[1] - p0[1]
        dy_u, dy_v = py[0] - p0[0], py[1] - p0[1]
        # +X (left->right goal) must move right (+u); +Y (far->near touchline) must move down (+v)
        if dx_u < 12.0 or dy_v < 6.0:
            return False
        # Positive Jacobian determinant (no inverted/twisted/mirror fence homography)
        det = dx_u * dy_v - dx_v * dy_u
        return det > 100.0

    def solve_frame_homog(self, frame_bgr, prev_state=None):
        """
        Return (H_pitch_to_img, H_img_to_pitch, anchor_name, inliers, (kp, des)).
        Matches directly to best of (left, mid, right) anchors with strict inlier + geometric check;
        falls back to neighbor chain if needed.
        """
        g = cv2.cvtColor(cv2.resize(frame_bgr, (0, 0), fx=self.scale, fy=self.scale), cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(g, self.static_mask)

        best_name, best_H_p2t, best_inl = None, None, 0
        for name, a in self.anchors.items():
            Hs, ni = self._match(a["kp"], a["des"], kp, des)
            if Hs is not None and ni > best_inl:
                H_a2t = self.S_inv @ Hs @ self.S
                H_p2t = H_a2t @ a["H_p2a"]
                if abs(H_p2t[2, 2]) > 1e-8:
                    H_p2t /= H_p2t[2, 2]
                    if self._is_valid_homog(H_p2t):
                        best_inl, best_H_p2t, best_name = ni, H_p2t, name

        if best_H_p2t is not None and best_inl >= 26:
            return best_H_p2t, np.linalg.inv(best_H_p2t), best_name, best_inl, (kp, des)

        if prev_state is not None:
            prev_H_p2t, prev_kp, prev_des = prev_state
            Hs, ni = self._match(prev_kp, prev_des, kp, des)
            if Hs is not None and ni >= 25:
                H_step = self.S_inv @ Hs @ self.S
                H_p2t = H_step @ prev_H_p2t
                if abs(H_p2t[2, 2]) > 1e-8:
                    H_p2t /= H_p2t[2, 2]
                    if self._is_valid_homog(H_p2t):
                        return H_p2t, np.linalg.inv(H_p2t), "chain", ni, (kp, des)
            return prev_H_p2t, np.linalg.inv(prev_H_p2t), "hold", 0, (kp, des)

        # Emergency fallback if first frame had 18..25 valid inliers
        if best_H_p2t is not None and best_inl >= 18:
            return best_H_p2t, np.linalg.inv(best_H_p2t), best_name, best_inl, (kp, des)

        return None, None, "none", 0, (kp, des)

    def px_to_pitch(self, px, py, H_i2p, fw=3840.0, fh=2160.0, k1_override=None):
        k1 = self.lens_k1 if k1_override is None else float(k1_override)
        ux, uy = undistort_px(px, py, fw, fh, k1, self.lens_k2)
        q = H_i2p @ np.array([ux, uy, 1.0], dtype=np.float64)
        if abs(q[2]) < 1e-8:
            return None, None
        return float(q[0] / q[2]), float(q[1] / q[2])

    def pitch_to_px(self, x, y, H_p2i):
        q = H_p2i @ np.array([x, y, 1.0], dtype=np.float64)
        if q[2] <= 1e-5:
            return None
        return float(q[0] / q[2]), float(q[1] / q[2])

    def track_clip(self, raw_mp4, start_sec, end_sec, out_json, target_fps=10.0, clip_meta=None, verify_jpg=None):
        t0 = time.time()
        dur = float(end_sec) - float(start_sec)
        # Extract fast clean temporary clip segment at 10 fps (exact 4K frames!) via ffmpeg pipe/temp
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        tmp_mp4 = out_json + ".tmp10.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{start_sec:.2f}", "-i", raw_mp4, "-t", f"{dur:.2f}",
            "-vf", f"fps={target_fps}", *build_h264_args("18M"), "-an", tmp_mp4
        ], check=True)

        cap = cv2.VideoCapture(tmp_mp4)
        frames_bgr = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames_bgr.append(fr)
        cap.release()
        if os.path.exists(tmp_mp4):
            os.remove(tmp_mp4)

        N = len(frames_bgr)
        H_p2i_list = [None] * N
        H_i2p_list = [None] * N
        anchor_tags = [("interp", 0)] * N

        # TWO-PASS BIDIRECTIONAL VERIFIED-ANCHOR HOMOGRAPHY SOLVER (5 Hz keyframes, interpolated to 10 Hz!)
        # Pass 1: Extract SIFT on every 2nd frame and lock ALL high-confidence direct anchors (>= 26 valid inliers),
        # applying anchor-switch hysteresis + short-island suppression to eliminate ping-pong double tracks!
        key_idxs = list(range(0, N, 2))
        kds = {}
        all_matched = {}
        direct_H = {}
        direct_tag = {}
        direct_sec = {}
        prev_anc = None
        for i in key_idxs:
            g = cv2.cvtColor(cv2.resize(frames_bgr[i], (0, 0), fx=self.scale, fy=self.scale), cv2.COLOR_BGR2GRAY)
            kp, des = self.sift.detectAndCompute(g, self.static_mask)
            kds[i] = (kp, des)
            matched = []
            for name, a in self.anchors.items():
                Hs, ni = self._match(a["kp"], a["des"], kp, des)
                if Hs is not None and ni >= 26:
                    H_a2t = self.S_inv @ Hs @ self.S
                    H_p2t = H_a2t @ a["H_p2a"]
                    if abs(H_p2t[2, 2]) > 1e-8:
                        H_p2t /= H_p2t[2, 2]
                        if self._is_valid_homog(H_p2t):
                            matched.append((ni, name, H_p2t, a["cx"]))
            matched.sort(key=lambda t: -t[0])
            all_matched[i] = {name: (ni, H_p2t, cx) for ni, name, H_p2t, cx in matched}
            if matched:
                best_inl, best_name, best_H, best_cx = matched[0]
                # Hysteresis: keep previous anchor if it still matches cleanly (>=30 inliers) unless beaten by >=1.45x!
                if prev_anc is not None and prev_anc in all_matched[i] and best_name != prev_anc:
                    p_ni, p_H, p_cx = all_matched[i][prev_anc]
                    if p_ni >= 30 and best_inl < p_ni * 1.45:
                        best_inl, best_name, best_H, best_cx = p_ni, prev_anc, p_H, p_cx
                direct_H[i] = best_H
                direct_tag[i] = (best_name, best_inl)
                prev_anc = best_name
                # Keep a strong secondary anchor (>=45 inliers, >=14m away) for multi-anchor edge blending!
                for ni2, name2, H2, cx2 in matched:
                    if name2 != best_name and ni2 >= 45 and abs(cx2 - best_cx) >= 14.0:
                        direct_sec[i] = (np.linalg.inv(H2), cx2)
                        break

        # Suppress short A -> B -> A anchor ping-pong islands (<= 4 keyframes = 0.8s) when A remained valid!
        d_keys = sorted(direct_tag.keys())
        pos_i = 0
        while pos_i < len(d_keys):
            run_anc = direct_tag[d_keys[pos_i]][0]
            pos_j = pos_i + 1
            while pos_j < len(d_keys) and direct_tag[d_keys[pos_j]][0] == run_anc:
                pos_j += 1
            run_len = pos_j - pos_i
            if run_len <= 4 and pos_i > 0 and pos_j < len(d_keys):
                left_anc = direct_tag[d_keys[pos_i - 1]][0]
                right_anc = direct_tag[d_keys[pos_j]][0]
                if left_anc == right_anc and left_anc != run_anc:
                    if all(left_anc in all_matched.get(d_keys[k], {}) for k in range(pos_i, pos_j)):
                        for k in range(pos_i, pos_j):
                            ki = d_keys[k]
                            a_ni, a_H, _ = all_matched[ki][left_anc]
                            direct_H[ki] = a_H
                            direct_tag[ki] = (left_anc, a_ni)
            pos_i = pos_j

        # Fallback if entire clip had <26 direct inliers: accept >=18 valid direct anchor as seed
        if not direct_H:
            for i in key_idxs:
                kp, des = kds[i]
                best_name, best_H, best_inl = None, None, 0
                for name, a in self.anchors.items():
                    Hs, ni = self._match(a["kp"], a["des"], kp, des)
                    if Hs is not None and ni > best_inl:
                        H_a2t = self.S_inv @ Hs @ self.S
                        H_p2t = H_a2t @ a["H_p2a"]
                        if abs(H_p2t[2, 2]) > 1e-8:
                            H_p2t /= H_p2t[2, 2]
                            if self._is_valid_homog(H_p2t):
                                best_inl, best_H, best_name = ni, H_p2t, name
                if best_H is not None and best_inl >= 18:
                    direct_H[i] = best_H
                    direct_tag[i] = (best_name, best_inl)

        # Pass 2: Bidirectional SIFT chaining (forward & backward from ALL verified direct anchors!)
        fwd_H, fwd_dist, fwd_inl = {}, {}, {}
        for pos, i in enumerate(key_idxs):
            if i in direct_H:
                fwd_H[i] = direct_H[i]; fwd_dist[i] = 0; fwd_inl[i] = direct_tag[i][1]
            elif pos > 0 and key_idxs[pos - 1] in fwd_H:
                pi = key_idxs[pos - 1]
                Hs, ni = self._match(kds[pi][0], kds[pi][1], kds[i][0], kds[i][1])
                if Hs is not None and ni >= 25:
                    H_p2t = (self.S_inv @ Hs @ self.S) @ fwd_H[pi]
                    if abs(H_p2t[2, 2]) > 1e-8:
                        H_p2t /= H_p2t[2, 2]
                        if self._is_valid_homog(H_p2t):
                            fwd_H[i] = H_p2t; fwd_dist[i] = fwd_dist[pi] + 1; fwd_inl[i] = ni

        bwd_H, bwd_dist, bwd_inl = {}, {}, {}
        for pos in range(len(key_idxs) - 1, -1, -1):
            i = key_idxs[pos]
            if i in direct_H:
                bwd_H[i] = direct_H[i]; bwd_dist[i] = 0; bwd_inl[i] = direct_tag[i][1]
            elif pos + 1 < len(key_idxs) and key_idxs[pos + 1] in bwd_H:
                ni_idx = key_idxs[pos + 1]
                Hs, ni = self._match(kds[ni_idx][0], kds[ni_idx][1], kds[i][0], kds[i][1])
                if Hs is not None and ni >= 25:
                    H_p2t = (self.S_inv @ Hs @ self.S) @ bwd_H[ni_idx]
                    if abs(H_p2t[2, 2]) > 1e-8:
                        H_p2t /= H_p2t[2, 2]
                        if self._is_valid_homog(H_p2t):
                            bwd_H[i] = H_p2t; bwd_dist[i] = bwd_dist[ni_idx] + 1; bwd_inl[i] = ni

        # Fuse forward & backward chains by shortest hop distance to a verified direct anchor!
        for i in key_idxs:
            if i in direct_H:
                H_p2i_list[i] = direct_H[i]
                H_i2p_list[i] = np.linalg.inv(direct_H[i])
                anchor_tags[i] = direct_tag[i]
            elif i in fwd_H and i in bwd_H:
                if fwd_dist[i] <= bwd_dist[i]:
                    H_p2i_list[i] = fwd_H[i]; anchor_tags[i] = ("chain_f", fwd_inl[i])
                else:
                    H_p2i_list[i] = bwd_H[i]; anchor_tags[i] = ("chain_b", bwd_inl[i])
                H_i2p_list[i] = np.linalg.inv(H_p2i_list[i])
            elif i in fwd_H:
                H_p2i_list[i] = fwd_H[i]; H_i2p_list[i] = np.linalg.inv(fwd_H[i])
                anchor_tags[i] = ("chain_f", fwd_inl[i])
            elif i in bwd_H:
                H_p2i_list[i] = bwd_H[i]; H_i2p_list[i] = np.linalg.inv(bwd_H[i])
                anchor_tags[i] = ("chain_b", bwd_inl[i])

        for i in range(1, N, 2):
            a = H_p2i_list[i - 1]
            b = H_p2i_list[i + 1] if i + 1 < N else None
            if a is not None and b is not None:
                Hm = 0.5 * (a + b)
                Hm /= Hm[2, 2]
                H_p2i_list[i] = Hm
                H_i2p_list[i] = np.linalg.inv(Hm)
                anchor_tags[i] = anchor_tags[i - 1]
            elif a is not None:
                H_p2i_list[i] = a.copy()
                H_i2p_list[i] = np.linalg.inv(a)
                anchor_tags[i] = anchor_tags[i - 1]

        # Backfill any remaining None frames from nearest valid frame
        valid_h = [k for k in range(N) if H_p2i_list[k] is not None]
        if valid_h:
            for k in range(N):
                if H_p2i_list[k] is None:
                    near = min(valid_h, key=lambda v: abs(v - k))
                    H_p2i_list[k] = H_p2i_list[near]
                    H_i2p_list[k] = H_i2p_list[near]

        # Zero-lag symmetric homography cross-fade across anchor switches (eliminates 4-5m handoff cliffs
        # that otherwise split every player into overlapping double-tracks during fast midfield pans!)
        trans_frames = set()
        for k in range(1, N):
            if anchor_tags[k][0] != anchor_tags[k - 1][0]:
                for d in range(-5, 6):
                    if 0 <= k + d < N:
                        trans_frames.add(k + d)
        if trans_frames:
            orig_H = [h.copy() if h is not None else None for h in H_p2i_list]
            kern = [1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0]
            rad = 3
            for k in sorted(trans_frames):
                if orig_H[k] is None:
                    continue
                acc = np.zeros((3, 3), dtype=np.float64)
                wsum = 0.0
                for j in range(-rad, rad + 1):
                    idx = k + j
                    if 0 <= idx < N and orig_H[idx] is not None:
                        w = kern[j + rad]
                        acc += orig_H[idx] * w
                        wsum += w
                if wsum > 0 and abs(acc[2, 2]) > 1e-8:
                    Hs_sm = acc / acc[2, 2]
                    if self._is_valid_homog(Hs_sm):
                        H_p2i_list[k] = Hs_sm
                        H_i2p_list[k] = np.linalg.inv(Hs_sm)

        # Painted Box-Line & Pitch-Line Assisted Refinement (2.5 Hz keyframes -> smoothly interpolated to 10 Hz!):
        # Snaps 18-yd boxes, 6-yd boxes, penalty arcs, halfway line & center circle onto real painted white lines,
        # fixing wide-angle barrel distortion & background tree-parallax drift across the entire 4K frame!
        k1_list = [self.lens_k1] * N
        line_refined = [False] * N
        ref_idxs = list(range(0, N, 4))
        if N > 1 and ref_idxs[-1] != N - 1:
            ref_idxs.append(N - 1)
        ref_H = {}
        ref_k1 = {}
        running_k1 = self.lens_k1 if abs(self.lens_k1) > 1e-6 else -0.06
        for ri in ref_idxs:
            if H_p2i_list[ri] is None:
                continue
            H_ref, k1_opt, lerr = refine_homog_with_pitch_lines(
                frames_bgr[ri], H_p2i_list[ri], self.L, self.W, self._line_pts,
                init_k1=running_k1, is_valid_fn=self._is_valid_homog,
            )
            if lerr < 12.0 and H_ref is not H_p2i_list[ri]:
                ref_H[ri] = H_ref
                ref_k1[ri] = k1_opt
                running_k1 = 0.5 * running_k1 + 0.5 * k1_opt
        if ref_H:
            r_sorted = sorted(ref_H.keys())
            for ri in r_sorted:
                H_p2i_list[ri] = ref_H[ri]
                H_i2p_list[ri] = np.linalg.inv(ref_H[ri])
                k1_list[ri] = ref_k1[ri]
                line_refined[ri] = True
            for k_idx in range(len(r_sorted) - 1):
                a, b = r_sorted[k_idx], r_sorted[k_idx + 1]
                if b - a <= 8:
                    Ha, Hb = ref_H[a], ref_H[b]
                    ka, kb = ref_k1[a], ref_k1[b]
                    for f in range(a + 1, b):
                        u = (f - a) / float(b - a)
                        Hm = Ha * (1.0 - u) + Hb * u
                        if abs(Hm[2, 2]) > 1e-8:
                            Hm /= Hm[2, 2]
                            if self._is_valid_homog(Hm):
                                H_p2i_list[f] = Hm
                                H_i2p_list[f] = np.linalg.inv(Hm)
                                k1_list[f] = ka * (1.0 - u) + kb * u
                                line_refined[f] = True
            k1_list = smooth_1d(k1_list, rad=2)

        # Run 3-tile high-recall YOLO11s (persons + sports ball) across visible pitch band!
        frame_raw_ppl = []
        frame_raw_balls = []
        for i, fr in enumerate(frames_bgr):
            Hi2p = H_i2p_list[i]
            Hp2i = H_p2i_list[i]
            if Hi2p is None:
                frame_raw_ppl.append([])
                frame_raw_balls.append([])
                continue
            anc_nm = anchor_tags[i][0]
            prim_cx = self.anchors[anc_nm]["cx"] if anc_nm in self.anchors else None
            sec_entry = None if line_refined[i] else (direct_sec.get(i) or direct_sec.get(i - 1))
            k1_cur = k1_list[i]
            fh_cur, fw_cur = fr.shape[:2]

            def _proj_pt(px_v, py_v):
                wx1, wy1 = self.px_to_pitch(px_v, py_v, Hi2p, fw_cur, fh_cur, k1_override=k1_cur)
                if sec_entry is not None and prim_cx is not None and wx1 is not None:
                    wx2, wy2 = self.px_to_pitch(px_v, py_v, sec_entry[0], fw_cur, fh_cur, k1_override=self.lens_k1)
                    return blend_multi_anchor_pitch(wx1, wy1, prim_cx, wx2, wy2, sec_entry[1], self.L, self.W)
                return wx1, wy1

            # Find vertical pixel span of visible pitch points in this frame
            grid_pts = []
            for gx in np.linspace(0, self.L, 11):
                for gy in np.linspace(0.0, self.W, 5):
                    p = self.pitch_to_px(gx, gy, Hp2i)
                    if p and -200 <= p[0] <= 4040 and -100 <= p[1] <= 2260:
                        grid_pts.append(p)
            if len(grid_pts) >= 4:
                y0 = max(0, int(min(p[1] for p in grid_pts)) - 140)
            else:
                y0 = 420
            fh, fw = fr.shape[:2]
            # Always cover down to the bottom edge (fh) so close near-wingers are never blindfolded!
            y1 = fh
            y0 = max(0, min(y0, max(0, fh - 400)))

            ch = max(min(400, fh), y1 - y0)
            # Split into 4 tight zoomed FAR-BAND tiles + 2 NEAR-BAND tiles scaled safely to frame dimensions
            far_h = min(ch, max(200, int(round(660 * (fh / 2160.0)))))
            ov_v = int(round(400 * (fh / 2160.0)))
            near_y0 = y0 + max(0, far_h - ov_v)
            near_h = max(0, y1 - near_y0)
            has_near = (near_h >= int(round(200 * (fh / 2160.0))))
            fw_t = max(256, int(round(1080 * (fw / 3840.0))))
            fw_step = max(1, (fw - fw_t) // 3)
            far_tiles = [
                (0,             y0, fw_t,          far_h, 1.5, False, True,  False, has_near),
                (fw_step,       y0, fw_t,          far_h, 1.5, True,  True,  False, has_near),
                (fw_step * 2,   y0, fw_t,          far_h, 1.5, True,  True,  False, has_near),
                (fw - fw_t,     y0, fw_t,          far_h, 1.5, True,  False, False, has_near),
            ]
            near_tiles = []
            if has_near:
                nw_t = max(512, int(round(2180 * (fw / 3840.0))))
                near_tiles = [
                    (0,         near_y0, nw_t, near_h, 1.0, False, True,  True, False),
                    (fw - nw_t, near_y0, nw_t, near_h, 1.0, True,  False, True, False),
                ]
            all_tiles = far_tiles + near_tiles
            crops = []
            for (tx, ty, tw, th, zsc, _, _, _, _) in all_tiles:
                sub = fr[ty:ty+th, tx:tx+tw]
                if zsc > 1.01:
                    sub = cv2.resize(sub, (0, 0), fx=zsc, fy=zsc, interpolation=cv2.INTER_CUBIC)
                crops.append(sub)
            # Lower predict floor to 0.14 for high-recall sports balls (person floor stays strict >= 0.34 below!)
            res = self.det.predict(crops, imgsz=1280, conf=0.14, classes=[0, 32], device=self.device, verbose=False)

            raw_ppl_boxes, balls = [], []
            for (tx, ty, tw, th, zsc, cut_l, cut_r, cut_t, cut_b), r in zip(all_tiles, res):
                if r.boxes is None:
                    continue
                boxes = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                clss = r.boxes.cls.cpu().numpy()
                for bi in range(len(boxes)):
                    bx0, by0, bx1, by1 = boxes[bi] / zsc
                    cf = float(confs[bi])
                    cl = int(clss[bi])
                    gx0, gy0, gx1, gy1 = bx0 + tx, by0 + ty, bx1 + tx, by1 + ty
                    bw, bh = gx1 - gx0, gy1 - gy0
                    if cl == 0:
                        # High-confidence person floor (0.34) enabled by zoomed far-band tiles!
                        if cf < 0.34 or bh < 20 or bh > 780 or bw < 9:
                            continue
                        # Drop boxes truncated against any internal horizontal OR vertical tile cut boundary
                        if (cut_l and bx0 <= 5) or (cut_r and bx1 >= tw - 5) or (cut_t and by0 <= 5) or (cut_b and by1 >= th - 5):
                            continue
                        fx, fy = 0.5 * (gx0 + gx1), gy1 - (0.02 * bh if bh >= 120 else 0.0)
                        dup = False
                        for p in raw_ppl_boxes:
                            pbw = p["gx1"] - p["gx0"]
                            pbh = p["gy1"] - p["gy0"]
                            ix0 = max(gx0, p["gx0"]); ix1 = min(gx1, p["gx1"])
                            iy0 = max(gy0, p["gy0"]); iy1 = min(gy1, p["gy1"])
                            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                            area_new, area_old = bw * bh, pbw * pbh
                            union = area_new + area_old - inter
                            iou = inter / max(1.0, union)
                            # Containment catches tile-seam half-body chops (e.g., near tile chopping GK legs at y=820!)
                            containment = inter / max(1.0, min(area_new, area_old))
                            dx_lim = max(36.0, 0.70 * max(bw, pbw))
                            dy_lim = max(44.0, 0.35 * max(bh, pbh))
                            if iou > 0.25 or containment > 0.62 or (abs(fx - p["fx"]) < dx_lim and abs(fy - p["fy"]) < dy_lim):
                                # Prefer the fuller body box over a tile-clipped partial body; otherwise higher confidence
                                if (area_new > 1.35 * area_old and cf >= 0.45) or (area_old <= 1.35 * area_new and cf > p["conf"]):
                                    p.update({"gx0": gx0, "gy0": gy0, "gx1": gx1, "gy1": gy1, "fx": fx, "fy": fy, "conf": cf})
                                dup = True
                                break
                        if not dup:
                            raw_ppl_boxes.append({"gx0": gx0, "gy0": gy0, "gx1": gx1, "gy1": gy1, "fx": fx, "fy": fy, "conf": cf})
                    elif cl == 32:
                        if cf < 0.14 or bw > 60 or bh > 60 or bw < 4 or bh < 4:
                            continue
                        bpx, bpy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
                        # Reject bright yellow/orange socks & cleats mistaken for a white match ball (inner core check)!
                        pad_x, pad_y = max(1, int(bw * 0.18)), max(1, int(bh * 0.18))
                        b_patch = fr[max(0, int(gy0) + pad_y):min(2160, int(gy1) - pad_y),
                                     max(0, int(gx0) + pad_x):min(3840, int(gx1) - pad_x)]
                        if b_patch.size >= 9:
                            bhsv = cv2.cvtColor(b_patch, cv2.COLOR_BGR2HSV)
                            b_warm = float(np.mean(((bhsv[:, :, 0] <= 38) | (bhsv[:, :, 0] >= 165)) & (bhsv[:, :, 1] >= 60) & (bhsv[:, :, 2] >= 100)))
                            if b_warm >= 0.22:
                                continue
                        if any(math.hypot(bpx - ob[0], bpy - ob[1]) < 22 for ob in balls):
                            continue
                        wx, wy = _proj_pt(bpx, bpy)
                        if wx is not None and -1.0 <= wx <= self.L + 1.0 and 0.5 <= wy <= self.W - 0.8:
                            balls.append((bpx, bpy, wx, wy, cf, bw, bh))

            # Bottom-occlusion foot recovery: when a rear player's legs are hidden behind a closer player's
            # body, recover their true ground-plane foot Y from head Y + perspective scale of the occluder!
            for ia, pa in enumerate(raw_ppl_boxes):
                bw_a = pa["gx1"] - pa["gx0"]
                bh_a = pa["gy1"] - pa["gy0"]
                best_fy = pa["fy"]
                for ib, pb in enumerate(raw_ppl_boxes):
                    if ia == ib:
                        continue
                    bh_b = pb["gy1"] - pb["gy0"]
                    if pb["gy1"] <= pa["gy1"] + 15.0 or bh_b < 45.0:
                        continue
                    ov_x = min(pa["gx1"], pb["gx1"]) - max(pa["gx0"], pb["gx0"])
                    if ov_x < 0.25 * bw_a:
                        continue
                    if not (pb["gy0"] - 0.15 * bh_b <= pa["gy1"] <= pb["gy1"]):
                        continue
                    if pa["gy0"] > pb["gy0"] + 0.25 * bh_b:
                        continue
                    ratio = max(0.75, min(0.98, 1.0 - (pb["gy0"] - pa["gy0"]) / max(150.0, pb["gy0"] - 320.0)))
                    if bh_a < 0.78 * bh_b * ratio:
                        rec_fy = min(pb["gy1"] - 8.0, pa["gy0"] + 0.86 * bh_b * ratio)
                        if rec_fy > best_fy:
                            best_fy = rec_fy
                pa["fy"] = best_fy

            ppl = []
            for p in raw_ppl_boxes:
                gx0, gy0, gx1, gy1 = p["gx0"], p["gy0"], p["gx1"], p["gy1"]
                fx, fy, cf = p["fx"], p["fy"], p["conf"]
                wx, wy = _proj_pt(fx, fy)
                if wx is None:
                    continue
                # Inside-pitch filter: allow goal-line GKs (wx up to +-3.5m inside goal mouth) while dropping far-side AR, benches & behind-net spectators!
                wy_min = 0.6 if self.color_mode == "orange_vs_blue" else 1.2
                wy_max = (self.W + 0.8) if self.color_mode == "orange_vs_blue" else (self.W - 2.0)
                in_goal_mouth = abs(wy - self.W * 0.5) <= 6.5
                x_pad = 3.5 if in_goal_mouth else 1.0
                if not (-x_pad <= wx <= self.L + x_pad and wy_min <= wy <= wy_max):
                    continue
                behind_goal_line = (wx < -0.35 or wx > self.L + 0.35)
                wx_c = max(0.0, min(self.L, wx))
                if wy > self.W - 0.3:
                    wy = self.W - 0.3
                gk_ev, rblu_ev = 0.0, 0.0
                if self.color_mode == "orange_vs_blue":
                    in_gk_box = (wx_c < 16.0 or wx_c > self.L - 16.0) and abs(wy - self.W * 0.5) <= 15.0
                    lev, dev, mv, gk_ev, rblu_ev = sample_orange_blue(fr, (gx0, gy0, gx1, gy1), allow_gk_yellow=in_gk_box)
                    if mv < 0:
                        continue  # skip yellow/cream referee & assistant referee
                    # Never accept non-GK spectators standing behind the goal line / inside the goal net!
                    if behind_goal_line and gk_ev < 0.12:
                        continue
                else:
                    if behind_goal_line and not (in_goal_mouth and -1.2 <= wx <= self.L + 1.2):
                        continue
                    lev, dev, mv = sample_light_dark(fr, (gx0, gy0, gx1, gy1))
                wx = wx_c
                ppl.append({
                    "gx0": gx0, "gy0": gy0, "gx1": gx1, "gy1": gy1,
                    "fx": fx, "fy": fy, "wx": wx, "wy": wy, "conf": cf,
                    "org": lev, "blu": dev, "v": mv, "gk": gk_ev, "rblu": rblu_ev,
                })

            # Reject false ball detections on players' white shorts/shirts/socks AND static turf stains!
            clean_balls = []
            for (bpx, bpy, wx, wy, cf, bw, bh) in balls:
                inside_body = False
                if cf < 0.65:
                    for p in ppl:
                        pbw = p["gx1"] - p["gx0"]
                        pbh = p["gy1"] - p["gy0"]
                        y_lim = 0.88 if cf < 0.48 else 0.80
                        if (p["gx0"] + 0.08 * pbw <= bpx <= p["gx1"] - 0.08 * pbw) and \
                           (p["gy0"] <= bpy <= p["gy0"] + y_lim * pbh):
                            inside_body = True
                            break
                if inside_body:
                    continue
                dp_near = min((math.hypot(p["wx"] - wx, p["wy"] - wy) for p in ppl), default=99.0)
                # Fast-reject against already-confirmed permanent ground stains on this pitch
                if cf < 0.72 and dp_near > 2.4 and any(
                    cnt_s >= 3 and math.hypot(wx - sx, wy - sy) <= 1.5
                    for sx, sy, cnt_s in self.known_stains
                ):
                    continue
                if is_static_turf_stain(frames_bgr, H_p2i_list, k1_list, i, wx, wy, bw, bh, cf, bpx=bpx, bpy=bpy, dp_nearest=dp_near):
                    if dp_near > 3.0:
                        merged_s = False
                        for si, (sx, sy, cnt_s) in enumerate(self.known_stains):
                            if math.hypot(wx - sx, wy - sy) <= 1.5:
                                nc = cnt_s + 1
                                self.known_stains[si] = ((sx * cnt_s + wx) / nc, (sy * cnt_s + wy) / nc, nc)
                                merged_s = True
                                break
                        if not merged_s:
                            self.known_stains.append((wx, wy, 1))
                    continue
                clean_balls.append((bpx, bpy, wx, wy, cf))
            balls = clean_balls

            # Mark isolated vs overlapping players for clean team color voting
            for ia, pa in enumerate(ppl):
                iso = True
                for ib, pb in enumerate(ppl):
                    if ia == ib: continue
                    ix0 = max(pa["gx0"], pb["gx0"]); ix1 = min(pa["gx1"], pb["gx1"])
                    iy0 = max(pa["gy0"], pb["gy0"]); iy1 = min(pa["gy1"], pb["gy1"])
                    if ix1 > ix0 and iy1 > iy0:
                        inter = (ix1 - ix0) * (iy1 - iy0)
                        area = max(1.0, (pa["gx1"] - pa["gx0"]) * (pa["gy1"] - pa["gy0"]))
                        if inter / area > 0.12:
                            iso = False; break
                pa["iso"] = iso

            frame_raw_ppl.append(ppl)
            frame_raw_balls.append(balls)

        # Back-purge early frames against permanent ground stains confirmed later in the clip/session
        confirmed_stains = [(sx, sy) for sx, sy, cnt_s in self.known_stains if cnt_s >= 3]
        if confirmed_stains:
            for fi_b in range(len(frame_raw_balls)):
                ppl_b = frame_raw_ppl[fi_b]
                kept_b = []
                for b in frame_raw_balls[fi_b]:
                    wx_b, wy_b, cf_b = b[2], b[3], b[4]
                    dp_b = min((math.hypot(p["wx"] - wx_b, p["wy"] - wy_b) for p in ppl_b), default=99.0)
                    if cf_b < 0.72 and dp_b > 2.4 and any(math.hypot(wx_b - sx, wy_b - sy) <= 1.5 for sx, sy in confirmed_stains):
                        continue
                    kept_b.append(b)
                frame_raw_balls[fi_b] = kept_b

        # Link players with team-aware persistent velocity memory (up to 2.5s occlusion memory!)
        tracks = []
        next_tid = 1
        for i in range(N):
            dets = frame_raw_ppl[i]
            pairs = []
            for di, p in enumerate(dets):
                det_is_org = (p["org"] >= 0.22 and p["org"] > p["blu"] * 0.8) if self.color_mode == "orange_vs_blue" else (p["org"] >= 0.25 and p["org"] > p["blu"])
                det_is_blu = (p["blu"] >= 0.35 and p["org"] < 0.10) if self.color_mode == "orange_vs_blue" else (p["blu"] >= 0.25 and p["org"] < 0.15)
                for ti, tk in enumerate(tracks):
                    dt = i - tk["last_f"]
                    # Maturity-scaled occlusion memory: brief <10f stubs cannot sleep 2.2s and steal another player!
                    max_dt = 25 if len(tk["pts"]) >= 10 else 8
                    if dt <= 0 or dt > max_dt:
                        continue
                    # Exponentially damped velocity projection prevents coasting ghosts far off-pitch
                    eff_t = sum(0.84 ** s for s in range(min(dt, 10)))
                    pred_x = tk["x"] + tk["vx"] * eff_t
                    pred_y = tk["y"] + tk["vy"] * eff_t
                    gate = 2.0 + 0.44 * min(dt, 7)
                    d = math.hypot(p["wx"] - pred_x, p["wy"] - pred_y)
                    # Strict team-consistency memory: forbid cross-team steals when both track & det have clear kit color!
                    pen = 0.0
                    if tk["w_sum"] >= 8.0 and (det_is_org or det_is_blu):
                        tk_org = tk["org_sum"] / tk["w_sum"]
                        tk_blu = tk["blu_sum"] / tk["w_sum"]
                        tk_is_org = (tk_org >= 0.20 and tk_org > tk_blu * 0.7)
                        tk_is_blu = (tk_blu >= 0.25 and tk_org < 0.12)
                        if (tk_is_org and det_is_blu) or (tk_is_blu and det_is_org):
                            pen = 6.0
                    if d + pen < gate:
                        pairs.append((d + pen, di, ti))
            pairs.sort(key=lambda x: x[0])
            used_d, used_t = set(), set()
            for d, di, ti in pairs:
                if di in used_d or ti in used_t:
                    continue
                p = dets[di]; tk = tracks[ti]
                dt = max(1, i - tk["last_f"])
                nvx = (p["wx"] - tk["x"]) / dt
                nvy = (p["wy"] - tk["y"]) / dt
                spd = math.hypot(nvx, nvy)
                if spd > 1.0:
                    nvx *= 1.0 / spd; nvy *= 1.0 / spd
                tk["vx"] = tk["vx"] * 0.6 + nvx * 0.4
                tk["vy"] = tk["vy"] * 0.6 + nvy * 0.4
                tk["x"] = tk["x"] * 0.25 + p["wx"] * 0.75
                tk["y"] = tk["y"] * 0.25 + p["wy"] * 0.75
                tk["last_f"] = i
                tk["pts"].append((i, tk["x"], tk["y"]))
                wc = 4.0 if p["iso"] else 0.25
                tk["org_sum"] += p["org"] * wc
                tk["blu_sum"] += p["blu"] * wc
                tk["gk_sum"] += p["gk"] * wc
                tk["rblu_sum"] += p["rblu"] * wc
                tk["v_sum"] += p["v"] * wc
                tk["w_sum"] += wc
                tk["conf_sum"] += p["conf"]
                used_d.add(di); used_t.add(ti)
            for di, p in enumerate(dets):
                if di in used_d: continue
                wc = 4.0 if p["iso"] else 0.25
                tracks.append({
                    "id": next_tid, "x": p["wx"], "y": p["wy"], "vx": 0.0, "vy": 0.0,
                    "last_f": i, "pts": [(i, p["wx"], p["wy"])],
                    "org_sum": p["org"] * wc, "blu_sum": p["blu"] * wc,
                    "gk_sum": p["gk"] * wc, "rblu_sum": p["rblu"] * wc,
                    "v_sum": p["v"] * wc, "w_sum": wc, "conf_sum": p["conf"],
                })
                next_tid += 1

        # Merge fragmented tracklets belonging to the SAME team (gap <= 15f = 1.5s)
        def _team_hint(tk_obj):
            if tk_obj["w_sum"] < 2.0:
                return 0
            la = tk_obj["org_sum"] / tk_obj["w_sum"]
            da = tk_obj["blu_sum"] / tk_obj["w_sum"]
            if self.color_mode == "orange_vs_blue":
                if la >= 0.22 and la > da * 0.8:
                    return 1
                if da >= 0.30 and la < 0.12:
                    return 2
            else:
                if la >= 0.25 and la > da * 0.9:
                    return 1
                if da >= 0.25 and la < 0.15:
                    return 2
            return 0

        tracks.sort(key=lambda tk: tk["pts"][0][0])
        merged = []
        for tk in tracks:
            if len(tk["pts"]) < 2: continue
            fs0, x0, y0 = tk["pts"][0]
            t_tk = _team_hint(tk)
            best_m, best_d = None, 3.8
            for m in merged:
                t_m = _team_hint(m)
                if t_tk != 0 and t_m != 0 and t_tk != t_m:
                    continue  # NEVER merge an Orange tracklet with a Blue tracklet!
                fe, xe, ye = m["pts"][-1]
                gap = fs0 - fe
                if 1 <= gap <= 15:
                    d = math.hypot(x0 - xe, y0 - ye)
                    if d < best_d and d <= 0.65 * gap + 1.5:
                        best_d, best_m = d, m
            if best_m is not None:
                best_m["pts"].extend(tk["pts"])
                best_m["org_sum"] += tk["org_sum"]
                best_m["blu_sum"] += tk["blu_sum"]
                best_m["gk_sum"] += tk["gk_sum"]
                best_m["rblu_sum"] += tk["rblu_sum"]
                best_m["v_sum"] += tk["v_sum"]
                best_m["w_sum"] += tk["w_sum"]
                best_m["conf_sum"] += tk["conf_sum"]
            else:
                merged.append(tk)

        good_tracks = []
        for tk in merged:
            mean_cf = tk["conf_sum"] / max(1, len(tk["pts"]))
            # Anti-flicker persistence bar: prevent stray <0.8s mid-pitch pop-in ghosts!
            min_len = 8 if mean_cf >= 0.65 else 10
            if len(tk["pts"]) < min_len or mean_cf < 0.42:
                continue
            xs_t = [p[1] for p in tk["pts"]]
            ys_t = [p[2] for p in tk["pts"]]
            med_x = float(np.median(xs_t))
            med_y = float(np.median(ys_t))
            rng = math.hypot(max(xs_t) - min(xs_t), max(ys_t) - min(ys_t))
            # Reject sideline bench substitutes, far-touchline Assistant Referee, & static corner flags/poles!
            rad50 = float(np.percentile([math.hypot(x - med_x, y - med_y) for x, y in zip(xs_t, ys_t)], 50))
            rad65 = float(np.percentile([math.hypot(x - med_x, y - med_y) for x, y in zip(xs_t, ys_t)], 65))
            d_cx = min(med_x, self.L - med_x)
            d_cy = min(med_y, self.W - med_y)
            if d_cx < 8.0 and d_cy < 10.0 and (rad65 < 1.2 or rad50 < 0.9):
                continue  # stationary corner flag / corner cone
            if (d_cx < 1.5 or d_cy < 2.2) and abs(med_y - self.W * 0.5) > 9.0 and rng < 2.2:
                continue  # stationary sideline / goal-line post or spectator (never touches GK near center)
            if self.color_mode == "orange_vs_blue":
                if med_y < 1.6 and max(ys_t) < 2.6:
                    continue  # far-side Assistant Referee hugging touchline
                if med_y > self.W + 0.2 or (max(ys_t) > self.W - 0.5 and rng < 3.0):
                    continue  # stationary off-pitch near-sideline sub
            else:
                if med_y > self.W - 4.0 or (max(ys_t) > self.W - 3.0 and rng < 6.0):
                    continue
            light_avg = tk["org_sum"] / max(1e-5, tk["w_sum"])
            dark_avg = tk["blu_sum"] / max(1e-5, tk["w_sum"])
            gk_avg = tk["gk_sum"] / max(1e-5, tk["w_sum"])
            rblu_avg = tk["rblu_sum"] / max(1e-5, tk["w_sum"])
            if self.color_mode == "orange_vs_blue":
                # Reject non-GK spectators standing behind/beside goalposts or inside the goal net!
                if (med_x < 2.2 or med_x > self.L - 2.2) and abs(med_y - self.W * 0.5) <= 7.5 and rad65 < 2.6 and gk_avg < 0.14:
                    continue
                if (med_x < 3.5 or med_x > self.L - 3.5) and rad65 < 0.65 and light_avg < 0.16 and rblu_avg < 0.20 and gk_avg < 0.15:
                    continue
                team = 1 if (light_avg >= 0.18 and light_avg > dark_avg * 0.65) else 2
            else:
                # Light team (White/Orange/Light = 1) vs Dark team (Blue/Navy/Black = 2)
                team = 1 if (light_avg >= 0.22 and light_avg > dark_avg * 0.85) else 2
            tk["team"] = team
            tk["med_x"] = med_x
            tk["med_y"] = med_y
            tk["mean_cf"] = mean_cf
            tk["gk_avg"] = gk_avg
            tk["is_gk"] = 0
            good_tracks.append(tk)

        # Deduplicate overlapping same-team tracks (including tracks overlapping a <=15f occlusion gap!)
        def _build_interp(pts_list):
            m = {f: (x, y) for f, x, y in pts_list}
            fs = sorted(m.keys())
            for k in range(len(fs) - 1):
                a, b = fs[k], fs[k + 1]
                if 1 < b - a <= 15:
                    xa, ya = m[a]; xb, yb = m[b]
                    for f in range(a + 1, b):
                        u = (f - a) / (b - a)
                        m[f] = (xa + (xb - xa) * u, ya + (yb - ya) * u)
            return m

        good_tracks.sort(key=lambda tk: -len(tk["pts"]))
        deduped = []
        for tk in good_tracks:
            by_f = {f: (x, y) for f, x, y in tk["pts"]}
            absorbed = False
            for keep in deduped:
                if keep["team"] != tk["team"]:
                    continue
                k_interp = keep["_interp"]
                common = [f for f in by_f if f in k_interp]
                if len(common) >= 4:
                    dists = [math.hypot(by_f[f][0] - k_interp[f][0], by_f[f][1] - k_interp[f][1]) for f in common]
                    close_n = sum(1 for d in dists if d < 2.1)
                    short_dup = (len(tk["pts"]) <= 26 and len(keep["pts"]) >= 2 * len(tk["pts"]) and
                                 len(common) / len(tk["pts"]) >= 0.72 and float(np.median(dists)) < 2.4)
                    if short_dup or (close_n >= 4 and (float(np.median(dists)) < 1.9 or close_n / len(common) >= 0.55)):
                        k_raw = keep["_by_f"]
                        for f, xy in by_f.items():
                            if f not in k_raw:
                                k_raw[f] = xy
                                keep["pts"].append((f, xy[0], xy[1]))
                        keep["pts"].sort(key=lambda p: p[0])
                        keep["_interp"] = _build_interp(keep["pts"])
                        absorbed = True
                        break
            if not absorbed:
                tk["_by_f"] = by_f
                tk["_interp"] = _build_interp(tk["pts"])
                deduped.append(tk)
        # Re-check stationary corner flags & behind-corner-walkway outsiders on evenly-spaced interpolated frames!
        good_tracks = []
        for tk in deduped:
            ixs = [xy[0] for xy in tk["_interp"].values()]
            iys = [xy[1] for xy in tk["_interp"].values()]
            imx, imy = float(np.median(ixs)), float(np.median(iys))
            irad65 = float(np.percentile([math.hypot(x - imx, y - imy) for x, y in zip(ixs, iys)], 65))
            if min(imx, self.L - imx) < 8.0 and min(imy, self.W - imy) < 10.0 and irad65 < 1.2:
                continue
            # Tracks trapped ENTIRELY inside an extreme far-corner pocket (<= 8.5m of goal line AND <= 9.0m of far touchline)
            # with small parallax/walkway drift (rad65 < 3.2m) are corner flags or behind-corner walkway bystanders!
            trapped_l = (max(ixs) <= 8.5 and max(iys) <= 9.0)
            trapped_r = (min(ixs) >= self.L - 8.5 and max(iys) <= 9.0)
            if (trapped_l or trapped_r) and irad65 < 3.2:
                continue
            good_tracks.append(tk)

        # Stitch handoff parallel tracks (when an anchor pan briefly runs old track A & new track B side-by-side)
        # Prevents sudden team-count spikes where the same player appears twice for 0.3-1.0s!
        good_tracks.sort(key=lambda tk: tk["pts"][0][0])
        stitched = []
        for tk in good_tracks:
            s_b, e_b = tk["pts"][0][0], tk["pts"][-1][0]
            best_prev, best_score = None, 5.2
            for prev in stitched:
                if prev["team"] != tk["team"]:
                    continue
                s_a, e_a = prev["pts"][0][0], prev["pts"][-1][0]
                # Tail-to-head overlap (1..12f) OR clean short gap (-10..0f) where A ends as B starts
                ov = e_a - s_b
                if not (-10 <= ov <= 12) or s_a >= s_b or e_a >= e_b:
                    continue
                if ov >= 0:
                    cmn = [f for f in range(s_b, e_a + 1) if f in prev["_interp"] and f in tk["_interp"]]
                    if not cmn:
                        continue
                    med_d = float(np.median([math.hypot(prev["_interp"][f][0] - tk["_interp"][f][0],
                                                        prev["_interp"][f][1] - tk["_interp"][f][1]) for f in cmn]))
                    # Check velocity alignment so two opposing runners crossing never merge
                    pa_fs = sorted(prev["_interp"].keys())
                    pb_fs = sorted(tk["_interp"].keys())
                    f_a0 = min(pa_fs, key=lambda f: abs(f - max(s_a, e_a - 6)))
                    f_b1 = min(pb_fs, key=lambda f: abs(f - min(e_b, s_b + 6)))
                    va = (prev["_interp"][e_a][0] - prev["_interp"][f_a0][0], prev["_interp"][e_a][1] - prev["_interp"][f_a0][1])
                    vb = (tk["_interp"][f_b1][0] - tk["_interp"][s_b][0], tk["_interp"][f_b1][1] - tk["_interp"][s_b][1])
                    na, nb = math.hypot(*va), math.hypot(*vb)
                    if na > 1.2 and nb > 1.2 and (va[0]*vb[0] + va[1]*vb[1]) / (na * nb) < 0.35:
                        continue
                    if med_d < best_score:
                        best_score, best_prev = med_d, prev
                else:
                    gap = s_b - e_a
                    d_end = math.hypot(tk["pts"][0][1] - prev["pts"][-1][1], tk["pts"][0][2] - prev["pts"][-1][2])
                    if d_end <= 0.85 * gap + 2.2 and d_end < best_score:
                        best_score, best_prev = d_end, prev
            if best_prev is not None:
                # Smoothly hand off at midpoint of any overlap so only ONE player exists on every frame
                s_a, e_a = best_prev["pts"][0][0], best_prev["pts"][-1][0]
                cut_f = (s_b + e_a) // 2 if e_a >= s_b else e_a
                new_pts = [p for p in best_prev["pts"] if p[0] <= cut_f] + [p for p in tk["pts"] if p[0] > cut_f]
                new_pts.sort(key=lambda p: p[0])
                best_prev["pts"] = new_pts
                best_prev["org_sum"] += tk["org_sum"]; best_prev["blu_sum"] += tk["blu_sum"]
                best_prev["gk_sum"] += tk["gk_sum"]; best_prev["rblu_sum"] += tk["rblu_sum"]
                best_prev["w_sum"] += tk["w_sum"]; best_prev["conf_sum"] += tk["conf_sum"]
                best_prev["gk_avg"] = best_prev["gk_sum"] / max(1e-5, best_prev["w_sum"])
                best_prev["med_x"] = float(np.median([p[1] for p in new_pts]))
                best_prev["med_y"] = float(np.median([p[2] for p in new_pts]))
                best_prev["_by_f"] = {f: (x, y) for f, x, y in new_pts}
                best_prev["_interp"] = _build_interp(new_pts)
            else:
                stitched.append(tk)
        good_tracks = stitched

        # Auto-tag Left GK & Right GK by goal corridor + GK jersey priority, stitching split GK tracklets!
        left_gk_team = int((clip_meta or {}).get("left_gk_team", 2))
        right_gk_team = int((clip_meta or {}).get("right_gk_team", 1))
        cy_mid = self.W * 0.5

        def _assign_side_gk(cands, team_id, is_left):
            if not cands:
                return
            # Primary GK: prefer distinct GK jersey (longest track), else closest to goal line
            primary = min(
                cands,
                key=lambda tk: (
                    0 if tk.get("gk_avg", 0.0) >= 0.15 else 1,
                    -len(tk["_interp"]) if tk.get("gk_avg", 0.0) >= 0.15 else (tk["med_x"] if is_left else -tk["med_x"]),
                ),
            )
            primary["is_gk"] = 1
            primary["team"] = team_id
            # Stitch any non-overlapping (<=6f overlap) GK-kit or 6-yard-box tracklets of the same keeper
            p_frames = set(primary["_interp"].keys())
            p_raw = {f: (x, y) for f, x, y in primary["pts"]}
            to_remove = set()
            for other in sorted(cands, key=lambda tk: -len(tk["_interp"])):
                if other is primary:
                    continue
                in_6yd = (other["med_x"] < 7.5 if is_left else other["med_x"] > self.L - 7.5) and abs(other["med_y"] - cy_mid) <= 7.0
                if other.get("gk_avg", 0.0) < 0.15 and not in_6yd:
                    continue
                o_frames = set(other["_interp"].keys())
                ov_fs = sorted(p_frames & o_frames)
                can_merge_ov = False
                if len(ov_fs) <= 6:
                    can_merge_ov = True
                else:
                    ov_d = float(np.median([
                        math.hypot(primary["_interp"][f][0] - other["_interp"][f][0],
                                   primary["_interp"][f][1] - other["_interp"][f][1])
                        for f in ov_fs
                    ]))
                    if ov_d < 4.5:
                        can_merge_ov = True
                if can_merge_ov:
                    for f, x, y in other["pts"]:
                        if f not in p_frames and f not in p_raw:
                            p_raw[f] = (x, y)
                            primary["pts"].append((f, x, y))
                    primary["pts"].sort(key=lambda q: q[0])
                    primary["_interp"] = _build_interp(primary["pts"])
                    p_frames = set(primary["_interp"].keys())
                    to_remove.add(other["id"])
            if to_remove:
                good_tracks[:] = [tk for tk in good_tracks if tk["id"] not in to_remove]
            # Suppress any stray clipped-leg non-GK clone sitting right on top of the tagged GK (< 2.4m)!
            if primary.get("gk_avg", 0.0) >= 0.15:
                p_map = primary["_interp"]
                drop_ids = set()
                for tk in good_tracks:
                    if tk is primary or tk["team"] != team_id or tk.get("is_gk", 0):
                        continue
                    kept_pts = [
                        pt for pt in tk["pts"]
                        if pt[0] not in p_map or math.hypot(pt[1] - p_map[pt[0]][0], pt[2] - p_map[pt[0]][1]) >= 2.4
                    ]
                    if len(kept_pts) < len(tk["pts"]):
                        if len(kept_pts) < 8:
                            drop_ids.add(tk["id"])
                        else:
                            tk["pts"] = kept_pts
                            tk["_by_f"] = {f: (x, y) for f, x, y in kept_pts}
                            tk["_interp"] = _build_interp(kept_pts)
                if drop_ids:
                    good_tracks[:] = [tk for tk in good_tracks if tk["id"] not in drop_ids]

        left_cands = [
            tk for tk in good_tracks
            if min(p[1] for p in tk["pts"]) < 16.0 and tk["med_x"] < 17.5 and max(p[1] for p in tk["pts"]) < 30.0 and abs(tk["med_y"] - cy_mid) <= 13.5
        ]
        _assign_side_gk(left_cands, left_gk_team, is_left=True)
        right_cands = [
            tk for tk in good_tracks
            if max(p[1] for p in tk["pts"]) > self.L - 16.0 and tk["med_x"] > self.L - 17.5 and min(p[1] for p in tk["pts"]) > self.L - 30.0 and abs(tk["med_y"] - cy_mid) <= 13.5
        ]
        _assign_side_gk(right_cands, right_gk_team, is_left=False)

        # Build per-frame player list with PER-FRAME simultaneous <= 11 cap (never drops early-clip players!)
        tk_priority = {tk["id"]: (tk["is_gk"] * 10000 + len(tk["pts"]) * 10 + tk["mean_cf"] * 20) for tk in good_tracks}
        frame_players = [[] for _ in range(N)]
        for tk in good_tracks:
            by_f = {f: (x, y) for f, x, y in tk["pts"]}
            fs = sorted(by_f.keys())
            for k in range(len(fs) - 1):
                a, b = fs[k], fs[k + 1]
                if 1 < b - a <= 15:
                    xa, ya = by_f[a]; xb, yb = by_f[b]
                    # Only bridge physically valid gaps (<= 10.5 m/s) so a stolen ID never creates a ghost streak
                    if math.hypot(xb - xa, yb - ya) / ((b - a) * 0.1) <= 10.5:
                        for f in range(a + 1, b):
                            u = (f - a) / (b - a)
                            by_f[f] = (xa + (xb - xa) * u, ya + (yb - ya) * u)
            fs_all = sorted(by_f.keys())
            xs = smooth_1d([by_f[f][0] for f in fs_all], rad=3 if tk["is_gk"] else 2)
            ys = smooth_1d([by_f[f][1] for f in fs_all], rad=3 if tk["is_gk"] else 2)
            if tk["is_gk"] and len(fs_all) >= 2:
                # Enforce physical GK velocity limit (<= 7.2 m/s) to eliminate box-edge homography jitters
                for k in range(1, len(fs_all)):
                    dt_f = max(1, fs_all[k] - fs_all[k - 1])
                    max_step = 0.72 * dt_f
                    dx = xs[k] - xs[k - 1]; dy = ys[k] - ys[k - 1]
                    d = math.hypot(dx, dy)
                    if d > max_step:
                        xs[k] = xs[k - 1] + dx * (max_step / d)
                        ys[k] = ys[k - 1] + dy * (max_step / d)
            for idx, f in enumerate(fs_all):
                frame_players[f].append([
                    tk["id"], tk["team"], tk["is_gk"],
                    round(max(0.0, min(self.L, xs[idx])), 2),
                    round(max(0.0, min(self.W, ys[idx])), 2),
                ])

        # Enforce strict <= 11 per team simultaneously on every frame
        for f in range(N):
            o_f = sorted([p for p in frame_players[f] if p[1] == 1], key=lambda p: -tk_priority.get(p[0], 0))[:11]
            b_f = sorted([p for p in frame_players[f] if p[1] == 2], key=lambda p: -tk_priority.get(p[0], 0))[:11]
            frame_players[f] = o_f + b_f

        # Physics + Player-Coupled Ball Trajectory Solver (zero mid-air zigzags + occluded goal/pass completion!)
        ball_by_f = solve_physics_ball_trajectory(frame_raw_balls, frame_players, self.L, self.W, clip_meta=clip_meta)

        # Compute real spatial tactical summary metrics across the clip!
        summary = self._compute_tactical_summary(frame_players, ball_by_f, clip_meta)

        out_frames = []
        for i in range(N):
            out_frames.append({
                "t": round(i / target_fps, 2),
                "p": frame_players[i],
                "b": ball_by_f.get(i),
            })

        result = {
            "fps": target_fps,
            "pitch_length": round(self.L, 2),
            "pitch_width": round(self.W, 2),
            "frames_total": N,
            "ball_frames": len(ball_by_f),
            "orange_tracks": sum(1 for tk in good_tracks if tk["team"] == 1),
            "blue_tracks": sum(1 for tk in good_tracks if tk["team"] == 2),
            "summary": summary,
            "frames": out_frames,
        }
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        json.dump(result, open(out_json, "w"), separators=(",", ":"))

        # Optional visual verification image (midpoint frame with projected pitch lines + tracked players!)
        if verify_jpg and N > 0:
            mid_i = N // 2
            self._render_verify(frames_bgr[mid_i], H_p2i_list[mid_i], frame_players[mid_i],
                                ball_by_f.get(mid_i), anchor_tags[mid_i], mid_i / target_fps, verify_jpg)

        print(f"DONE {os.path.basename(out_json)} in {time.time()-t0:.1f}s | {N}f@{target_fps:.0f}fps | "
              f"Orange={result['orange_tracks']} Blue={result['blue_tracks']} | Ball={len(ball_by_f)}/{N}f | "
              f"zone={summary['active_zone']}", flush=True)
        return result

    def _compute_tactical_summary(self, frame_players, ball_by_f, clip_meta):
        # Analyze spatial shape in the key action window (middle-to-late 50% of clip)
        N = len(frame_players)
        w0, w1 = int(N * 0.25), max(int(N * 0.25) + 1, int(N * 0.85))
        all_xs = [p[3] for f in range(w0, w1) for p in frame_players[f]]
        mean_x = float(np.mean(all_xs)) if all_xs else self.L * 0.5
        if mean_x < self.L * 0.38:
            zone = "Left Final Third"
        elif mean_x > self.L * 0.62:
            zone = "Right Final Third"
        else:
            zone = "Midfield Transition"

        o_lens, o_wids, b_lens, b_wids = [], [], [], []
        o_cnts, b_cnts = [], []
        o_box_max, b_box_max = 0, 0
        o_def_line, b_def_line = [], []

        for f in range(w0, w1):
            op = [p for p in frame_players[f] if p[1] == 1 and p[2] == 0]
            bp = [p for p in frame_players[f] if p[1] == 2 and p[2] == 0]
            o_cnts.append(len(op)); b_cnts.append(len(bp))
            if len(op) >= 3:
                xs = sorted(p[3] for p in op); ys = [p[4] for p in op]
                o_lens.append(xs[-1] - xs[0]); o_wids.append(max(ys) - min(ys))
                # Deepest defender depends on which side the action is on
                o_def_line.append(xs[0] if mean_x < self.L * 0.5 else (self.L - xs[-1]))
            if len(bp) >= 3:
                xs = sorted(p[3] for p in bp); ys = [p[4] for p in bp]
                b_lens.append(xs[-1] - xs[0]); b_wids.append(max(ys) - min(ys))
                b_def_line.append(xs[0] if mean_x < self.L * 0.5 else (self.L - xs[-1]))
            # Penalty box presence (either box!)
            cy_mid = self.W * 0.5
            ob = sum(1 for p in op if (p[3] <= 17.5 or p[3] >= self.L - 17.5) and abs(p[4] - cy_mid) <= 20.5)
            bb = sum(1 for p in bp if (p[3] <= 17.5 or p[3] >= self.L - 17.5) and abs(p[4] - cy_mid) <= 20.5)
            o_box_max = max(o_box_max, ob); b_box_max = max(b_box_max, bb)

        o_len = round(float(np.median(o_lens)), 1) if o_lens else 0.0
        o_wid = round(float(np.median(o_wids)), 1) if o_wids else 0.0
        b_len = round(float(np.median(b_lens)), 1) if b_lens else 0.0
        b_wid = round(float(np.median(b_wids)), 1) if b_wids else 0.0
        o_avg = round(float(np.mean(o_cnts)), 1) if o_cnts else 0.0
        b_avg = round(float(np.mean(b_cnts)), 1) if b_cnts else 0.0

        home_nm = (clip_meta or {}).get("home_name", "Orange")
        away_nm = (clip_meta or {}).get("away_name", "Blue")
        att_team = (clip_meta or {}).get("team", home_nm)
        def_team = away_nm if att_team == home_nm else home_nm
        att_is_home = (att_team == home_nm)
        att_box = o_box_max if att_is_home else b_box_max
        def_box = b_box_max if att_is_home else o_box_max
        def_line_m = round(float(np.median(b_def_line if att_is_home else o_def_line)), 1) if (b_def_line if att_is_home else o_def_line) else 0.0
        att_wid = o_wid if att_is_home else b_wid
        def_len = b_len if att_is_home else o_len

        good_notes = []
        imp_notes = []
        if att_wid >= 34.0:
            good_notes.append(f"{att_team} stretched the pitch wide ({att_wid:.0f}m width), pulling {def_team}'s back line horizontally to open central/half-space channels.")
        else:
            good_notes.append(f"{att_team} attacked with compact support ({att_wid:.0f}m width), keeping short combination distances around the ball.")
        if att_box >= 3:
            good_notes.append(f"Strong box occupation: {att_team} committed up to {att_box} runners into the penalty area against {def_box} {def_team} defenders.")
        else:
            good_notes.append(f"Direct vertical penetration into the {zone.lower()} ({att_box} {att_team} vs {def_box} {def_team} inside the box).")

        if def_line_m >= 18.0:
            imp_notes.append(f"{def_team} held a high defensive line (~{def_line_m:.0f}m from goal), leaving exploitable space in behind for pacey runs.")
        elif def_line_m > 0:
            imp_notes.append(f"{def_team} dropped deep (~{def_line_m:.0f}m from goal); stepping the midfield screen closer can cut off edge-of-box shots.")
        if def_len >= 28.0:
            imp_notes.append(f"{def_team}'s block stretched vertically to {def_len:.0f}m between deepest defender and forwards — tightening vertical compactness closes pockets between the lines.")
        else:
            imp_notes.append(f"Watch weak-side tracking on transitions: {def_team} maintained a {def_len:.0f}m vertical block, so ball-side shifting must not leave the far post unmarked.")

        return {
            "active_zone": zone,
            "mean_x": round(mean_x, 1),
            "orange_avg": o_avg, "blue_avg": b_avg,
            "orange_compact": [o_len, o_wid],
            "blue_compact": [b_len, b_wid],
            "orange_box_peak": o_box_max,
            "blue_box_peak": b_box_max,
            "def_line_m": def_line_m,
            "attack_notes": good_notes,
            "defense_notes": imp_notes,
        }

    def _render_verify(self, fr, Hp2i, players, ball, atag, t_sec, out_jpg):
        im = fr.copy()
        if Hp2i is not None:
            def seg(p1, p2, col=(0, 255, 255), lw=2):
                a, b = self.pitch_to_px(*p1, Hp2i), self.pitch_to_px(*p2, Hp2i)
                if a and b:
                    cv2.line(im, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, lw)
            L, W = self.L, self.W
            seg((0, 0), (L, 0)); seg((0, W), (L, W)); seg((0, 0), (0, W)); seg((L, 0), (L, W))
            seg((L/2, 0), (L/2, W), (0, 255, 0), 2)
            for gx, dx in [(0.0, 1.0), (L, -1.0)]:
                cy_v = W * 0.5
                seg((gx, cy_v-20.16), (gx+dx*16.5, cy_v-20.16))
                seg((gx, cy_v+20.16), (gx+dx*16.5, cy_v+20.16))
                seg((gx+dx*16.5, cy_v-20.16), (gx+dx*16.5, cy_v+20.16))
            for pid, tm, is_gk, wx, wy in players:
                pt = self.pitch_to_px(wx, wy, Hp2i)
                if not pt: continue
                col = (0, 130, 255) if tm == 1 else (255, 140, 30)  # BGR Orange vs Blue
                if is_gk: col = (0, 255, 255)
                cx, cy = int(round(pt[0])), int(round(pt[1]))
                cv2.circle(im, (cx, cy), 14, col, 4)
                cv2.putText(im, f"{'GK' if is_gk else ('O' if tm==1 else 'B')}{pid}", (cx - 16, cy - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)
            if ball:
                bp = self.pitch_to_px(ball[0], ball[1], Hp2i)
                if bp:
                    cv2.circle(im, (int(round(bp[0])), int(round(bp[1]))), 14, (0, 255, 255), 4)
        # Draw mini 2D tactical radar in top-right corner!
        rw, rh = 380, 255
        radar = np.full((rh, rw, 3), (38, 92, 24), dtype=np.uint8)
        cv2.rectangle(radar, (12, 12), (rw-12, rh-12), (220, 220, 220), 2)
        cv2.line(radar, (rw//2, 12), (rw//2, rh-12), (220, 220, 220), 1)
        def to_r(wx, wy):
            return int(12 + (wx / self.L) * (rw - 24)), int(12 + (wy / self.W) * (rh - 24))
        for pid, tm, is_gk, wx, wy in players:
            rx, ry = to_r(wx, wy)
            col = (0, 130, 255) if tm == 1 else (255, 140, 30)
            cv2.circle(radar, (rx, ry), 7 if not is_gk else 9, col, -1)
            cv2.circle(radar, (rx, ry), 7 if not is_gk else 9, (255, 255, 255), 2 if is_gk else 1)
        if ball:
            rx, ry = to_r(ball[0], ball[1])
            cv2.circle(radar, (rx, ry), 5, (0, 255, 255), -1)

        out = cv2.resize(im, (1440, 810))
        out[16:16+rh, 1440-16-rw:1440-16] = radar
        cv2.putText(out, f"t={t_sec:.1f}s anchor={atag[0]}({atag[1]}) P={len(players)} B={ball}", (18, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imwrite(out_jpg, out, [cv2.IMWRITE_JPEG_QUALITY, 86])


def main():
    raw_mp4 = sys.argv[1]
    calib_json = sys.argv[2]
    stats_json = sys.argv[3]
    out_dir = sys.argv[4]
    only_arg = sys.argv[5] if len(sys.argv) > 5 else "all"
    verify_dir = sys.argv[6] if len(sys.argv) > 6 else None

    only_ids = None if only_arg == "all" else set(int(x) for x in only_arg.split(","))
    stats = json.load(open(stats_json))
    tracker = FullPitchTracker(calib_json)

    t0 = time.time()
    is_dir = os.path.isdir(raw_mp4)
    home_nm = stats.get("home_team", {}).get("name", "Orange")
    away_nm = stats.get("away_team", {}).get("name", "Blue")
    for h in stats["highlights"]:
        cid = h["id"]
        if only_ids is not None and cid not in only_ids:
            continue
        out_j = os.path.join(out_dir, f"tactics_{cid:02d}.json")
        v_jpg = os.path.join(verify_dir, f"verify_hl_{cid:02d}.jpg") if verify_dir else None
        meta = dict(h)
        meta.setdefault("home_name", home_nm)
        meta.setdefault("away_name", away_nm)
        if is_dir:
            clip_p = os.path.join(raw_mp4, h["filename"])
            dur = float(h["end"]) - float(h["start"])
            tracker.track_clip(clip_p, 0.0, dur, out_j, target_fps=10.0, clip_meta=meta, verify_jpg=v_jpg)
        else:
            tracker.track_clip(raw_mp4, h["start"], h["end"], out_j, target_fps=10.0, clip_meta=meta, verify_jpg=v_jpg)
    print(f"=== ALL REQUESTED MATCH CLIPS COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
