#!/usr/bin/env python3
"""
gk_biomechanics.py — Physically Constrained Rigid-Bone Human Skeleton Filter
Eliminates continuous skeleton expansion/compression and "ball collapse" artifacts
from monocular 3D pose estimation by enforcing real human anatomy:

  1. Invariant Rigid Bone Lengths (1.76m goalkeeper anthropometric model):
       - Torso (pelvis -> neck):   0.54 m
       - Head  (neck -> head):     0.22 m
       - Shoulder half-width:      0.19 m  (0.38 m biacromial breadth — never collapses!)
       - Hip half-width:           0.11 m  (0.22 m pelvis breadth — never collapses!)
       - Upper arm (shld -> elb):  0.30 m
       - Forearm   (elb -> hand):  0.27 m
       - Thigh     (hip -> knee):  0.43 m
       - Shin      (knee -> foot): 0.42 m
  2. Orthonormal Torso Frame (T_up, T_right, T_fwd) so shoulders & hips stay
     anatomically perpendicular to the spine and never flatten into a ball.
  3. Temporal Angular-Velocity Clamping + Normalized Bone-Direction Smoothing
     (SLERP-style unit vector smoothing so rotating limbs NEVER shrink toward pelvis!).
  4. Physical Joint-Angle Limits:
       - Neck tilt <= 38 deg from spine axis (head never sinks into chest/stomach)
       - Knee flexion clamped strictly to anatomical range [40 deg .. 180 deg]
         (shin bends backward only, never hyper-extends forward or folds through thigh)
       - Hip lift clamped (thigh never folds backwards inside torso)
       - Elbow flexion >= 35 deg (hands can tuck to chest for catches without collapsing)
  5. Rigid-Body Ground Contact Preservation:
       - Translates the rigid skeleton vertically so lowest joint clears turf (Z >= 0.04m)
         without ever squishing legs or compressing height!
"""
import glob
import json
import math
import os
import sys
import numpy as np

JOINTS = [
    "head", "neck", "pelvis",
    "l_shld", "l_elbow", "l_hand",
    "r_shld", "r_elbow", "r_hand",
    "l_hip", "l_knee", "l_foot",
    "r_hip", "r_knee", "r_foot",
]

# Fixed anthropometric bone lengths (meters, ~1.76m adult GK)
BONE_LEN = {
    "torso": 0.54,
    "neck_head": 0.22,
    "half_shld": 0.19,
    "half_hip": 0.11,
    "uarm": 0.30,
    "farm": 0.27,
    "thigh": 0.43,
    "shin": 0.42,
}

BONE_CHECKS = [
    ("pelvis", "neck", BONE_LEN["torso"]),
    ("neck", "head", BONE_LEN["neck_head"]),
    ("neck", "l_shld", BONE_LEN["half_shld"]),
    ("neck", "r_shld", BONE_LEN["half_shld"]),
    ("l_shld", "l_elbow", BONE_LEN["uarm"]),
    ("l_elbow", "l_hand", BONE_LEN["farm"]),
    ("r_shld", "r_elbow", BONE_LEN["uarm"]),
    ("r_elbow", "r_hand", BONE_LEN["farm"]),
    ("pelvis", "l_hip", BONE_LEN["half_hip"]),
    ("pelvis", "r_hip", BONE_LEN["half_hip"]),
    ("l_hip", "l_knee", BONE_LEN["thigh"]),
    ("l_knee", "l_foot", BONE_LEN["shin"]),
    ("r_hip", "r_knee", BONE_LEN["thigh"]),
    ("r_knee", "r_foot", BONE_LEN["shin"]),
]


def _unit(v, fallback):
    n = float(np.linalg.norm(v))
    if n < 1e-6 or not math.isfinite(n):
        return np.array(fallback, dtype=np.float64)
    return v / n


def _clamp_angle_to_cone(vec, axis, max_deg):
    """Clamp unit vector `vec` so angle(vec, axis) <= max_deg."""
    vec = _unit(vec, axis)
    axis = _unit(axis, (0.0, 0.0, 1.0))
    c = float(np.clip(np.dot(vec, axis), -1.0, 1.0))
    min_c = math.cos(math.radians(max_deg))
    if c >= min_c:
        return vec
    perp = vec - c * axis
    pn = float(np.linalg.norm(perp))
    if pn < 1e-6:
        # Pick any stable perpendicular
        cand = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        perp = np.cross(axis, cand)
        pn = float(np.linalg.norm(perp))
    perp /= pn
    return _unit(min_c * axis + math.sin(math.radians(max_deg)) * perp, axis)


def _clamp_step_angle(prev_u, cur_u, max_step_deg):
    """Limit per-frame angular jump of a bone direction vector."""
    if prev_u is None:
        return cur_u
    c = float(np.clip(np.dot(prev_u, cur_u), -1.0, 1.0))
    ang = math.degrees(math.acos(c))
    if ang <= max_step_deg:
        return cur_u
    # SLERP from prev_u toward cur_u by max_step_deg
    t = max_step_deg / ang
    th = math.radians(ang)
    s = math.sin(th)
    if s < 1e-6:
        return prev_u
    w0 = math.sin((1.0 - t) * th) / s
    w1 = math.sin(t * th) / s
    return _unit(w0 * prev_u + w1 * cur_u, prev_u)


def _smooth_unit_seq(seq, rad=2):
    """Smooth a sequence of 3D unit vectors on the sphere (zero length shrinkage!)."""
    n = len(seq)
    out = []
    for i in range(n):
        acc = np.zeros(3, dtype=np.float64)
        for k in range(max(0, i - rad), min(n, i + rad + 1)):
            wt = rad + 1 - abs(k - i)
            acc += seq[k] * wt
        out.append(_unit(acc, seq[i]))
    return out


def _unpack_j(flat_j):
    d = {}
    for idx, jn in enumerate(JOINTS):
        d[jn] = np.array([flat_j[3 * idx], flat_j[3 * idx + 1], flat_j[3 * idx + 2]], dtype=np.float64)
    return d


def _pack_j(d):
    flat = []
    for jn in JOINTS:
        v = d[jn]
        flat.extend([round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3)])
    return flat


def measure_skeleton_stats(frames):
    """Compute bone-length error (cm), torso compression min, and shoulder-width collapse min."""
    rel_errs = []
    torso_lens = []
    shld_lens = []
    min_head_pel = 9.9
    for fr in frames:
        j = _unpack_j(fr["j"])
        for a, b, L_ref in BONE_CHECKS:
            L = float(np.linalg.norm(j[b] - j[a]))
            rel_errs.append(abs(L - L_ref) * 100.0)
        torso_lens.append(float(np.linalg.norm(j["neck"] - j["pelvis"])))
        shld_lens.append(float(np.linalg.norm(j["r_shld"] - j["l_shld"])))
        min_head_pel = min(min_head_pel, float(np.linalg.norm(j["head"] - j["pelvis"])))
    return {
        "mean_bone_err_cm": round(float(np.mean(rel_errs)), 2) if rel_errs else 0.0,
        "max_bone_err_cm": round(float(np.max(rel_errs)), 2) if rel_errs else 0.0,
        "min_torso_m": round(min(torso_lens), 3) if torso_lens else 0.0,
        "max_torso_m": round(max(torso_lens), 3) if torso_lens else 0.0,
        "min_shld_m": round(min(shld_lens), 3) if shld_lens else 0.0,
        "min_head_pel_m": round(min_head_pel, 3),
    }


def enforce_human_biomechanics(frames, fps=30.0):
    """
    Enforce rigid-bone Forward Kinematics + human joint limits + anti-collapse constraints
    across an entire sequence of `frames` (mutates `fr["j"]` in-place and returns stats).
    """
    N = len(frames)
    if N == 0:
        return {}

    # 1. Extract raw unit bone directions + pelvis Z height for every frame
    keys = [
        "t_up", "t_right", "head_dir",
        "l_uarm", "l_farm", "r_uarm", "r_farm",
        "l_thigh", "l_shin", "r_thigh", "r_shin",
    ]
    raw_dirs = {k: [] for k in keys}
    pel_z_raw = []
    pel_xy_raw = []

    prev_t_up = np.array([0.0, 0.0, 1.0])
    prev_t_right = np.array([1.0, 0.0, 0.0])

    for i in range(N):
        j = _unpack_j(frames[i]["j"])
        pel = j["pelvis"]
        pel_z_raw.append(float(pel[2]))
        pel_xy_raw.append((float(pel[0]), float(pel[1])))

        # Spine axis (pelvis -> neck); guard against collapsed raw torso (< 0.12m)
        v_sp = j["neck"] - pel
        t_up = _unit(v_sp, prev_t_up) if np.linalg.norm(v_sp) >= 0.12 else prev_t_up.copy()

        # Right axis (l_shld -> r_shld blended with l_hip -> r_hip), orthogonalized to t_up
        v_sh = j["r_shld"] - j["l_shld"]
        v_hp = j["r_hip"] - j["l_hip"]
        v_r = v_sh if np.linalg.norm(v_sh) >= 0.10 else (v_hp if np.linalg.norm(v_hp) >= 0.06 else prev_t_right)
        # Keep sign consistent with previous frame to prevent 180-deg left/right flip glitches
        if np.dot(v_r, prev_t_right) < -0.25:
            v_r = -v_r
        v_r_orth = v_r - np.dot(v_r, t_up) * t_up
        t_right = _unit(v_r_orth, prev_t_right)
        # Re-orthogonalize cleanly
        t_fwd = _unit(np.cross(t_up, t_right), (0.0, 1.0, 0.0))
        t_right = _unit(np.cross(t_fwd, t_up), prev_t_right)

        prev_t_up = t_up
        prev_t_right = t_right

        # Head direction (neck -> head), fallback to t_up
        v_hd = j["head"] - j["neck"]
        hd = _unit(v_hd, t_up) if np.linalg.norm(v_hd) >= 0.06 else t_up.copy()
        hd = _clamp_angle_to_cone(hd, t_up, 38.0)

        # Limb directions with anatomical fallbacks if raw joint collapsed onto parent
        def limb_dir(a, b, fb):
            v = j[b] - j[a]
            return _unit(v, fb) if np.linalg.norm(v) >= 0.07 else _unit(fb, (0.0, 0.0, -1.0))

        lu = limb_dir("l_shld", "l_elbow", -0.35 * t_right - 0.85 * t_up + 0.20 * t_fwd)
        lf = limb_dir("l_elbow", "l_hand", lu)
        ru = limb_dir("r_shld", "r_elbow",  0.35 * t_right - 0.85 * t_up + 0.20 * t_fwd)
        rf = limb_dir("r_elbow", "r_hand", ru)

        lt = limb_dir("l_hip", "l_knee", -0.18 * t_right - 0.95 * t_up + 0.15 * t_fwd)
        ls = limb_dir("l_knee", "l_foot", -t_up)
        rt = limb_dir("r_hip", "r_knee",  0.18 * t_right - 0.95 * t_up + 0.15 * t_fwd)
        rs = limb_dir("r_knee", "r_foot", -t_up)

        raw_dirs["t_up"].append(t_up)
        raw_dirs["t_right"].append(t_right)
        raw_dirs["head_dir"].append(hd)
        raw_dirs["l_uarm"].append(lu)
        raw_dirs["l_farm"].append(lf)
        raw_dirs["r_uarm"].append(ru)
        raw_dirs["r_farm"].append(rf)
        raw_dirs["l_thigh"].append(lt)
        raw_dirs["l_shin"].append(ls)
        raw_dirs["r_thigh"].append(rt)
        raw_dirs["r_shin"].append(rs)

    # 2. Temporal angular-velocity clamping + spherical unit-vector smoothing (ZERO bone shrinkage!)
    max_step = {
        "t_up": 14.0, "t_right": 16.0, "head_dir": 18.0,
        "l_uarm": 26.0, "l_farm": 30.0, "r_uarm": 26.0, "r_farm": 30.0,
        "l_thigh": 22.0, "l_shin": 26.0, "r_thigh": 22.0, "r_shin": 26.0,
    }
    smooth_dirs = {}
    for k in keys:
        clamped = []
        prev = None
        for v in raw_dirs[k]:
            cv = _clamp_step_angle(prev, v, max_step[k])
            clamped.append(cv)
            prev = cv
        rad = 3 if k in ("t_up", "t_right", "head_dir") else 2
        smooth_dirs[k] = _smooth_unit_seq(clamped, rad=rad)

    # Smooth pelvis height gently too
    pel_z_sm = []
    for i in range(N):
        s = w = 0.0
        for k in range(max(0, i - 2), min(N, i + 3)):
            wt = 3 - abs(k - i)
            s += pel_z_raw[k] * wt
            w += wt
        pel_z_sm.append(s / w)

    # 3. Reconstruct EVERY frame with EXACT RIGID-BONE FORWARD KINEMATICS + Anatomical Joint Limits!
    for i in range(N):
        t_up = smooth_dirs["t_up"][i]
        t_right_raw = smooth_dirs["t_right"][i]
        # Exact orthonormal torso frame (T_up, T_right, T_fwd)
        t_right = _unit(t_right_raw - np.dot(t_right_raw, t_up) * t_up, (1.0, 0.0, 0.0))
        t_fwd = _unit(np.cross(t_up, t_right), (0.0, 1.0, 0.0))
        t_right = _unit(np.cross(t_fwd, t_up), (1.0, 0.0, 0.0))

        # Head within 38 deg of torso up
        hd = _clamp_angle_to_cone(smooth_dirs["head_dir"][i], t_up, 38.0)

        # Arms: elbow angle >= 35 deg (dot(uarm, farm) >= -0.82 => cannot fold completely back into shoulder)
        lu = smooth_dirs["l_uarm"][i]
        lf = _clamp_angle_to_cone(smooth_dirs["l_farm"][i], lu, 142.0)
        ru = smooth_dirs["r_uarm"][i]
        rf = _clamp_angle_to_cone(smooth_dirs["r_farm"][i], ru, 142.0)

        # Legs:
        #   - Thigh cannot fold backwards through spine (max 135 deg from -t_up, and keep generally away from spine)
        #   - Shin knee flexion: natural range is [45 deg .. 180 deg] (angle between thigh & shin <= 135 deg)
        #   - Prevent hyper-extension backward-forward flip: knee bends toward -t_fwd (heel goes behind knee, never front!)
        def constrain_leg(th_dir, sh_dir, side_sign):
            # Clamp thigh within 130 deg of downward spine (-t_up)
            th = _clamp_angle_to_cone(th_dir, -t_up, 130.0)
            # Clamp shin within 130 deg of thigh (min knee angle = 50 deg, never collapses heel into hip!)
            sh = _clamp_angle_to_cone(sh_dir, th, 130.0)
            # Check knee hinge direction: disallow obvious forward hyperextension (> 12 deg forward of thigh)
            # Project shin onto plane perpendicular to t_right to check forward vs backward bend
            bend = sh - float(np.dot(sh, th)) * th
            if np.linalg.norm(bend) > 0.22:
                # Forward vector relative to leg: cross(t_right, -th) points forward
                leg_fwd = _unit(np.cross(t_right, -th), t_fwd)
                fwd_comp = float(np.dot(bend, leg_fwd))
                if fwd_comp > 0.20:
                    # Reflect illegal forward hyper-extension gently back toward straight leg
                    sh = _unit(sh - (fwd_comp - 0.08) * leg_fwd, th)
            return th, sh

        lt, ls = constrain_leg(smooth_dirs["l_thigh"][i], smooth_dirs["l_shin"][i], -1.0)
        rt, rs = constrain_leg(smooth_dirs["r_thigh"][i], smooth_dirs["r_shin"][i], +1.0)

        # Forward Kinematics from local pelvis = (0, 0, 0)
        pel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        neck = pel + BONE_LEN["torso"] * t_up
        head = neck + BONE_LEN["neck_head"] * hd

        l_shld = neck - BONE_LEN["half_shld"] * t_right
        r_shld = neck + BONE_LEN["half_shld"] * t_right
        l_elbow = l_shld + BONE_LEN["uarm"] * lu
        l_hand = l_elbow + BONE_LEN["farm"] * lf
        r_elbow = r_shld + BONE_LEN["uarm"] * ru
        r_hand = r_elbow + BONE_LEN["farm"] * rf

        l_hip = pel - BONE_LEN["half_hip"] * t_right
        r_hip = pel + BONE_LEN["half_hip"] * t_right
        l_knee = l_hip + BONE_LEN["thigh"] * lt
        l_foot = l_knee + BONE_LEN["shin"] * ls
        r_knee = r_hip + BONE_LEN["thigh"] * rt
        r_foot = r_knee + BONE_LEN["shin"] * rs

        skel = {
            "head": head, "neck": neck, "pelvis": pel,
            "l_shld": l_shld, "l_elbow": l_elbow, "l_hand": l_hand,
            "r_shld": r_shld, "r_elbow": r_elbow, "r_hand": r_hand,
            "l_hip": l_hip, "l_knee": l_knee, "l_foot": l_foot,
            "r_hip": r_hip, "r_knee": r_knee, "r_foot": r_foot,
        }

        # Rigid vertical placement: preserve observed airborne jumps while guaranteeing turf clearance (>= 0.04m)
        min_z = min(float(v[2]) for v in skel.values())
        ground_z = 0.04 - min_z
        obs_z = pel_z_sm[i]
        # Allow airborne lift up to +0.85m above ground contact; snap small standing jitter (<0.14m) to turf
        z_shift = max(ground_z, min(ground_z + 0.85, obs_z))
        if z_shift - ground_z < 0.14:
            z_shift = ground_z

        for jn in JOINTS:
            skel[jn] = skel[jn] + np.array([0.0, 0.0, z_shift], dtype=np.float64)

        frames[i]["j"] = _pack_j(skel)

    return measure_skeleton_stats(frames)


def process_mocap_file(path):
    with open(path) as f:
        data = json.load(f)
    frames = data.get("frames", [])
    before = measure_skeleton_stats(frames)
    after = enforce_human_biomechanics(frames, fps=float(data.get("fps", 30.0)))
    data["rigid_biomechanics"] = True
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    return before, after


if __name__ == "__main__":
    paths = []
    for arg in sys.argv[1:]:
        if os.path.isdir(arg):
            paths.extend(sorted(glob.glob(os.path.join(arg, "mocap_*.json"))))
        else:
            paths.append(arg)
    for p in paths:
        b, a = process_mocap_file(p)
        print(
            f"{os.path.basename(p):15s} | "
            f"bone_err: {b['mean_bone_err_cm']:5.2f}cm (max {b['max_bone_err_cm']:5.2f}) -> {a['mean_bone_err_cm']:4.2f}cm (max {a['max_bone_err_cm']:4.2f}) | "
            f"torso: [{b['min_torso_m']:.2f}..{b['max_torso_m']:.2f}] -> [{a['min_torso_m']:.2f}..{a['max_torso_m']:.2f}] | "
            f"min_shld: {b['min_shld_m']:.2f} -> {a['min_shld_m']:.2f} | min_head_pel: {b['min_head_pel_m']:.2f} -> {a['min_head_pel_m']:.2f}"
        )
