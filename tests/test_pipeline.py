"""
Automated unit + repository integrity tests for the Football & Goalkeeping Analytics Pipeline.
Runs cleanly on CPU in GitHub Actions without needing large raw MP4 footage.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

from audit_data import (
    audit_gk_sessions,
    audit_html_js_syntax,
    audit_match_sessions,
    audit_privacy_and_secrets,
)
from build_combined_reel import resolve_ordered_clips
from common import detect_h264_encoder, select_torch_device
from gk_biomechanics import enforce_human_biomechanics
from match_tactics_tracker import (
    complete_occluded_ball_paths,
    sample_orange_blue,
    smooth_1d,
    solve_physics_ball_trajectory,
)


def test_privacy_and_secrets_clean():
    errors, _ = audit_privacy_and_secrets(REPO_ROOT)
    assert errors == [], f"Privacy/security violations found: {errors}"


def test_match_and_gk_repo_data_integrity():
    m_err, _, _ = audit_match_sessions(REPO_ROOT)
    g_err, _, _ = audit_gk_sessions(REPO_ROOT)
    assert m_err == [], f"Match data errors: {m_err}"
    assert g_err == [], f"GK data errors: {g_err}"


def test_frontend_html_js_syntax():
    js_err, _ = audit_html_js_syntax(REPO_ROOT)
    assert js_err == [], f"Frontend JS syntax errors: {js_err}"


def test_runtime_device_and_encoder_helpers():
    assert select_torch_device() in {"cuda", "mps", "cpu"}
    enc = detect_h264_encoder()
    assert enc[0] == "-c:v" and len(enc) >= 2


def test_referee_and_gk_color_classifier():
    # Helper builds synthetic solid-color BGR patch inside a 100x200 person bbox
    def make_frame_hsv(h_val, s_val, v_val):
        import cv2

        hsv = np.full((240, 160, 3), [h_val, s_val, v_val], dtype=np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    box = (20, 20, 120, 220)
    # Bright Orange player -> Team 1
    org, blu, mv, gk, _ = sample_orange_blue(make_frame_hsv(10, 180, 230), box)
    assert mv > 0 and org > 0.8

    # Sky-Blue player -> Team 2
    org, blu, mv, gk, _ = sample_orange_blue(make_frame_hsv(115, 90, 230), box)
    assert mv > 0 and blu > 0.8

    # Pale cream-yellow & sunlit cream-white Main Referee outside GK box -> rejected (mv == -1.0)
    _, _, mv_ref, _, _ = sample_orange_blue(make_frame_hsv(20, 28, 235), box, allow_gk_yellow=False)
    assert mv_ref < 0
    _, _, mv_sun_ref, _, _ = sample_orange_blue(make_frame_hsv(17, 16, 225), box, allow_gk_yellow=False)
    assert mv_sun_ref < 0

    # Purple/lavender spectator shirt behind net must NOT count as real sky-blue jersey
    _, _, _, _, rblu_lav = sample_orange_blue(make_frame_hsv(135, 65, 220), box, allow_gk_yellow=False)
    assert rblu_lav < 0.1

    # Neon lime-green GK inside GK box -> preserved with high gk_kit_ev
    _, _, mv_gk, gk_ev, _ = sample_orange_blue(make_frame_hsv(40, 80, 200), box, allow_gk_yellow=True)
    assert mv_gk > 0 and gk_ev > 0.8


def test_physics_ball_solver_rejects_teleport_and_completes_goal():
    # 50 frames (5.0s): ball travels smoothly across left attacking box toward goal,
    # while a fake sock detection appears 28m away immediately after the kick!
    N = 50
    L, W = 101.2, 62.0
    frame_players = [[] for _ in range(N)]
    frame_raw_balls = [[] for _ in range(N)]
    for f in range(N):
        # Attacker carrying into left box (x: 24 -> 10)
        ax = max(10.0, 24.0 - 0.5 * f)
        frame_players[f].append([1, 1, 0, ax, 20.0])
        frame_players[f].append([2, 2, 1, 2.0, 30.0])  # Defending Left GK
        if f <= 26:
            frame_raw_balls[f].append((0, 0, ax - 0.6, 20.0, 0.75))
        elif 27 <= f <= 38:
            # Fake sock detection 28m away outside the box (must be rejected by <=34 m/s cross-chain guard!)
            frame_raw_balls[f].append((0, 0, 38.0 - 0.2 * (f - 27), 34.0, 0.35))

    meta = {"type": "goal", "team": "09FC", "home_name": "09FC", "left_gk_team": 2}
    traj = solve_physics_ball_trajectory(frame_raw_balls, frame_players, L, W, clip_meta=meta)
    assert len(traj) > 25
    # Ball must never teleport outside the box to x ~ 38
    assert all(xy[0] < 26.0 for xy in traj.values())
    # Goal-finish completion must carry ball cleanly across the left goal line (x == 0.0)
    last_f = max(traj.keys())
    assert traj[last_f][0] <= 0.5


def test_complete_occluded_ball_trims_frozen_post_shot_tail():
    N = 60
    L, W = 101.2, 62.0
    frame_players = [[[1, 1, 0, 12.0, 15.0], [2, 2, 1, 2.0, 29.0]] for _ in range(N)]
    ball_in = {}
    for f in range(0, 15):
        ball_in[f] = [20.0 - 0.5 * f, 15.0]
    # Simulate 25-frame frozen white-shorts tail at (13.0, 15.0)
    for f in range(15, 40):
        ball_in[f] = [13.0, 15.0]
    meta = {"type": "goal", "team": "09FC", "home_name": "09FC", "left_gk_team": 2}
    out = complete_occluded_ball_paths(ball_in, frame_players, L, W, clip_meta=meta)
    # Shot must reach x=0.0 well before frame 35 (not delayed to frame 50!)
    goal_frames = [f for f, xy in out.items() if xy[0] <= 0.2]
    assert goal_frames and min(goal_frames) <= 30


def test_off_camera_goal_does_not_hallucinate_shot():
    N = 40
    L, W = 101.2, 62.0
    frame_players = [[[1, 1, 0, 15.0, 25.0]] for _ in range(N)]
    ball_in = {f: [15.0 + 0.1 * f, 25.0] for f in range(10)}
    meta = {"type": "goal", "off_camera_goal": True, "team": "09FC", "home_name": "09FC", "left_gk_team": 1}
    out = complete_occluded_ball_paths(ball_in, frame_players, L, W, clip_meta=meta)
    assert max(out.keys()) < 15


def test_gk_biomechanics_enforces_rigid_bones():
    # Synthetic collapsing skeleton where torso shrinks to 0.15m on one frame
    def pose(torso_h):
        return {
            "pelvis": [0.0, 3.0, 0.90],
            "neck": [0.0, 3.0, 0.90 + torso_h],
            "head": [0.0, 3.0, 0.90 + torso_h + 0.20],
            "l_shld": [-0.19, 3.0, 0.90 + torso_h],
            "r_shld": [0.19, 3.0, 0.90 + torso_h],
            "l_elbow": [-0.30, 3.0, 0.90 + torso_h - 0.25],
            "r_elbow": [0.30, 3.0, 0.90 + torso_h - 0.25],
            "l_hand": [-0.35, 3.1, 0.90 + torso_h - 0.45],
            "r_hand": [0.35, 3.1, 0.90 + torso_h - 0.45],
            "l_hip": [-0.11, 3.0, 0.90],
            "r_hip": [0.11, 3.0, 0.90],
            "l_knee": [-0.12, 3.05, 0.48],
            "r_knee": [0.12, 3.05, 0.48],
            "l_foot": [-0.12, 3.0, 0.06],
            "r_foot": [0.12, 3.0, 0.06],
        }

    from gk_biomechanics import JOINTS

    def pack(d):
        out = []
        for jn in JOINTS:
            out.extend(d[jn])
        return out

    frames = [{"j": pack(pose(0.53))}, {"j": pack(pose(0.15))}, {"j": pack(pose(0.53))}]
    enforce_human_biomechanics(frames)
    # Rigid torso length (neck idx=1, pelvis idx=2) must be restored to anthropometric ~0.54m
    j1 = frames[1]["j"]
    neck = j1[3:6]
    pelvis = j1[6:9]
    d_torso = math.dist(neck, pelvis)
    assert 0.50 <= d_torso <= 0.58


def test_resolve_ordered_clips(tmp_path):
    (tmp_path / "b.mp4").write_bytes(b"1")
    (tmp_path / "a.mp4").write_bytes(b"2")
    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps({"highlights": [{"filename": "b.mp4"}, {"filename": "a.mp4"}]}))
    ordered = resolve_ordered_clips(stats, tmp_path)
    assert [p.name for p in ordered] == ["b.mp4", "a.mp4"]


def test_smooth_1d():
    vals = [0.0, 0.0, 10.0, 0.0, 0.0]
    sm = smooth_1d(vals, rad=1)
    assert sm[2] == pytest.approx(10.0 / 3.0)


def test_antigravity_cloud_skills_and_agents_present():
    # Ensure Antigravity Web Portal / Cloud automatically discovers project rules & skills
    assert (REPO_ROOT / "AGENTS.md").is_file()
    assert (REPO_ROOT / "scripts" / "bootstrap_cloud.sh").is_file()
    for skill in ["analyze-football-match", "analyze-goalkeeping"]:
        sk = REPO_ROOT / ".agents" / "skills" / skill / "SKILL.md"
        assert sk.is_file(), f"Missing Antigravity skill: {sk}"
        txt = sk.read_text(encoding="utf-8")
        assert txt.startswith("---\n") and f"name: {skill}" in txt and "description:" in txt
    # Verify clip cutter module imports cleanly
    import cut_and_zoom_clips  # noqa: F401

