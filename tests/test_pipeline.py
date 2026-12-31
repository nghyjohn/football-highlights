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
    blend_multi_anchor_pitch,
    build_pitch_line_samples,
    complete_occluded_ball_paths,
    distort_px_batch,
    is_static_turf_stain,
    sample_orange_blue,
    smooth_1d,
    solve_physics_ball_trajectory,
    undistort_px,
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
    # Verify clip cutter module & post-tracking match framing helper import cleanly
    import cut_and_zoom_clips
    assert hasattr(cut_and_zoom_clips, "render_tracked_match_framing")


def test_radial_undistort_and_multi_anchor_blend():
    # Zero distortion must be exact identity
    assert undistort_px(3200.0, 1800.0, 3840.0, 2160.0, 0.0, 0.0) == (3200.0, 1800.0)
    # Negative radial k1 (barrel undistortion, division model xn/(1+k1*r^2)) pushes corners symmetrically outward
    u1, v1 = undistort_px(3840.0, 2160.0, 3840.0, 2160.0, -0.08, 0.0)
    u2, v2 = undistort_px(0.0, 0.0, 3840.0, 2160.0, -0.08, 0.0)
    assert u1 > 3840.0 and v1 > 2160.0
    assert (u1 - 1920.0) == pytest.approx(-(u2 - 1920.0), rel=1e-6)
    assert (v1 - 1080.0) == pytest.approx(-(v2 - 1080.0), rel=1e-6)

    # Vectorized distort_px_batch must be the exact inverse of undistort_px
    ud, vd = distort_px_batch([u1, u2], [v1, v2], 3840.0, 2160.0, -0.08)
    assert float(ud[0]) == pytest.approx(3840.0, abs=0.5)
    assert float(vd[0]) == pytest.approx(2160.0, abs=0.5)
    assert float(ud[1]) == pytest.approx(0.0, abs=0.5)
    assert float(vd[1]) == pytest.approx(0.0, abs=0.5)

    # Pitch-line sample bank includes both 18-yd penalty boxes and penalty arcs
    lpts = build_pitch_line_samples(101.2, 62.0)
    assert len(lpts) >= 300
    assert any(abs(p[0] - 16.5) < 0.01 for p in lpts)
    assert any(abs(p[0] - (101.2 - 16.5)) < 0.01 for p in lpts)

    # Multi-anchor blending smoothly interpolates when two anchors agree
    bx, by = blend_multi_anchor_pitch(
        wx1=35.0, wy1=30.0, cx1=20.0,
        wx2=37.0, wy2=32.0, cx2=50.0,
        L=101.2, W=62.0, sigma_x=18.0,
    )
    assert 35.5 < bx < 36.5 and 30.5 < by < 31.5

    # Discordant secondary anchor (>6m Y disagreement) must be ignored in favor of primary
    bx2, by2 = blend_multi_anchor_pitch(
        wx1=18.0, wy1=28.0, cx1=16.0,
        wx2=19.0, wy2=41.0, cx2=46.0,
        L=101.2, W=62.0, sigma_x=18.0,
    )
    assert bx2 == pytest.approx(18.0) and by2 == pytest.approx(28.0)


def test_calibrate_pitch_helper_homography_and_lens_fit():
    from calibrate_pitch_helper import fit_anchor_homography, fit_joint_radial_k1

    # Synthetic projective camera spanning the full 4K frame (edges + center)
    H_true = np.array([
        [36.0, 0.0, 120.0],
        [0.0, 30.0, 150.0],
        [0.0, 0.0005, 1.0],
    ], dtype=np.float64)
    pitch_pts = np.array([
        [0.0, 0.0], [50.0, 0.0], [100.0, 0.0],
        [0.0, 31.0], [50.0, 31.0], [100.0, 31.0],
        [0.0, 62.0], [50.0, 62.0], [100.0, 62.0],
    ], dtype=np.float64)
    und_pts = []
    for wx, wy in pitch_pts:
        q = H_true @ np.array([wx, wy, 1.0])
        und_pts.append([q[0] / q[2], q[1] / q[2]])
    und_pts = np.array(und_pts, dtype=np.float64)

    _, _, rmse0 = fit_anchor_homography(pitch_pts, und_pts, 3840.0, 2160.0, k1=0.0)
    assert rmse0 < 1e-4

    # Synthesize barrel-distorted pixels such that undistort_px(u, v, k1=-0.10) == (uu, vv)
    k1_true = -0.10
    dist_pts = []
    cx, cy, s_norm = 1920.0, 1080.0, 1920.0
    for uu, vv in und_pts:
        u, v = uu, vv
        for _ in range(12):
            xn, yn = (u - cx) / s_norm, (v - cy) / s_norm
            fac = 1.0 + k1_true * (xn * xn + yn * yn)
            u = cx + (uu - cx) * fac
            v = cy + (vv - cy) * fac
        dist_pts.append([u, v])
    dist_pts = np.array(dist_pts, dtype=np.float64)

    _, _, rmse_no_lens = fit_anchor_homography(pitch_pts, dist_pts, 3840.0, 2160.0, k1=0.0)
    k1_est = fit_joint_radial_k1({"center": {"pitch_pts": pitch_pts, "img_pts": dist_pts}}, 3840.0, 2160.0)
    _, _, rmse_with_lens = fit_anchor_homography(pitch_pts, dist_pts, 3840.0, 2160.0, k1=k1_est)
    assert abs(k1_est - k1_true) < 0.015
    assert rmse_with_lens < rmse_no_lens * 0.1


def test_gk_cached_keypoints_roundtrip_and_anti_inversion(tmp_path):
    from gk_ik_3d_solver import load_cached_gk_keypoints

    N = 4
    kps_xy = np.zeros((N, 17, 2), dtype=np.float32)
    kps_cf = np.full((N, 17), 0.9, dtype=np.float32)
    boxes = np.tile(np.array([1800, 900, 2000, 1300], dtype=np.float32), (N, 1))
    valid = np.array([True, True, True, False], dtype=bool)

    # Frame 0 & 1: normal upright keeper (shoulders at y=1000, hips at y=1120 -> tvy = -120)
    for f in (0, 1):
        kps_xy[f, 5] = [1880, 1000]
        kps_xy[f, 6] = [1920, 1000]
        kps_xy[f, 11] = [1885, 1120]
        kps_xy[f, 12] = [1915, 1120]
    # Frame 2: inverted upside-down YOLO swap (shoulders BELOW hips -> tvy = +110 > 20!)
    kps_xy[2, 5] = [1880, 1210]
    kps_xy[2, 6] = [1920, 1210]
    kps_xy[2, 11] = [1885, 1100]
    kps_xy[2, 12] = [1915, 1100]

    npz_path = tmp_path / "kp_01.npz"
    np.savez_compressed(npz_path, kps_xy=kps_xy, kps_cf=kps_cf, boxes=boxes, valid=valid)

    out_xy, out_cf, out_bx = load_cached_gk_keypoints(str(npz_path), N)
    assert out_xy[0] is not None and out_xy[1] is not None
    assert out_xy[2] is None, "Upside-down inverted pose frame must be rejected by anti-inversion guard"
    assert out_xy[3] is None
    assert out_bx[0] == pytest.approx((1800.0, 900.0, 2000.0, 1300.0))


def test_gk_html_stepper_controls_present():
    html = (REPO_ROOT / "gk.html").read_text(encoding="utf-8")
    assert "stepFrame(-1)" in html and "stepFrame(1)" in html
    assert "Push:" in html and "Span " in html


def test_gk_warm_cleat_ball_rejector():
    import cv2
    from gk_mocap_tier2_v3 import is_warm_cleat_patch

    # Bright neon-pink cleat (H=168, S=180, V=235) must be rejected as a false ball
    pink = cv2.cvtColor(np.full((60, 60, 3), [168, 180, 235], dtype=np.uint8), cv2.COLOR_HSV2BGR)
    assert is_warm_cleat_patch(pink, 10, 10, 50, 50) is True
    # White football (H=0, S=10, V=235) must NOT be rejected
    white = cv2.cvtColor(np.full((60, 60, 3), [0, 10, 235], dtype=np.uint8), cv2.COLOR_HSV2BGR)
    assert is_warm_cleat_patch(white, 10, 10, 50, 50) is False


def test_turf_stain_rejector_and_ball_forecast_guard():
    import cv2

    # 1. Static white stain sitting on green turf across +-0.6s/+-1.2s must be rejected
    N_fr = 30
    green = cv2.cvtColor(np.full((200, 200, 3), [55, 110, 110], dtype=np.uint8), cv2.COLOR_HSV2BGR)
    frames_stain = [green.copy() for _ in range(N_fr)]
    for fr in frames_stain:
        cv2.circle(fr, (100, 100), 6, (235, 235, 235), -1)
    H_id = [np.eye(3, dtype=np.float64) for _ in range(N_fr)]
    k1_0 = [0.0] * N_fr
    assert is_static_turf_stain(frames_stain, H_id, k1_0, 15, 100.0, 100.0, 18, 18, 0.35) is True

    # 2. Real moving ball (present ONLY at frame 15, plain grass at +-6/+-12) must NOT be rejected
    frames_move = [green.copy() for _ in range(N_fr)]
    cv2.circle(frames_move[15], (100, 100), 6, (235, 235, 235), -1)
    assert is_static_turf_stain(frames_move, H_id, k1_0, 15, 100.0, 100.0, 18, 18, 0.35) is False

    # 2B. Dark/muddy non-white static ground stain persisting across frames must also be rejected
    frames_dark = [green.copy() for _ in range(N_fr)]
    for fr in frames_dark:
        cv2.circle(fr, (100, 100), 6, (35, 42, 48), -1)
    assert is_static_turf_stain(frames_dark, H_id, k1_0, 15, 100.0, 100.0, 14, 14, 0.35) is True

    # 2C. Real moving ball rolling across a continuous white painted pitch line must NOT be rejected
    frames_line = [green.copy() for _ in range(N_fr)]
    for fr in frames_line:
        cv2.line(fr, (60, 100), (140, 100), (225, 225, 225), 4)
    cv2.circle(frames_line[15], (100, 100), 7, (250, 250, 250), -1)
    cv2.circle(frames_line[15], (100, 107), 5, (30, 35, 30), -1)  # cast shadow under spherical ball
    assert is_static_turf_stain(frames_line, H_id, k1_0, 15, 100.0, 100.0, 16, 16, 0.45) is False

    # 3. Ball motion-forecast guard rejects an empty-grass low-conf secondary chain 40m off forecast
    N = 120
    L, W = 101.2, 62.0
    frame_players = [[[1, 1, 0, max(15.0, 60.0 - 0.5 * f), 45.0]] for f in range(N)]
    frame_raw_balls = [[] for _ in range(N)]
    # Primary real ball moving left along near wing (x=60 -> 45, y=45) on frames 0..30
    for f in range(0, 31):
        frame_raw_balls[f].append((0, 0, 60.0 - 0.5 * f, 45.0, 0.72))
    # Rogue stain chain starting at frame 60 in empty grass at (2.0, 15.0) moving BACKWARD (+X)
    for f in range(60, 72):
        frame_raw_balls[f].append((0, 0, 2.0 + 0.8 * (f - 60), 15.0 + 0.4 * (f - 60), 0.32))
    traj = solve_physics_ball_trajectory(frame_raw_balls, frame_players, L, W)
    # Rogue empty-grass chain at y~15 must be completely rejected!
    assert all(xy[1] > 35.0 for xy in traj.values())

    # 4. Self-frame homography stain check still catches a stain even if blended (wx, wy) is offset by 30px
    assert is_static_turf_stain(
        frames_stain, H_id, k1_0, 15, 130.0, 130.0, 18, 18, 0.35, bpx=100.0, bpy=100.0
    ) is True

    # 5. Verified high-confidence cross-field pass to opposite wing is preserved & bridged cleanly!
    N2 = 130
    fp2 = [[] for _ in range(N2)]
    fb2 = [[] for _ in range(N2)]
    for f in range(N2):
        # Carrier #1 runs down left wing (y=48) from x=55 -> x=25
        cx = max(25.0, 55.0 - 0.35 * f)
        fp2[f].append([1, 1, 0, cx, 48.0])
        # Opposite-wing winger #2 waits near right wing box (x=10, y=18)
        fp2[f].append([2, 1, 0, 10.0, 18.0])
    for f in range(0, 35):
        fb2[f].append((0, 0, 55.0 - 0.35 * f, 48.0, 0.72))
    # After 4.5s carry + cross-field pass across pan, high-conf ball arrives on opposite wing (y=18)
    for f in range(80, 92):
        fb2[f].append((0, 0, 11.0 - 0.2 * (f - 80), 20.0 - 0.3 * (f - 80), 0.75))
    traj2 = solve_physics_ball_trajectory(fb2, fp2, L, W)
    assert 85 in traj2 and traj2[85][1] < 24.0, "High-conf cross-field ball on opposite wing must be preserved"
    assert 65 in traj2 and 22.0 < traj2[65][1] < 46.0, "Cross-field pass flight must be bridged cleanly"


def test_bilingual_switch_and_no_auto_hidden_sections():
    # 1. All 3 pages must expose the shared CH/EN switcher and default to Cantonese ("zh")
    for fname in ("index.html", "match.html", "gk.html"):
        html = (REPO_ROOT / fname).read_text(encoding="utf-8")
        assert 'fh_lang' in html, f"{fname} missing shared language storage key"
        assert "setLang('en')" in html and "setLang('zh')" in html, f"{fname} missing EN/CH switcher buttons"
        assert 'return "zh";' in html, f"{fname} should default to Chinese (zh)"

    # 2. match.html and gk.html must NOT auto-hide fold-box sections or mobile info subtitles
    for fname in ("match.html", "gk.html"):
        html = (REPO_ROOT / fname).read_text(encoding="utf-8")
        assert '<details class="fold-box">' not in html, f"{fname} still has an auto-collapsed fold-box"
        assert '<details class="fold-box" open>' in html
        assert ".hero-sub, .mocap-meta, .card-sub { display: none; }" not in html
        assert ".team-sub, .halves, .card-sub, .tac-meta-pill { display: none; }" not in html

    # 3. 100% Cantonese copy coverage across matches.json + all 4 stats.json (68 clips)
    reg = json.loads((REPO_ROOT / "matches.json").read_text(encoding="utf-8"))
    assert reg.get("team_site_title_zh") and reg.get("subtitle_zh")
    for m in reg["matches"]:
        assert m.get("title_zh") and m.get("summary_zh")
    for g in reg["gk_sessions"]:
        assert g.get("title_zh") and g.get("summary_zh")

    total_clips = 0
    for stats_path in sorted((REPO_ROOT / "matches").glob("*/stats.json")):
        d = json.loads(stats_path.read_text(encoding="utf-8"))
        for n in d.get("narrative", []):
            assert n.get("heading_zh") and n.get("text_zh")
        for h in d["highlights"]:
            total_clips += 1
            assert h.get("title_zh") and h.get("description_zh"), f"Missing ZH copy in {stats_path} #{h['id']}"

    for stats_path in sorted((REPO_ROOT / "gk").glob("*/stats.json")):
        d = json.loads(stats_path.read_text(encoding="utf-8"))
        assert d.get("title_zh") and d.get("subtitle_zh")
        for h in d["highlights"]:
            total_clips += 1
            assert h.get("title_zh") and h.get("description_zh") and h.get("rating_zh")
            c = h.get("coaching", {})
            assert c.get("good_zh") and c.get("improve_zh"), f"Missing GK ZH coaching in {stats_path} #{h['id']}"

    assert total_clips == 68


