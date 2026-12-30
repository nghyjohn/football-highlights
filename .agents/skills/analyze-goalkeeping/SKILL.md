---
name: analyze-goalkeeping
description: >-
  End-to-end runbook for analyzing behind-the-goal Goalkeeping (GK) footage in
  Antigravity Cloud or local machines: 1-fps event & warm-up save detection,
  dynamic GK-tracking 1440p web cropping + 4K clips, fisheye 3D calibration,
  Tier-2 YOLO11m-pose + 2D-IK rigid-bone 3D skeleton solving, visual camera &
  side-view overlay verification, combined 4K highlight reel creation, and
  publishing to GitHub Releases & GitHub Pages.
  Use this skill whenever the user uploads or asks to analyze goalkeeping videos.
---

# Analyze Goalkeeping Footage (3D Rigid-Bone Skeleton + Highlights)

Follow this exact procedure when analyzing new behind-the-goal goalkeeping videos.

## Step 1: Bootstrap Environment (Antigravity Cloud / Fresh Machine)
If `.venv` or `ffmpeg` is not installed yet:
```bash
./scripts/bootstrap_cloud.sh
source .venv/bin/activate
```

## Step 2: Token-Efficient Event & Warm-Up Save Detection
Goalkeeping actions happen fast (~1–2 seconds):
1. Scan raw segments locally (low-res motion/ball-in-box triggers) to locate candidate moments, including **pre-game warm-up exercises** (typically first 0–10 min — tag successful warm-up saves separately as `"type": "warmup"`).
2. Inspect candidate windows at **`1 FPS`** using `read_file` (`VideoOptions`) to classify accurately:
   - `"save"` (match saves), `"warmup"` (pre-game warm-up saves), `"sweep"` (box sweeps/interceptions), `"distribution"` (passes/kicks out — verify left vs right foot!), `"review"` (close calls / blocks by defenders), `"conceded"` (confirm ball actually enters net, not side-netting!).
3. Write `gk/<YYYYMMDD>/stats.json` following `gk/20261229/stats.json`.

## Step 3: Cut 4K Clips + Dynamic GK-Tracking 1440p Web Clips
- **Never crop blindly to the center!** Always track the keeper AND keep wide framing whenever an attacker on the far side has a dangerous opportunity.
- Use `pipeline/cut_and_zoom_clips.py` to produce:
  - Raw highest-resolution 4K clips in `tmp_work/<YYYYMMDD>/raw_clips/` (used for 3D tracking AND the combined 4K release reel)
  - Smooth action-tracking 1440p web clips in `gk/<YYYYMMDD>/clips/` (e.g., `--zoom 1.25`).

## Step 4: Fisheye 3D Calibration & 3D Rigid-Bone Skeleton Solving
1. Calibrate the static behind-the-goal camera (`tmp_work/<YYYYMMDD>/gk_calib.json`) using known FIFA goal dimensions (`7.32 m × 2.44 m`), 6-yd box (`18.32 m × 5.5 m`), and 18-yd box (`40.32 m × 16.5 m`).
2. Run **Tier-2 v3 MoCap + 2D-IK Rigid-Bone Solver** on **1–2 clips first** (`--only 1,8`):
```bash
python3 pipeline/gk_mocap_tier2_v3.py \
  --calib tmp_work/<YYYYMMDD>/gk_calib.json \
  --highlights gk/<YYYYMMDD>/stats.json \
  --clips-dir tmp_work/<YYYYMMDD>/raw_clips \
  --out-dir gk/<YYYYMMDD>/mocap \
  --only 1,8

python3 pipeline/gk_ik_3d_solver.py \
  --calib tmp_work/<YYYYMMDD>/gk_calib.json \
  --highlights gk/<YYYYMMDD>/stats.json \
  --clips-dir tmp_work/<YYYYMMDD>/raw_clips \
  --mocap-dir gk/<YYYYMMDD>/mocap \
  --only 1,8 \
  --overlay-out tmp_work/<YYYYMMDD>/verify_gk_overlay.mp4
```
3. **Visually verify** `verify_gk_overlay.mp4` (check camera-view reprojection error `<= 10 px`, side-view forward lean on ready stances, **zero upside-down / head-vs-feet swaps during dive rolls**, **zero root jumps onto background players**, GK position aligned with the calibrated **6-yd / 18-yd box lines** across goalpost occlusions — pass `--retrack-box` if any clip drifts behind a goalpost during a goal kick — and rigid bones with `torso CV < 0.05`).
4. Once verified, re-run without `--only` for all clips.
*(Optional: if synced Match Cam footage also exists, fuse with `pipeline/gk_mocap_tier3_stereo.py`.)*

## Step 5: Update `matches.json`, Build Combined 4K Reel & Publish
1. Add the new GK session at the top of `matches.json`.
2. Build the **combined highest-resolution 4K highlight reel**, upload individual clips + combined 4K reel to GitHub Release `gk-<YYYYMMDD>`, update `stats.json`, run audits, and push:
```bash
./publish_gk.sh <YYYYMMDD> tmp_work/<YYYYMMDD>/raw_clips
```
3. Verify strict checks pass:
```bash
python3 pipeline/audit_data.py --strict
pytest -v tests/
```
4. Share the live URL with the user: `https://nghyjohn.github.io/football-highlights/gk.html?id=<YYYYMMDD>`
