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

## Step 1: Bootstrap & Up-Front 3D Fisheye Calibration (Once per Session)
1. If `.venv` or `ffmpeg` is not installed yet:
```bash
./scripts/bootstrap_cloud.sh
source .venv/bin/activate
```
2. **Calibrate the static behind-the-goal camera ONCE up front** (`tmp_work/<YYYYMMDD>/gk_calib.json`) from a clear 4K frame using known FIFA goalposts (`7.32 m × 2.44 m`), 6-yd box (`18.32 m × 5.5 m`), and 18-yd box (`40.32 m × 16.5 m`). Visually verify the projected goalposts and box lines sit dead-on white paint before scanning or tracking.

## Step 2: 3D Box-ROI Event & Warm-Up Save Detection
Goalkeeping actions happen fast (~1–2 seconds):
1. Scan raw segments locally masked strictly to the **calibrated 3D 18-yd Penalty-Box ROI** (eliminating ~35–40% out-of-box motion noise from adjacent pitches/trees/spectators), including **pre-game warm-up exercises** (typically first 0–10 min — tag successful warm-up saves separately as `"type": "warmup"`).
2. Inspect candidate windows at **`1 FPS`** using `read_file` (`VideoOptions`) to classify accurately:
   - `"save"` (match saves), `"warmup"` (pre-game warm-up saves), `"sweep"` (box sweeps/interceptions), `"distribution"` (passes/kicks out — verify left vs right foot!), `"review"` (close calls / blocks by defenders), `"conceded"` (confirm ball actually enters net, not side-netting!).
3. Write `gk/<YYYYMMDD>/stats.json` following `gk/20261229/stats.json`.

## Step 3: Lossless Raw 4K Clip Cuts (Before Tracking)
Cut raw highest-resolution 4K clips first using fast lossless stream-copy (`-c copy`, default for local MP4s — ~79× faster than re-encoding):
```bash
python3 pipeline/cut_and_zoom_clips.py \
  --stats gk/<YYYYMMDD>/stats.json \
  --source /path/to/gk_4k.mp4 \
  --raw-out-dir tmp_work/<YYYYMMDD>/raw_clips
```
*(Do **not** render 1440p cropped web clips yet — wait until Step 5 so framing uses exact tracked 3D GK + far-side attacker positions!)*

## Step 4: Single-Pass MoCap (`--skip-mp` + `--kp-cache-dir`) + Parallel 6-Worker 3D-IK
1. Run **Tier-2 v3 (`--skip-mp` + `--kp-cache-dir`, caching Pass-1 4K YOLO keypoints) + Parallel 2D-IK Rigid-Bone Solver (`--workers 6 --kp-cache-dir`, skipping the 2nd 4K decode & YOLO pass)** on **1–2 clips first** (`--only 1,8`):
```bash
python3 pipeline/gk_mocap_tier2_v3.py \
  --calib tmp_work/<YYYYMMDD>/gk_calib.json \
  --highlights gk/<YYYYMMDD>/stats.json \
  --clips-dir tmp_work/<YYYYMMDD>/raw_clips \
  --out-dir gk/<YYYYMMDD>/mocap \
  --kp-cache-dir tmp_work/<YYYYMMDD>/kp_cache \
  --verify-sheet tmp_work/<YYYYMMDD>/verify_sheet.jpg \
  --only 1,8 --skip-mp

python3 pipeline/gk_ik_3d_solver.py \
  --calib tmp_work/<YYYYMMDD>/gk_calib.json \
  --highlights gk/<YYYYMMDD>/stats.json \
  --clips-dir tmp_work/<YYYYMMDD>/raw_clips \
  --mocap-dir gk/<YYYYMMDD>/mocap \
  --kp-cache-dir tmp_work/<YYYYMMDD>/kp_cache \
  --only 1,8 --workers 6 \
  --overlay-out tmp_work/<YYYYMMDD>/verify_gk_overlay.mp4
```
2. **Visually verify** `verify_gk_overlay.mp4` (check camera-view reprojection error `<= 10 px`, side-view forward lean on ready stances, **zero upside-down / head-vs-feet swaps during dive rolls**, **zero root jumps onto background players**, GK position aligned with the calibrated **6-yd / 18-yd box lines** across goalpost occlusions — `--retrack-box` auto-triggers on drift or can be forced — and rigid bones with `torso CV < 0.05`).
3. Once verified, re-run without `--only` for all clips.
*(Optional: if synced Match Cam footage also exists, finish GK first, then run Match 2D tracking + `pipeline/assist_match_gk_from_gkcam.py`, or fuse stereo via `pipeline/gk_mocap_tier3_stereo.py`.)*

## Step 5: Post-Tracking Dynamic GK + Far-Threat 1440p Web Clips
Render smooth pitch-biased 1440p web clips driven directly by the real 3D tracked GK + live ball + box attackers (automatically widens to `1.0×` whenever a far-side attacker threatens):
```bash
python3 pipeline/cut_and_zoom_clips.py \
  --stats gk/<YYYYMMDD>/stats.json \
  --raw-out-dir tmp_work/<YYYYMMDD>/raw_clips \
  --web-out-dir gk/<YYYYMMDD>/clips \
  --web-only \
  --mocap-dir gk/<YYYYMMDD>/mocap \
  --calib tmp_work/<YYYYMMDD>/gk_calib.json
```

## Step 6: Fail-Fast Pre-Publish Gate, Combined 4K Reel & Publish
1. Add the new GK session at the top of `matches.json`.
2. Run `./publish_gk.sh <YYYYMMDD> tmp_work/<YYYYMMDD>/raw_clips` (automatically runs **fail-fast `audit_data.py --strict` + `pytest` BEFORE** building the combined 4K reel and uploading to GitHub Release `gk-<YYYYMMDD>`, updates `stats.json`, and pushes; pass `--dry-run` to `publish_release.py` to test without uploading).
3. Share the live URL with the user: `https://nghyjohn.github.io/football-highlights/gk.html?id=<YYYYMMDD>`
