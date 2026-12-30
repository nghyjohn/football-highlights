---
name: analyze-football-match
description: >-
  End-to-end runbook for analyzing a new 11v11 football match video (local MP4 upload
  or YouTube URL) in Antigravity Cloud or local machines: token-efficient highlight
  detection, 4K/1440p clip cutting & auto-zoom stabilization, 4-anchor pitch calibration,
  2D full-pitch tactical tracking, visual overlay verification, combined highest-res
  highlight reel creation, and publishing to GitHub Releases & GitHub Pages.
  Use this skill whenever the user uploads or links a new football match video to analyze.
---

# Analyze 11v11 Football Match (2D Tactics + Highlights)

Follow this exact procedure when analyzing a new match video (uploaded MP4 or YouTube URL).

## Step 1: Bootstrap Environment (Antigravity Cloud / Fresh Machine)
If `.venv` or `ffmpeg` is not installed yet:
```bash
./scripts/bootstrap_cloud.sh
source .venv/bin/activate
```
Check `gh auth status` before publishing (if unauthenticated in cloud, prepare all local outputs + JSONs cleanly and inform the user to authenticate `gh` or provide a `GH_TOKEN`).

## Step 2: Token-Efficient Highlight Discovery
Never read an entire 60–90 minute 4K video in one pass:
1. **Fast Local Scan:** Use a small Python/FFmpeg script (or `yt-dlp -f "best[height<=480]"` low-res proxy for YouTube links) to sample 1 frame every 2 seconds (`0.5 fps`), detect box-entry / fast-pan / action peaks, and render numbered contact sheets (`6x4` grids with timestamps).
2. **Visual Verification:** Inspect candidate windows at `0.5–1 FPS` using `read_file` (`VideoOptions`) or zoomed frame strips.
   - **Do NOT trust on-screen scoreboards** — verify every goal visually (ball crossing goal line / net ripple + kickoff reset).
   - **Do NOT rely on crowd noise** — friendly matches have chatter and no whistles.
   - Include `3–5 s` of buildup before each shot and `3–5 s` after the outcome so shots are never cut short.
   - If a goal happens off-camera (auto-tracking camera lagged), set `"off_camera_goal": true` in `stats.json` so the ball solver does not hallucinate a shot.
3. **Write `matches/<YYYYMMDD>/stats.json`** following `matches/20261219/stats.json` schema (`id`, `start`, `end`, `start_str`, `end_str`, `duration`, `type`, `team`, `half`, `left_gk_team`, `right_gk_team`, `score_after`, `title`, `description`, `filename`).

## Step 3: Cut Lossless Raw 4K Clips First (Before Web Framing)
Use `pipeline/cut_and_zoom_clips.py` to cut raw highest-resolution clips first (`-c copy` lossless by default for local MP4s — ~79× faster than re-encoding):
```bash
python3 pipeline/cut_and_zoom_clips.py \
  --stats matches/<YYYYMMDD>/stats.json \
  --source /path/to/match_4k.mp4 \
  --raw-out-dir tmp_work/<YYYYMMDD>/raw_clips
```
*(For YouTube URLs, replace `--source ...` with `--youtube-url "https://www.youtube.com/watch?v=..."` — it downloads ONLY the highlight windows via `yt-dlp -g`. Render 1440p web clips in Step 5b after tracking.)*

## Step 4: Auto-Assisted 4-Anchor Pitch Calibration
Use `pipeline/calibrate_pitch_helper.py` to create `tmp_work/<YYYYMMDD>/calib_<YYYYMMDD>.json` with 4 clear anchor frames (`left`, `mid`, `center`, `right`) extracted from the raw 4K match video:
```bash
# 1) Extract white-line + 200px grid anchor frames & landmarks template
python3 pipeline/calibrate_pitch_helper.py extract \
  --video /path/to/match_4k.mp4 \
  --times "left=120,mid=300,center=600,right=900" \
  --out-dir tmp_work/<YYYYMMDD>/calib

# 2) Fit homographies (+ optional --fit-lens radial lens_k1) & render verify_calib4.jpg
python3 pipeline/calibrate_pitch_helper.py fit \
  --landmarks tmp_work/<YYYYMMDD>/calib/landmarks_template.json \
  --out-json tmp_work/<YYYYMMDD>/calib_<YYYYMMDD>.json \
  --verify-jpg tmp_work/<YYYYMMDD>/calib/verify_calib4.jpg --fit-lens
```
- Use **only crisp interior painted white pitch lines** (18-yd box, 6-yd box, goalposts, halfway line, center circle). **Never force wide-angle-curved bottom near-touchline points into a straight pinhole homography** (it warps the 18-yd box by ~5 m).
- Target reprojection RMSE **`<= 20 px`** on 4K (`11–18 px` typical).
- Set `"color_mode"`:
  - `"orange_vs_blue"` when Team 1 wears distinct Orange and Team 2 wears Sky/Royal Blue.
  - `"light_vs_dark"` when a team wears mixed light jerseys (White/Orange) vs dark jerseys (Blue/Black).
- Inspect `verify_calib4.jpg` with `read_file` before tracking.

## Step 5: Single-Clip Verification, Full 2D Tracking & Post-Tracking Web Clips
Run `pipeline/match_tactics_tracker.py` on **1 representative clip** (e.g. a goal clip with a pan) first:
```bash
python3 pipeline/match_tactics_tracker.py \
  tmp_work/<YYYYMMDD>/raw_clips \
  tmp_work/<YYYYMMDD>/calib_<YYYYMMDD>.json \
  matches/<YYYYMMDD>/stats.json \
  matches/<YYYYMMDD>/tactics \
  8 \
  tmp_work/<YYYYMMDD>/verify
```
Inspect `tmp_work/<YYYYMMDD>/verify/verify_hl_08.jpg` with `read_file` and confirm:
- Yellow pitch lines sit accurately on white painted lines.
- Referees, Assistant Referees, corner flags, and behind-goalpost spectators are NOT tagged as players.
- Both near-bottom wingers and the moving goalkeeper (including yellow/lime GK kits) ARE tracked continuously.
- Ball path has zero mid-air zigzags and finishes cleanly into the net on confirmed goals.

Once verified, run all clips (`all` instead of `8`):
```bash
python3 pipeline/match_tactics_tracker.py \
  tmp_work/<YYYYMMDD>/raw_clips \
  tmp_work/<YYYYMMDD>/calib_<YYYYMMDD>.json \
  matches/<YYYYMMDD>/stats.json \
  matches/<YYYYMMDD>/tactics \
  all \
  tmp_work/<YYYYMMDD>/verify
```
*(Dual-Cam GK-First Order: if behind-the-goal GK footage exists for the same match, analyze GK first, then fuse GK-cam keeper tracking into all match clips via `pipeline/assist_match_gk_from_gkcam.py`.)*

Then render post-tracking ball-guided 1440p web clips from the raw 4K cuts (`--web-only --tactics-dir`):
```bash
python3 pipeline/cut_and_zoom_clips.py \
  --stats matches/<YYYYMMDD>/stats.json \
  --raw-out-dir tmp_work/<YYYYMMDD>/raw_clips \
  --web-out-dir matches/<YYYYMMDD>/clips \
  --tactics-dir matches/<YYYYMMDD>/tactics \
  --calib tmp_work/<YYYYMMDD>/calib_<YYYYMMDD>.json \
  --web-only
```

## Step 6: Fail-Fast Pre-Publish Gate, Combined High-Res Reel & Publish
1. Add the new match at the top of `matches.json`.
2. Run `./publish_match.sh <YYYYMMDD> tmp_work/<YYYYMMDD>/raw_clips` — `publish_release.py` runs **fail-fast `audit_data.py --strict` + `pytest` BEFORE** building the combined highest-res reel and uploading to GitHub Release `match-<YYYYMMDD>`, updates `stats.json`, and pushes (pass `--dry-run` to test locally without uploading).
3. Share the live URL with the user: `https://nghyjohn.github.io/football-highlights/match.html?id=<YYYYMMDD>`
