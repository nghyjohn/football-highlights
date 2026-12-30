# Football & Goalkeeping Analytics — Workspace Agent Instructions

This repository hosts the Football 2D Tactics & Goalkeeping 3D Skeleton Dashboard (GitHub Pages + GitHub Releases + Cloudflare Worker) and its portable Python AI pipeline (`pipeline/`).

## Available Workspace Skills (Load Before Starting)
- **Analyzing an 11v11 Match video or YouTube URL:** Read `.agents/skills/analyze-football-match/SKILL.md`
- **Analyzing Goalkeeping (GK) footage:** Read `.agents/skills/analyze-goalkeeping/SKILL.md`

## Cloud / Fresh Environment Bootstrap
If `.venv` or `ffmpeg` is missing (for example on Antigravity Web Portal / Cloud), run once before any pipeline command:
```bash
./scripts/bootstrap_cloud.sh
source .venv/bin/activate
```
The pipeline auto-detects `cuda -> mps -> cpu` and `h264_videotoolbox -> h264_nvenc -> libx264` via `pipeline/common.py`.

## Mandatory Analysis & Quality Rules
1. **Minimize token usage on 4K video:** Never feed full 60–90 min 4K videos directly into vision calls. For static GK cameras, calibrate 3D fisheye **once up front** and scan strictly inside the 3D 18-yd Box ROI; for panning match cameras, scan with local Python/FFmpeg first (`0.5 fps` motion peaks + contact sheets), then verify only candidate windows with targeted video reads (`0.5–1 FPS`).
2. **Never trust on-screen scoreboards or crowd noise:** Automated camera scoreboards often miscount goals, and friendly matches have ambient chatter without whistles. Always verify goals and saves visually from the ball and goal-box motion.
3. **Follow the streamlined order (Lossless Raw Cut → Track → Post-Tracking Web Framing):**
   - Cut raw 4K clips first with lossless `-c copy` (`cut_and_zoom_clips.py` without `--web-out-dir`), run AI tracking on raw 4K (`gk_mocap_tier2_v3.py --skip-mp` → `gk_ik_3d_solver.py --workers 6` for GK; `match_tactics_tracker.py` for Match), and render 1440p web clips **after** tracking (`--web-only --mocap-dir --calib` for GK+far-threat framing).
   - When both GK and Match footage exist for the same date, analyze **GK first**, then run Match 2D tracking + `assist_match_gk_from_gkcam.py`.
4. **Always visually verify overlays on 1–2 clips BEFORE running a full batch:**
   - Match: inspect `verify_hl_*.jpg` — yellow pitch lines must sit on white paint, referees/corner flags/goalpost spectators must be absent, bottom-edge wingers and moving yellow/lime GKs must be tracked, and `type == "goal"` clips must finish into the net (mark off-camera goals with `"off_camera_goal": true`).
   - GK: inspect camera-view AND side-view 3D-IK overlay MP4 — rigid bones (`torso CV < 0.05`), realistic forward lean on ready stances, and GK locked to calibrated 6-yd/18-yd box lines across goalpost occlusions.
5. **Fail-fast pre-publish gate + combined highest-resolution reel:** Every GitHub Release (`match-<YYYYMMDD>` or `gk-<YYYYMMDD>`) MUST include both individual web clips AND the combined highest-res reel (`pipeline/publish_release.py` runs `audit_data.py --strict` and `pytest` *before* building/uploading, supports `--dry-run`, and updates `combined_video` in `stats.json`).
6. **Keep Git lightweight, private, and secure:**
   - Never commit `.mp4` videos, `.pt`/`.task` model weights, tokens, or local absolute paths (`/Users/...`, `/home/...`).
   - Before every push, run:
     ```bash
     python3 pipeline/audit_data.py --strict
     pytest -v tests/
     ```
   - Push with `git -c http.postBuffer=524288000 -c http.version=HTTP/1.1 push origin main`.
7. **Documentation conventions:** Keep `README.md` / `TECHNICAL.md` in English and `README.zh-HK.md` / `TECHNICAL.zh-HK.md` in Hong Kong Traditional Chinese (`zh-HK`), with compact horizontal (`flowchart LR`) Mermaid diagrams and verified Tables of Contents.
