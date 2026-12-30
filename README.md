# ⚽ Football & Goalkeeping Video Analytics Hub

> **Language / 語言切換:** **English** | [繁體中文（香港）](README.zh-HK.md)

A free, portable, end-to-end football highlight, **2D full-pitch tactical tracking**, and **3D rigid-bone goalkeeping biomechanics** platform hosted on **GitHub Pages + GitHub Releases + Cloudflare Worker**.

Live site: **https://nghyjohn.github.io/football-highlights/**

## Table of Contents
- [1. What This Project Does](#1-what-this-project-does)
- [2. Quickstart (macOS, Linux, or Windows)](#2-quickstart-macos-linux-or-windows)
- [3. How to Analyze and Publish a New Session](#3-how-to-analyze-and-publish-a-new-session)
  - [Step A — Analyze a New 11v11 Match (2D Tactics)](#step-a--analyze-a-new-11v11-match-2d-tactics)
  - [Step B — Analyze a New Goalkeeping Session (3D Skeleton)](#step-b--analyze-a-new-goalkeeping-session-3d-skeleton)
  - [Step C — Build a Combined Highest-Res Reel Standalone](#step-c--build-a-combined-highest-res-reel-standalone)
- [4. Running Quality Checks and Automated Tests Locally](#4-running-quality-checks-and-automated-tests-locally)
- [5. Security, Privacy, and Weekly Vulnerability Checks](#5-security-privacy-and-weekly-vulnerability-checks)
- [6. Project Structure and Deep Dive](#6-project-structure-and-deep-dive)

---

## 1. What This Project Does

| Mode | What You Get | Live Viewer |
| :--- | :--- | :--- |
| **⚽ 11v11 Match Tactics** | Stabilized auto-zoomed highlight clips + synced **2D tactical pitch** with persistent player tracking, live **tap-a-player running speed (`km/h`)**, physics-verified ball paths, defensive lines, & a **combined highest-res highlight reel** | `match.html?id=<YYYYMMDD>` |
| **🧤 Goalkeeping Lab** | Behind-the-goal highlight clips + synced **3D rigid-bone skeleton** (`30 fps`, 2D-IK forward-lean physics, multi-angle camera presets, biomechanics coaching notes) & a **combined 4K highlight reel** | `gk.html?id=<YYYYMMDD>` |
| **📱 Mobile Season Hub** | Clean single-column mobile hub to browse all Matches & GK sessions and switch between cameras on the same match day | `index.html` |

---

## 2. Quickstart (macOS, Linux, or Windows)

### 1. Prerequisites
Install these three free tools once:
- **Python 3.10–3.12** ([python.org](https://www.python.org/))
- **FFmpeg** (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu/Debian, or `winget install Gyan.FFmpeg` on Windows)
- **GitHub CLI (`gh`)** (`brew install gh` / `sudo apt install gh` / `winget install GitHub.cli`) — only needed when publishing videos to GitHub Releases.
- *(Optional)* **Node.js 20+** — used by `pipeline/audit_data.py` to syntax-check inline JavaScript in the HTML pages.

### 2. Clone & Install Dependencies
```bash
git clone https://github.com/nghyjohn/football-highlights.git
cd football-highlights
./scripts/bootstrap_cloud.sh
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1
```
> **Antigravity Web Portal / Cloud Ready:** This repository ships with `AGENTS.md` and workspace skills in `.agents/skills/` (`analyze-football-match` and `analyze-goalkeeping`). When you open this repo in **Antigravity Web Portal / Cloud** and upload a new Match/GK video (or share a YouTube URL), Antigravity automatically discovers the skills, bootstraps the cloud environment via `./scripts/bootstrap_cloud.sh`, verifies overlays, builds the combined highest-res highlight reel, and publishes to GitHub!
>
> **GPU auto-detection:** The pipeline automatically picks the fastest accelerator available on your machine: **NVIDIA CUDA → Apple Silicon MPS → CPU**, and the fastest FFmpeg H.264 encoder (**VideoToolbox → NVENC → libx264**). You don't need to edit any code to switch computers!

### 3. Preview the Dashboard Locally
```bash
python3 -m http.server 8000
# Open http://localhost:8000 in your browser
```
> Tip: While watching any Match clip, **click or tap any player dot on the 2D pitch** to see their **live running speed (`km/h`)**, pace zone (Walk / Jog / Run / Sprint), and live peak speed while the video plays!

---

## 3. How to Analyze and Publish a New Session

### Step A — Analyze a New 11v11 Match (2D Tactics)
1. **Cut your highlight clips** (keep the original 4K clips in a folder like `raw_clips/` and optional stabilized 1440p web clips in `matches/<YYYYMMDD>/clips/`).
2. **Create `matches/<YYYYMMDD>/stats.json`** describing each highlight (`id`, `start`, `end`, `type`, `team`, `left_gk_team`, `right_gk_team`, `filename`, etc. — copy `matches/20261219/stats.json` as a template).
3. **Run the 2D full-pitch tactical tracker:**
   ```bash
   python3 pipeline/match_tactics_tracker.py \
     /path/to/4k_clips \
     /path/to/calib_<YYYYMMDD>.json \
     matches/<YYYYMMDD>/stats.json \
     matches/<YYYYMMDD>/tactics \
     all \
     tmp_verify/
   ```
   > **Always inspect the verification images in `tmp_verify/`** before publishing! Check that the yellow pitch lines sit on the painted white lines, referees/corner flags are filtered out, and goalkeepers are tracked cleanly.
4. *(Optional, if you also recorded behind-the-goal GK footage of the same match)* Fuse the GK camera into Match tactics:
   ```bash
   python3 pipeline/assist_match_gk_from_gkcam.py \
     --stats matches/<YYYYMMDD>/stats.json \
     --tactics-dir matches/<YYYYMMDD>/tactics \
     --gk-dir /path/to/raw_gk_videos
   ```
5. **Add the new match entry** at the top of `matches.json`.
6. **Build the combined highest-res highlight reel & publish to GitHub Releases + Pages:**
   ```bash
   ./publish_match.sh <YYYYMMDD> /path/to/4k_clips
   ```
   This single command automatically:
   - Combines all clips in `stats.json` order into one **highest-resolution** highlight reel (lossless 4K stream-copy when under GitHub's 2 GB per-asset limit, or max-bitrate H.264 otherwise),
   - Uploads every individual clip **plus** the combined full reel to GitHub Release `match-<YYYYMMDD>`,
   - Updates `stats.json` with `video_base_url` and the one-click **`⬇ Full 4K Reel`** link,
   - Runs `pipeline/audit_data.py` to verify data quality and privacy hygiene, and pushes to GitHub!

### Step B — Analyze a New Goalkeeping Session (3D Skeleton)
1. **Run the Tier-2 3D MoCap + 2D-IK Rigid-Bone Solver:**
   ```bash
   python3 pipeline/gk_mocap_tier2_v3.py \
     --calib /path/to/gk_calib.json \
     --highlights gk/<YYYYMMDD>/stats.json \
     --clips-dir /path/to/4k_gk_clips \
     --out-dir gk/<YYYYMMDD>/mocap

   python3 pipeline/gk_ik_3d_solver.py \
     --calib /path/to/gk_calib.json \
     --highlights gk/<YYYYMMDD>/stats.json \
     --clips-dir /path/to/4k_gk_clips \
     --mocap-dir gk/<YYYYMMDD>/mocap \
     --overlay-out tmp_verify/gk_3d_overlay.mp4
   ```
2. **Watch `tmp_verify/gk_3d_overlay.mp4`** to verify the 3D skeleton matches the real keeper from both the camera view and side view (forward lean, zero bone compression).
3. **Add the session** to `matches.json`, then build the combined 4K reel & publish:
   ```bash
   ./publish_gk.sh <YYYYMMDD> /path/to/4k_gk_clips
   ```

### Step C — Build a Combined Highest-Res Reel Standalone
```bash
python3 pipeline/build_combined_reel.py \
  --stats matches/20261219/stats.json \
  --clips-dir /path/to/4k_clips \
  --out MATCH_20261219_Highlights_4K.mp4
```

---

## 4. Running Quality Checks and Automated Tests Locally

Install dev/security tools once:
```bash
pip install -r requirements-dev.txt
```

Run the full check suite anytime:
```bash
# 1. Privacy, secret-leak, data integrity (<=11/team, GK speed, corner flags, bone rigidity), & HTML/JS syntax check
python3 pipeline/audit_data.py

# 2. Automated unit & physics test suite
pytest -v tests/

# 3. Dependency vulnerability & static code security scan
pip-audit --desc on
bandit -r pipeline -ll -ii --skip B404,B603,B607
```

---

## 5. Security, Privacy, and Weekly Vulnerability Checks

- **Zero video bloat or personal paths in Git:** All `.mp4` files and `.pt` ML weights are gitignored (videos live in GitHub Releases), and `pipeline/audit_data.py` blocks any hardcoded `/Users/...`, `/home/...`, or API/token leaks.
- **Periodic GitHub Vulnerability Scanning:**
  - **`.github/dependabot.yml`** automatically checks Python (`pip`) and GitHub Actions dependencies every **Monday** and opens security update PRs.
  - **`.github/workflows/security-and-ci.yml`** runs on every push, PR, and **weekly cron schedule (Mondays 03:00 UTC)** to run **`pip-audit`** (CVE advisory scan), **`bandit`** (Python static security scan), **`audit_data.py`**, and **`pytest`**.

---

## 6. Project Structure and Deep Dive

```text
├── index.html / match.html / gk.html   # Zero-build mobile-friendly web dashboard
├── matches.json                        # Master session index
├── matches/<YYYYMMDD>/                 # Match stats + 2D tactical JSONs
├── gk/<YYYYMMDD>/                      # GK stats + 3D skeleton JSONs
├── pipeline/                           # Cross-platform Python tracking, QA & publishing tools
├── worker/cloudflare_worker.js         # Free Cloudflare Worker video streaming proxy
├── tests/test_pipeline.py              # Automated pytest suite
├── .github/                            # Dependabot + weekly security & CI workflow
├── publish_match.sh / publish_gk.sh    # One-command release publishers (with combined high-res reel)
└── TECHNICAL.md                        # Beginner-friendly architecture & algorithm deep dive
```

Want to understand **how** the 2D pitch math, persistent player memory, physics ball solver, 3D rigid-bone IK skeleton, and Cloudflare streaming work under the hood? Read **[TECHNICAL.md](TECHNICAL.md)**!
