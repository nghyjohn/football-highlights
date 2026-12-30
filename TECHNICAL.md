# 🧠 Technical Guide — How Everything Works (Beginner-Friendly)

> **Language / 語言切換:** **English** | [繁體中文（香港）](TECHNICAL.zh-HK.md)

This guide explains **every tool, dependency, and algorithm** in this project in plain language — with diagrams showing what each step actually does from raw 4K video to your phone's browser.

## Table of Contents
- [1. Quick Glossary: Every Dependency & Tool Explained Simply](#1-quick-glossary-every-dependency--tool-explained-simply)
- [2. Big Picture: System & Video Streaming Architecture](#2-big-picture-system--video-streaming-architecture)
- [3. Match 2D Tactical Tracking (`pipeline/match_tactics_tracker.py`)](#3-match-2d-tactical-tracking-pipelinematch_tactics_trackerpy)
  - [Stage 1 & 2: Mapping Camera Pixels to Real Pitch Meters (Homography & SIFT)](#stage-1--2-mapping-camera-pixels-to-real-pitch-meters-homography--sift)
  - [Stage 3: 6-Tile 4K Detection & Bottom-Occlusion Foot Recovery](#stage-3-6-tile-4k-detection--bottom-occlusion-foot-recovery)
  - [Stage 4: Jersey Colors, Filtering Non-Players & Persistent Player Memory](#stage-4-jersey-colors-filtering-non-players--persistent-player-memory)
  - [Stage 5: Physics Ball Solver (`solve_physics_ball_trajectory`)](#stage-5-physics-ball-solver-solve_physics_ball_trajectory)
- [4. Live Tap-to-Track Player Speed (`km/h`) in `match.html`](#4-live-tap-to-track-player-speed-kmh-in-matchhtml)
- [5. Goalkeeping 3D Rigid-Bone Skeleton Lab (`pipeline/gk_*`)](#5-goalkeeping-3d-rigid-bone-skeleton-lab-pipelinegk_)
- [6. Combined High-Res Reels, Automated Checks & Weekly Security](#6-combined-high-res-reels-automated-checks--weekly-security)
- [7. Practical Advice for Future Analyses](#7-practical-advice-for-future-analyses)

---

## 1. Quick Glossary: Every Dependency & Tool Explained Simply

You don't need a computer-vision degree to understand this stack. Here is what every single package in `requirements.txt` and every cloud tool does:

### Core Python Dependencies (`requirements.txt`)
| Dependency | What It Means in Plain English | What We Use It For |
| :--- | :--- | :--- |
| **`ultralytics` (YOLO11)** | A fast AI model ("You Only Look Once") that draws boxes around objects in images | Finds every **player**, **goalkeeper**, **football**, and **2D body joint** (shoulders, knees, ankles) in 4K frames |
| **`torch` & `torchvision` (PyTorch)** | Deep-learning engine that runs AI models on your graphics chip (**CUDA** on NVIDIA GPUs, **MPS** on Apple Silicon Macs, or **CPU** anywhere) | Powers YOLO11 inference so 4K video processes in ~1 minute per clip instead of hours |
| **`opencv-contrib-python-headless` (OpenCV)** | Classic computer-vision toolkit for reading videos, cropping images, checking colors, and matching landmarks | Reads video frames, runs **SIFT** landmark matching to track camera panning, checks jersey colors (**HSV/LAB**), and draws verification overlays |
| **`numpy`** | Fast math library for lists and grids of numbers (matrices) | Computes 3×3 pitch-mapping matrices, player distances, speeds, and smooth averages |
| **`scipy`** | Scientific optimization & math toolkit | Runs **least-squares optimization** in the 3D Goalkeeper IK solver to fit rigid bones to 4K pixels |
| **`mediapipe`** | Google's ready-made human body pose & landmark tracker | Provides initial 3D body landmark estimates behind the goal net before rigid-bone IK refinement |
| **`pillow` & `matplotlib`** | Image saving and chart/plot rendering libraries | Used internally by Ultralytics/OpenCV utilities and for saving verification contact sheets |
| **`requests` & `urllib3`** | Standard Python web-download libraries | Downloads YOLO11 model weights automatically the first time you run the pipeline on a new machine |

### Dev, Security & External Tools (`requirements-dev.txt` & System Tools)
| Tool | Plain-English Meaning | What We Use It For |
| :--- | :--- | :--- |
| **`FFmpeg` / `ffprobe`** | Universal command-line video editor & inspector | Cuts clips, extracts 10 fps frames, builds **lossless combined 4K/1440p highlight reels**, and probes video resolution/bitrate |
| **`Node.js`** | JavaScript runtime | Lets `pipeline/audit_data.py` check inline JavaScript in `index.html`, `match.html`, and `gk.html` for syntax bugs |
| **`pytest`** | Automated Python test runner | Runs our 18 unit tests (ball physics, turf-stain rejector & forecast memory, referee filter, radial undistort & multi-anchor blend, calibration helper, GK keypoint cache & cleat rejector, rigid-bone biomechanics, cloud skills, privacy check) in ~1 second |
| **`pip-audit`** | Python security vulnerability scanner | Checks all installed Python libraries against the PyPI / OSV **CVE** (known security vulnerability) database every week (ignoring unpatched unused Pillow TIFF `CVE-2026-137940`) |
| **`bandit`** | Static code security analyzer (**SAST**) | Scans our Python scripts in `pipeline/` for risky coding patterns (command injection, hardcoded passwords, etc.) |
| **GitHub Pages** | Free static website host built into GitHub | Hosts `index.html`, `match.html`, `gk.html`, and lightweight JSON files (`< 5 MB` total) |
| **GitHub Releases** | Free large-file hosting attached to a GitHub repo (up to **2 GB per file**, unlimited releases) | Stores individual highlight `.mp4` clips and the **combined highest-res highlight reel** |
| **Cloudflare Worker** | Tiny free serverless script running on Cloudflare's global network | Streams GitHub Release `.mp4` files with proper `video/mp4` headers so iPhones/Safari play inline instead of downloading |
| **Dependabot** | GitHub's built-in dependency update bot | Checks weekly for outdated or vulnerable Python/GitHub Action packages and opens **grouped** update PRs (`python-deps` and `actions-deps`) to keep PR noise minimal |

---

## 2. Big Picture: System & Video Streaming Architecture

Instead of paying for video servers or cloud GPUs, we do **heavy AI analysis locally for free** and host only tiny JSON files + static HTML on GitHub Pages while videos live on GitHub Releases:

```mermaid
flowchart LR
    Raw["Raw 4K Match / GK Video"] --> Cut["Individual Clips + Combined High-Res Reel (FFmpeg)"]
    Raw --> AI["Local Python AI Pipeline (pipeline/)"]
    AI --> JSON["Lightweight Tracking JSONs (<100 KB/clip)"]
    Cut --> GHRel["GitHub Releases (Free, <=2 GB/file)"]
    GHRel --> CF["Cloudflare Worker (video/mp4 + Range)"]
    JSON --> GHPages["GitHub Pages (index.html, match.html, gk.html)"]
    CF --> Browser["Phone / Laptop Browser (Synced Video + 2D/3D)"]
    GHPages --> Browser
```

### Why Do We Need a Cloudflare Worker in Front of GitHub Releases?
GitHub Releases sends `.mp4` files labeled as `application/octet-stream` ("generic download file"), which causes iOS Safari to download instead of playing inside `<video>`. Our ~70-line proxy (`worker/cloudflare_worker.js`) fixes that cleanly:

```mermaid
sequenceDiagram
    participant Phone as "Phone / Browser"
    participant CF as "Cloudflare Worker"
    participant GH as "GitHub Releases"
    Phone->>CF: "GET /match-20261219/HL_08.mp4 (Range: bytes=0-1MB)"
    Note over CF: "1. Validate path with strict allowlist (blocks SSRF)"
    CF->>GH: "Forward GET + Range header"
    GH-->>CF: "206 Partial Content (Content-Type: application/octet-stream)"
    Note over CF: "2. Rewrite Content-Type -> video/mp4 + Edge Cache"
    CF-->>Phone: "206 Partial Content (video/mp4 -> plays & scrubs instantly!)"
```

---

## 3. Match 2D Tactical Tracking (`pipeline/match_tactics_tracker.py`)

Converting a single sideline camera into a top-down 2D tactical radar happens in **5 stages**:

```mermaid
flowchart LR
    S1["1. 4-Anchor Calib\n(Pixels -> Meters)"] --> S2["2. Pan Tracking\n(SIFT + Cross-Fade)"]
    S2 --> S3["3. 6-Tile 4K YOLO\n(+ Foot Recovery)"]
    S3 --> S4["4. Filter & Memory\n(2.5s ID, GK, No Refs)"]
    S4 --> S5["5. Physics Ball\n(0 Zigzag + Goal)"]
```

### Stage 1 & 2: Mapping Camera Pixels to Real Pitch Meters (Homography & SIFT)
- **Homography (Perspective Mapping Matrix):** A 3×3 math matrix that flattens a tilted camera view of the grass into a top-down `101.2 m × 62.0 m` map — so any player's foot pixel `(u, v)` converts directly into real meters `(X, Y)`.
- **4 Anchors (`left`, `mid`, `center`, `right`) & Auto-Assisted Helper (`pipeline/calibrate_pitch_helper.py`):** Because the sideline camera pans left and right, we calibrate 4 reference views using painted white lines (18-yd box, 6-yd box, center circle, halfway line). `calibrate_pitch_helper.py extract` highlights white lines on turf with a 200 px grid, and `fit [--fit-lens]` solves homographies plus an optional radial lens distortion coefficient (`lens_k1`) with 4K reprojection RMSE **`<= 20 px`** (~0.25–0.4 m on the field).
- **SIFT (Scale-Invariant Feature Transform):** Finds hundreds of stationary visual "fingerprints" (buildings, fences, goalposts, trees) in each frame to measure exactly how far the camera panned from the nearest calibrated anchor.
- **Zero-Lag Anchor Cross-Fade, Hysteresis & Painted Box-Line + Radial `k1` Refinement:** When panning between anchors, anchor-switch hysteresis (`1.45×` margin) + short-island suppression (`<= 0.8 s`) prevents `A -> B -> A` ping-pong splits, and symmetric `±5`-frame cross-fade keeps transitions smooth. Every `2.5 Hz` keyframe then runs **`refine_homog_with_pitch_lines()`**, extracting crisp white-on-turf painted lines (18-yd boxes, 6-yd boxes, penalty arcs, halfway line, center circle) and jointly optimizing `(H, lens_k1)` against the white-line distance transform — eliminating wide-angle barrel curve and background tree-parallax drift so players sit accurately on the real box lines across the full 4K frame. On unrefined fallback frames, `blend_multi_anchor_pitch()` smoothly blends strong secondary anchors (`>= 45` inliers, `>= 14 m` apart, `<= 10 m X / <= 6 m Y` guard).
- **Post-Tracking Ball-Guided 1440p Web Framing (`cut_and_zoom_clips.py --tactics-dir`):** After 2D tracking finishes, 1440p web clips can be framed directly from the real tracked 2D ball (`2×` weighted) and active nearby players (`<= 24 m` of the ball) projected back into 4K coordinates so the ball and attacking action stay centered cleanly.

### Stage 3: 6-Tile 4K Detection & Bottom-Occlusion Foot Recovery
A single resized YOLO pass misses tiny players on the far touchline and small white balls. We slice every 4K frame into **6 overlapping tiles**:
- **4 Zoomed Far-Band Tiles (`1.5×` magnified)** along the upper pitch so distant players and balls stay sharp.
- **2 Near-Band Tiles (`1.0×`)** reaching all the way to the bottom edge (`y = 2160`) with a **`400 px` vertical overlap** so foreground wingers near the bottom edge are never cut off. Tile NMS checks both IoU (`> 0.25`) and **clipped-body containment (`inter / min_area > 0.62`)**, preferring the fuller body box so a tile seam chopping a goalkeeper's or player's legs never spawns a second duplicate dot.

**What Bottom-Occlusion Foot Recovery Does:**
```mermaid
flowchart LR
    BBox["Rear Player's Legs Hidden\nBehind Front Player"] --> CutBox["YOLO Box Stops at Waist\n(Projects ~5m Too Far Back!)"]
    CutBox --> Check{"Box Bottom Inside Front Player\nAND Height < 78% Expected?"}
    Check -- "Yes" --> Fix["Estimate True Ground Foot\nFrom Head Y + Front Player Scale"]
    Check -- "No" --> Keep["Use Normal Shoe-Sole Foot Y"]
    Fix --> Pitch["Accurate (X, Y) Pitch Position"]
    Keep --> Pitch
```

### Stage 4: Jersey Colors, Filtering Non-Players & Persistent Player Memory
- **HSV & LAB Color Spaces (Plain English):** Instead of raw Red/Green/Blue (which breaks when a player runs from bright sunlight into dark shade), **HSV** separates *Hue* (color tint like Orange vs Sky-Blue vs Yellow), *Saturation* (vividness), and *Value* (brightness), while **LAB** compares a jersey's lightness directly against the grass right beside their feet!
- **Keeping Real Players & Goalkeepers, Filtering Everything Else:**
  - **Referees & Assistant Referees:** Bright yellow (`H 22–32`), pale cream-yellow (`H 10–31`, low saturation, zero blue), and sunlit blown-out cream/white referee shirts (`S ≤ 48, V ≥ 165`, zero orange/blue/lime) are rejected **outside** the penalty box.
  - **Yellow/Lime Goalkeeper Protection:** Inside the penalty box, the referee filter is disabled and distinct neon lime/yellow GK jerseys (`H 30–62`) get priority as **`GK`**. Behind-the-goal-line detections (`X < -0.35 m` or `X > L + 0.35 m`) are accepted **only** when they carry goalkeeper kit evidence (`gk_ev ≥ 0.12`), blocking spectators standing behind the goal net.
  - **Corner Flags, Behind-Net & Corner-Walkway Outsiders:** Stationary corner poles (`< 1.2 m` movement), tracks trapped entirely inside an extreme far-corner walkway pocket (`≤ 8.5 m × 9.0 m`, `rad65 < 3.2 m`), and non-GK spectators lingering behind/beside goalposts (`med_x < 2.2 m`, `rad65 < 2.6 m`, `gk_avg < 0.14`) are automatically removed.
- **Persistent Player Memory & Strict Team/GK Guards (Why 2D Doesn't Randomly Add, Drop, or Swap Players):** Mature tracks (`>= 10` frames) remember occluded players for up to `2.5 s` while brief newborn stubs (`< 10` frames) expire after `0.8 s` so glitches can never wake up to steal real defenders. Both live association and tracklet merging enforce strict team-color consistency (never merging a Blue defender into an Orange attacker), and `_assign_side_gk()` stitches overlapping split GK tracklets (`< 4.5 m`) while trimming any clipped-leg non-GK clone within `< 2.4 m` of the goalkeeper.
```mermaid
flowchart LR
    Det["Current Frame Detections"] --> Match["Team-Consistent Velocity Matching\n(Remembers Hidden Players up to 2.5s)"]
    Match --> Stitch["Handoff Track Stitcher\n(Merges Parallel Pan Tracks)"]
    Stitch --> Birth["Anti-Flicker Gate\n(Must Persist >= 0.8s)"]
    Birth --> GKStitch["GK Tracklet Stitcher\n(One Continuous GK Dot, <= 7.2 m/s)"]
    GKStitch --> Stable["Stable 2D Pitch (<= 11/team, Long IDs)"]
```

### Stage 5: Physics Ball Solver, Turf-Stain Rejection & Carrier Memory (`solve_physics_ball_trajectory`)
YOLO often mistakes white shorts, bright yellow socks, or **painted white ground stains** for a football. Before the solver runs, **`is_static_turf_stain()`** projects every candidate ball's ground point `(wx, wy)` into frames `±0.6 s` and `±1.2 s` away (plus rejects flat horizontal ovals `w/h > 1.50`) — if a bright neutral white spot stays painted on the exact same patch of turf, it is dropped immediately. Then our **2nd-Order Viterbi DP** enforces **ball motion-forecast continuity** across secondary chains (blocking empty-grass teleports off the velocity cone) and **possession-carrier memory** (smoothly following a tracked breakaway dribbler across occlusions up to `4.2 s` into the finishing shot):

```mermaid
flowchart LR
    RawB["Raw YOLO\nBall Boxes"] --> F1["1. Drop Shorts\n& Yellow Socks"]
    F1 --> F2["2. Drop Static\nGrass Spots"]
    F2 --> DP["3. Viterbi Physics\n(<=28 deg Free,\n<=34 m/s Cross)"]
    DP --> Comp["4. Fill Occlusions\n(<=1.4s Pass &\nGoal Finish)"]
```

---

## 4. Live Tap-to-Track Player Speed (`km/h`) in `match.html`

When you click or tap any player dot on the 2D pitch (playing or paused):

```mermaid
flowchart LR
    Tap["Click / Tap Player Dot\n(24 px Touch Radius)"] --> Win["0.4s Centered Window\n(Frames t-0.2s to t+0.2s)"]
    Win --> Math["Convert m/s -> km/h\n(x 3.6, Clamped 0..36 km/h)"]
    Math --> EMA["EMA Smooth (alpha=0.22)\nNo Jitter at 60 fps"]
    EMA --> UI["Pulsing Halo + Floating km/h Badge\n+ HUD Pace Zone & Peak Speed"]
    UI --> Follow["Brief Occlusion (< 0.8s)?\nAuto Re-Attach to Nearest Same-Team Player"]
```

- **EMA (Exponential Moving Average):** Blends `22%` of the newest speed reading with `78%` of the previous frame's reading so numbers glide smoothly instead of flickering wildly.
- **Pace Zones:** `< 6 km/h` Walk (gray), `6–14` Jog (green), `14–21` Run (amber), `≥ 21 km/h` Sprint (red-orange).

---

## 5. Goalkeeping 3D Rigid-Bone Skeleton Lab (`pipeline/gk_*`)

Off-the-shelf 3D pose estimators guess depth from a single camera, causing skeletons behind a goal net to compress like rubber or lean *backward* instead of forward. Our streamlined pipeline calibrates once up front, skips redundant MediaPipe Heavy inference, solves 3D IK in parallel across CPU cores, and renders tracking-guided 1440p web clips *after* tracking:

```mermaid
flowchart LR
    Calib["1. Static 3D Calib\n+ 18-yd Box-ROI Scan"] --> Cut["2. Lossless Raw 4K\n(-c copy, 79x Faster)"]
    Cut --> Pose2D["3. Single-Pass YOLO\n(--skip-mp + KP Cache)"]
    Pose2D --> IK["4. Parallel 6w 2D-IK\n(Cached KPs, Rigid Bones)"]
    IK --> Frame["5. Post-Tracking 1440p\n(GK + Far-Threat Framing)"]
    Frame --> View3D["6. gk.html 3D Lab\n(±1f Stepper & Coverage)"]
```

- **IK (Inverse Kinematics) & Cached 2D Keypoints (`--kp-cache-dir`):** Instead of letting joints float freely, we lock every bone to real human lengths (torso `0.53 m`, upper arm `0.30 m`, forearm `0.27 m`, thigh `0.42 m`, shin `0.41 m`) and rotate the joints until the 3D skeleton's shadow lands right on top of the 4K video pixels (`~1.1–4.0 px` accuracy). Using `--skip-mp` skips the redundant CPU MediaPipe Heavy pass, `--kp-cache-dir` caches Pass-1 4K YOLO keypoints (`kp_<id>.npz`) so `gk_ik_3d_solver.py` skips the 2nd 4K video decode & YOLO pass entirely (lazy-loading YOLO only on cache miss or drift re-track), and `--workers 6` solves overlapping frame chunks in parallel across CPU cores (**`~5–8×` faster** end-to-end).
- **Why Forward Lean Works Automatically:** Because a rigid `0.53 m` torso looks shorter on camera when you crouch forward (perspective foreshortening), the IK optimizer *must* tilt the torso forward (`+25° to +38°`) to match the real 4K shoulder & hip pixels!
- **Anti-Inversion & Background-Player De-Spiking (Dives & Rolls):** During a fast dive roll, pose detectors can briefly mistake bright white socks for a head (180° flip) or jump onto a background defender. Our solver runs a bidirectional trajectory **de-spiker** before 4K cropping, locks mid-dive torso orientation for up to `2.5 s` until the keeper recovers upright, bounds lateral roll to `±93°`, adds a head-above-feet gravity prior, smoothly interpolates joint angles across rejected dive-roll frames, and clamps root speed (`≤ 8.4 m/s`).
- **Box-Line-Anchored GK Re-Tracking, Close-Wing Coverage & Cleat-Proof Ball Tracking (`--retrack-box` / `--att-kit`):** When a keeper walks behind a vertical goalpost (e.g., setting up a goal kick on the 6-yard line), narrow crop trackers can lose the keeper and latch onto a distant outfield player. Using the calibrated FIFA **goal line (`Y = 0`), 6-yard box (`|X| ≤ 9.16 m, Y ≤ 5.5 m`), and 18-yard box (`|X| ≤ 20.16 m, Y ≤ 16.5 m`)** together with perspective-expected body height (`f × 1.68 / dist`), `retrack_gk_box_anchored()` auto-triggers on drift using fast sequential `cap.grab()` decoding, bridges goalpost occlusions smoothly, and anchors depth to the **planted (lower) foot**. In Pass 1 (`gk_mocap_tier2_v3.py`), dedicated close left/right-wing tiles + kit-consistent 1v1 striker tracking (`--att-kit light|dark`, `1.5 s` occlusion bridging) keep near-post attackers and teammates visible even during 1v1 slides beside the GK, while `is_warm_cleat_patch()` + cross-segment teleportation guards block neon-pink/orange cleats from spoofing the ball at box center.
- **Post-Tracking 1440p Framing (`cut_and_zoom_clips.py --web-only`):** After 3D tracking finishes, web clips are framed directly from real tracked GK + live ball + box attackers (`Y ≤ 18 m`) with pitch-band vertical bias — trimming wasted sky and automatically widening out to `1.0×` whenever a far-side attacker threatens.
- **Exact 2D Angular GK–Goalpost Coverage & Frame-by-Frame Dive Lab (`gk.html`):** Shot-angle coverage is computed by positive-depth ray-angle intersection (`atan2` rays from the ball/shooter to the calibrated `±3.66 m` goalposts intersected with the keeper's reach arc), strictly gated to live forward shooting sectors (`sy > gy + 1.2 m`, `|sx| ≤ sy × 1.05 + 3.66 m`). When the real ball is tracked, only the ball drives the cone — preventing parried balls rolling wide or near-bench noise from inverting or stretching coverage across to the far goalpost. Coaches can also inspect explosive saves one frame at a time with **`◀ -1f` / `+1f ▶`** buttons (or `,` / `.` keyboard shortcuts), showing exact frame index (`fN`), lateral push-off speed (`Push: X.X m/s`), and glove span (`Span X.XX m`).

---

## 6. Combined High-Res Reels, Automated Checks & Weekly Security

```mermaid
flowchart LR
    Gate["Fail-Fast Pre-Publish Gate\n(audit --strict + pytest)"] --> Rel["Build Combined High-Res Reel\n& Upload GitHub Release"]
    Trigger["Push / PR / Weekly Monday Cron"] --> J1["Job 1: Code Security & Tests\n- Bandit SAST scan\n- audit_data.py (Privacy, Secrets, Schema, JS)\n- pytest (18 Unit & Physics Tests)"]
    Trigger --> J2["Job 2: Dependency CVE Scan\n- pip-audit vs PyPI / OSV Advisories"]
    Dep["Weekly Dependabot\n(Monday 04:00 UTC)"] --> PR["Grouped Security & Version PRs (python-deps & actions-deps)"]
```

- **Fail-Fast Pre-Publish Gate (`pipeline/publish_release.py`):** Runs `audit_data.py --strict` and `pytest` **before** building reels or uploading any video assets to GitHub Releases (supports `--dry-run` for local verification).
- **Lossless Raw Cuts & Combined Highest-Res Highlight Reel (`cut_and_zoom_clips.py` & `build_combined_reel.py`):** Local raw 4K cuts default to lossless `-c copy` (~79× faster than re-encoding). When combining clips in `stats.json` order under GitHub Releases' 2 GB cap (`≤ 1.94 GB`), FFmpeg uses **lossless stream-copy (`-c copy`)** in a few seconds with zero quality loss; otherwise it encodes at the highest H.264 bitrate that fits under `1.94 GB` with `+faststart`.
- **Privacy & Integrity Guard (`pipeline/audit_data.py`):** Automatically blocks any `/Users/` or `/home/` path leaks, secret tokens, duplicate player IDs, `> 11` players/team, teleporting goalkeepers, upside-down 3D GK skeletons, GK root jump spikes (`> 0.45 m/frame`), or broken HTML/JS syntax.

---

## 7. Practical Advice for Future Analyses

1. **Verify overlays on 1–2 clips first** before running a full 20-clip match batch.
2. **Never trust automated camera scoreboards** — verify goals directly from the video.
3. **Focus on ball & box action, not crowd noise** — friendly matches have ambient chatter and no whistles.
4. **Pick the right jersey color mode** in calibration JSON (`orange_vs_blue` vs `light_vs_dark`).
5. **Keep raw videos outside Git:** Store 20+ GB recordings locally, upload highlight clips + the combined highest-res reel to GitHub Releases via `./publish_match.sh` or `./publish_gk.sh`, and keep the repo lightweight forever.
