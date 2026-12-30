# 🧠 Technical Guide — How Everything Works (Beginner-Friendly)

> **Language / 語言切換:** **English** | [繁體中文（香港）](TECHNICAL.zh-HK.md)

This guide explains the full system from raw 4K camera footage to interactive 2D tactical maps, 3D goalkeeping skeletons, and free high-res video streaming — in plain language with diagrams.

---

## 1. System Overview (Big Picture)

Instead of paying for expensive video servers or cloud GPU APIs, this project splits the work cleanly into **local AI analysis** (free, runs on your own laptop) and **static web hosting** (free forever on GitHub + Cloudflare):

```mermaid
flowchart LR
    Raw["4K Match / GK Video"] --> Cut["Highlight Clips + Combined High-Res Reel"]
    Raw --> AI["Python Pipeline (pipeline/)"]
    AI --> JSON["Lightweight JSONs (<100 KB/clip)"]
    Cut --> GHRel["GitHub Releases (Unlimited Free, <=2 GB/file)"]
    GHRel --> CF["Cloudflare Worker (video/mp4 + Range Streaming)"]
    JSON --> GHPages["GitHub Pages (index.html, match.html, gk.html)"]
    CF --> Browser["Phone / Laptop Browser (Synced Video + 2D/3D Canvas)"]
    GHPages --> Browser
```

### Why Use a Cloudflare Worker in Front of GitHub Releases?
GitHub Releases gives you **unlimited free hosting** for files up to **2 GB** each, which is awesome for 4K football videos. However, GitHub serves `.mp4` assets with the HTTP header `Content-Type: application/octet-stream` (which tells iPhones and Safari to *download* the file instead of playing it inline).

The tiny proxy in `worker/cloudflare_worker.js` (~70 lines of JS, free Cloudflare tier) sits in front of GitHub Releases and:
1. Validates the URL path against a strict regex allowlist (preventing SSRF or path traversal),
2. Forwards `Range` byte headers so scrubbing/seeking works instantaneously,
3. Rewrites `Content-Type` to `video/mp4` and caches video chunks at Cloudflare's edge.

---

## 2. How 11v11 Match 2D Tactical Tracking Works (`pipeline/match_tactics_tracker.py`)

Turning a single sideline camera into a top-down FIFA tactical radar takes **5 stages**:

```mermaid
flowchart TD
    A["1. 4-Anchor Pitch Calibration\n(Left / Mid / Center / Right)"] --> B["2. Zero-Lag Homography Cross-Fade\n(Smooth camera pan tracking)"]
    B --> C["3. 6-Tile High-Recall YOLO11s\n(4 zoomed far tiles + 2 near tiles)"]
    C --> D["4. Persistent Player Memory\n(Occlusion foot recovery, Ref/Flag/GK logic)"]
    D --> E["5. Physics Ball Solver\n(2nd-Order Viterbi DP + Goal Completion)"]
```

### Stage 1: Pitch Geometry & 4-Anchor Homography Calibration
A camera sees the flat football pitch in perspective (parallel lines appear to converge). A **3×3 homography matrix (`H`)** mathematically converts any pixel `(u, v)` on the video into real-world pitch meters `(X, Y)` on a `101.2 m × 62.0 m` (or `68.0 m`) pitch.

- Because an auto-tracking camera (like XbotGo Falcon) pans left and right, we calibrate **4 reference anchor frames** (`left`, `mid`, `center`, `right`) by clicking known painted pitch landmarks (18-yard box corners, 6-yard box, goalposts, center circle, halfway line).
- Tip we learned the hard way: **Never force wide-angle-curved bottom touchline points into a straight pinhole homography** — it warps the penalty box by up to 5 meters! Using crisp interior painted lines keeps reprojection error around **11–20 pixels on 4K** (~0.25–0.4 m real-world accuracy).

### Stage 2: Bidirectional SIFT Matching + Zero-Lag Pan Cross-Fade
For every clip (sampled at `10 fps`):
1. OpenCV **SIFT** matches static background features (buildings, fences, trees, turf lines) on each keyframe against the 4 calibrated anchors.
2. If a fast pan causes motion blur on a frame, **bidirectional chaining** walks forward and backward from the nearest locked anchor.
3. **Zero-Lag Cross-Fade:** Whenever the camera hands off from one anchor to another (e.g., `mid → left`), tiny calibration differences can cause a 3–5 m step jump that would split every player into two overlapping tracks. A symmetric 7-frame Gaussian cross-fade around anchor transitions smooths the step cleanly with **zero motion lag**.

### Stage 3: Tiled 4K Detection + Bottom-Occlusion Foot Recovery
A single downscaled YOLO pass misses small players on the far touchline and the white football. Instead, we crop each 4K frame into **6 overlapping tiles**:
- **4 zoomed far-band tiles (`1.5×` magnified)** covering the upper/far half of the pitch so distant players and balls stay crisp,
- **2 near-band tiles (`1.0×`)** extending all the way down to `y = 2160` with a **`400 px` vertical overlap** so tall foreground wingers near the bottom edge are never clipped or dropped on a tile seam.

**Bottom-Occlusion Foot Recovery:** When Player A stands behind Player B, YOLO's bounding box for Player A stops at Player B's waist instead of reaching the ground — projecting Player A ~5 m too far upfield! Whenever a box bottom stops inside a closer overlapping player's body and is `< 78%` of expected perspective height, we recover Player A's true ground-plane foot `Y` from their head height and the occluder's perspective scale.

### Stage 4: Jersey Classification, Referee/Flag Filtering & Persistent Player Memory
- **Team Classification:** Uses lighting-invariant HSV (Orange vs Sky-Blue) or LAB lightness relative to local grass (Light vs Dark), voting mostly on isolated non-overlapping frames so tackles don't confuse team colors.
- **Smart Referee, Corner-Flag, & Spectator Rejection:**
  - Rejects bright yellow Assistant Referees (`H 22–32`) and pale cream-yellow Main Referees (`H 10–31`, low saturation, zero blue) **outside** the goalkeeper penalty box.
  - **Exempts the goalkeeper box** and scores distinct neon lime/yellow-green GK kits (`H 30–62`) so moving yellow-jersey goalkeepers are always preserved and prioritized as `GK`!
  - Widens the goal-mouth X margin (`±3.5 m`) so goal-line/leaping keepers aren't clipped, while filtering motionless non-team spectators behind the goalposts (`rad65 < 0.65 m`, zero team/GK color).
  - Removes stationary corner flags/poles (`rad65 < 1.2 m` near pitch corners on evenly spaced interpolated frames).
- **Persistent Player Memory:**
  - Keeps occluded players in memory for **2.5 seconds** with exponentially damped velocity projection and team-consistency penalties so tracks don't steal opponents' IDs.
  - Stitches parallel handoff tracks and enforces an anti-flicker minimum lifetime (`≥ 0.8 s`) so players don't randomly pop in or double-count.
  - Stitches split GK tracklets into one continuous white-ringed `GK` dot and clamps GK speed (`≤ 7.2 m/s`) to eliminate box-edge jitter.

### Stage 5: Physics-Coupled Ball Trajectory Solver (`solve_physics_ball_trajectory`)
Raw YOLO ball detections contain many false positives (white shorts, bright yellow socks, turf markers, spare balls). Our ball solver enforces real football physics:
1. **White-Shorts & Bright-Sock Filter:** Rejects low-confidence detections inside player torsos AND rejects inner-core warm yellow/orange detections (`warm ≥ 22%`) that come from neon socks/cleats.
2. **Static Marker Rejection:** Rejects detections stuck in empty grass (`≥ 5` hits far from all players).
3. **2nd-Order Edge Viterbi DP:** Scores candidate trajectories over directed frame edges `(i → j)` with hard physical laws:
   - **Free-flight law:** When no player is within `2.8 m`, a ball **cannot** turn `> 28°` (zero mid-air zigzags!) and **cannot** self-accelerate.
   - **Player contact:** Passes, cutbacks, and shots may change direction/speed right at player feet (`≤ 2.8 m`), with bonuses when aimed at teammates or the goal mouth.
   - **Global cross-chain reachability (`≤ 34 m/s`):** Prevents a lower-scoring false chain from teleporting the ball across the pitch.
4. **Occluded Pass & Goal-Finish Completion (`complete_occluded_ball_paths`):**
   - Bridges short occluded pass gaps (`≤ 1.4 s`) with smooth turf-drag deceleration.
   - On confirmed `type == "goal"` clips (unless flagged `off_camera_goal: true`), trims any frozen post-shot shoe/shorts tail and completes the occluded finishing shot cleanly across the goal line into the net.

---

## 3. How Live Tap-to-Track Player Speed (`km/h`) Works (`match.html`)

When you tap any player dot on the 2D pitch in `match.html`:
1. The canvas hit-tests your tap against the rendered pixel coordinates of every player in the current frame (`24 px` touch radius).
2. Speed is computed from a **centered `0.4 s` window** (`±2 frames` at `10 fps`):
   $$\text{speed}_{\text{km/h}} = \text{clamp}\!\left(\frac{\sqrt{(x_{t+0.2} - x_{t-0.2})^2 + (y_{t+0.2} - y_{t-0.2})^2}}{\Delta t} \times 3.6,\; 0,\; 36\right)$$
3. An exponential moving average (`alpha = 0.22`) keeps the live floating badge smooth at `60 fps` while the clip plays, color-coded by pace zone (`< 6` Walk, `6–14` Jog, `14–21` Run, `≥ 21 km/h` Sprint), and tracks live peak speed.
4. If the tracked player briefly disappears behind another player (`< 0.8 s`), `match.html` automatically re-attaches to the closest same-team player within `4.0 m` of their predicted position.

---

## 4. How Goalkeeping 3D Rigid-Bone Skeleton Analysis Works (`pipeline/gk_*`)

```mermaid
flowchart LR
    GK4K["Behind-the-Goal 4K Fisheye Clip"] --> Calib["Equidistant Fisheye Calibration\n(Goalposts + 6yd/18yd Box)"]
    Calib --> T2["gk_mocap_tier2_v3.py\n(YOLO11m-Pose + Multi-Player + 3D Gravity Ball)"]
    T2 --> IK["gk_ik_3d_solver.py\n(Rigid-Bone 2D-IK Optimizer)"]
    IK --> Bio["gk_biomechanics.py\n(Anatomical Limits + Turf Contact)"]
    Bio --> Web3D["gk.html 3D Interactive Viewer\n(6 Camera Angles, Synced 30fps)"]
```

- **Why naive 3D pose estimation fails behind a goal net:** Off-the-shelf 3D pose models guess depth from a single view, causing limbs to expand/compress like rubber and sometimes flipping a crouching keeper to lean *backward* instead of forward!
- **Our 2D-Reprojection-Locked Rigid-Bone IK Solver (`gk_ik_3d_solver.py`):**
  - Hard-wires real adult anthropometric bone lengths (torso `0.53 m`, upper arm `0.30 m`, forearm `0.27 m`, thigh `0.42 m`, shin `0.41 m` — **zero** bone expansion/compression).
  - Directly minimizes 4K pixel reprojection error against YOLO11m-pose 2D keypoints through the calibrated fisheye lens model (`~1.4–10 px` accuracy).
  - Because the torso bone is rigid (`0.53 m`), matching crouched 2D shoulder-to-hip pixels **automatically recovers the true forward lean angle (`+25° to +38°`)** instead of leaning backward!
  - Enforces anatomical elbow/knee hinge limits (never hyper-extends) and turf contact (`min_Z ≥ 0.04 m`).

---

## 5. Quality Verification, Testing & Security Architecture

### Automated Verification Checklist (`pipeline/audit_data.py`)
Every release and CI run automatically checks:
- **Privacy & Secrets:** Zero `/Users/`, `/home/`, `C:\Users\` paths; zero GitHub/Google/AWS tokens or private keys.
- **Match Data:** Every clip in `stats.json` has a valid `tactics_XX.json`, `0` duplicate player IDs per frame, `≤ 11` players per team simultaneously, and smooth GK velocity (`≤ 8.5 m/s`).
- **GK Data:** Every clip in `stats.json` has a valid `mocap_XX.json` with rigid torso bone variance (`CV ≤ 0.15`).
- **Frontend JS:** Inline `<script>` blocks in `index.html`, `match.html`, and `gk.html` pass `node --check`.

### Combined Highest-Resolution Highlight Reel (`pipeline/build_combined_reel.py`)
- Reads clip order directly from `stats.json` so the combined reel matches the dashboard sequence.
- Uses **lossless FFmpeg stream-copy (`-c copy`)** when all clips share the same codec & resolution and total size fits safely under GitHub Releases' 2.0 GB per-asset cap (`≤ 1.94 GB`).
- Automatically falls back to the highest-bitrate hardware/CPU H.264 encode (`+faststart`) that fits cleanly under `1.94 GB` when clips are larger or mixed-resolution.

### Periodic Security Scanning (`.github/`)
- **Dependabot (`.github/dependabot.yml`):** Opens weekly PRs for vulnerable or outdated `pip` and `github-actions` packages.
- **GitHub Actions (`.github/workflows/security-and-ci.yml`):** Runs on every push, PR, and weekly Monday cron (`0 3 * * 1`):
  1. `pip-audit` — checks every installed Python package against PyPI/OSV CVE advisories,
  2. `bandit` — static security analysis across `pipeline/`,
  3. `pipeline/audit_data.py` — data integrity, privacy, secret & JS syntax verification,
  4. `pytest -v tests/` — unit tests for ball physics, referee/GK classifiers, rigid-bone biomechanics, and reel ordering.

---

## 6. Practical Tips & Advice for Future Matches

1. **Always visually verify before publishing:** Inspect the overlay JPEGs (for Match) or side-view overlay video (for GK) on 1–2 clips first before running a full 20-clip batch.
2. **Don't trust on-screen scoreboard overlays:** Automated camera scoreboards often miscount goals — verify goal timestamps directly against the video.
3. **Never rely on crowd noise alone:** Friendly matches have ambient chatter and no whistles; detect events from ball/box motion and confirm visually.
4. **Match kit color mode to the match:** Set `"color_mode": "orange_vs_blue"` in calibration JSON when teams wear distinct Orange vs Sky-Blue kits, or `"light_vs_dark"` when a team wears mixed light jerseys (White/Orange) against dark jerseys (Blue/Black).
5. **Keep raw videos outside the Git repo:** Store 20+ GB raw recordings on local/external drives, upload highlight clips + the combined highest-res reel to GitHub Releases via `./publish_match.sh` or `./publish_gk.sh`, and keep the Git repository tiny (`< 5 MB`) forever.
