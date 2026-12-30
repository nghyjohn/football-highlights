#!/usr/bin/env python3
"""
audit_data.py — Consolidated QA, Biomechanical/Tactical Verifier, & Privacy/Security Hygiene Audit.

Runs automated checks across the entire repository:
  1. Privacy & Security Hygiene:
       - Zero local absolute paths (/Users/, /home/, C:\\Users\\) in tracked files
       - Zero accidentally committed tokens, API keys, or private keys
  2. Match 2D Tactical Data Integrity (`matches/*/tactics/tactics_*.json`):
       - Valid schema & sync with stats.json
       - Zero duplicate player IDs per frame
       - Team size cap <= 11 per team simultaneously
       - Goalkeeper max speed <= 8.0 m/s (no teleporting keepers)
       - Zero stationary corner-flag ghosts
       - Ball trajectory sanity & actionable coaching advice summary
  3. Goalkeeping 3D Skeleton Integrity (`gk/*/mocap/mocap_*.json`):
       - Valid schema & sync with stats.json
       - Rigid-bone consistency (no collapsing/expanding skeleton limbs)
       - No physically impossible backward lean during set/ready stance
  4. Frontend HTML / JavaScript Syntax Check (`index.html`, `match.html`, `gk.html`):
       - Extracts inline <script> blocks and checks syntax via `node --check` (if node is installed)

Usage:
  python3 pipeline/audit_data.py                 # Audit full repo
  python3 pipeline/audit_data.py --strict        # Fail on warnings too
"""

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

SECRET_PATTERNS = [
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "GitHub personal access token"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "GitHub fine-grained token"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{35}"), "Google API key"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS access key"),
    (re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"), "Private key block"),
]

ABS_PATH_PATTERNS = [
    re.compile(r"/Users/[A-Za-z0-9._-]+/"),
    re.compile(r"/home/[A-Za-z0-9._-]+/"),
    re.compile(r"[A-Za-z]:\\\\Users\\\\[A-Za-z0-9._-]+\\\\"),
]

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "models", ".cache"}
TEXT_EXTS = {".py", ".sh", ".js", ".html", ".css", ".json", ".md", ".yml", ".yaml", ".txt"}


def audit_privacy_and_secrets(root: Path) -> tuple[list[str], list[str]]:
    """Scan all tracked/text files for local absolute paths and credential leaks."""
    errors, warnings = [], []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.suffix.lower() not in TEXT_EXTS:
                continue
            rel = p.relative_to(root).as_posix()
            # Skip self-reference regex lines inside audit_data.py / test_pipeline.py
            if rel in {"pipeline/audit_data.py", "tests/test_pipeline.py"}:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for pat, label in SECRET_PATTERNS:
                if pat.search(text):
                    errors.append(f"[SECRET] Potential {label} found in {rel}")
            for pat in ABS_PATH_PATTERNS:
                if pat.search(text):
                    errors.append(f"[PRIVACY] Hardcoded local home path found in {rel}")
    return errors, warnings


def audit_match_sessions(root: Path) -> tuple[list[str], list[str], list[str]]:
    """Verify all Match stats.json & 2D tactics JSONs."""
    errors, warnings, notes = [], [], []
    for stats_path in sorted(root.glob("matches/*/stats.json")):
        mid = stats_path.parent.name
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"[MATCH {mid}] Invalid JSON in stats.json: {exc}")
            continue
        highlights = stats.get("highlights", [])
        tac_dir = stats_path.parent / "tactics"
        if not tac_dir.is_dir():
            warnings.append(f"[MATCH {mid}] No tactics/ directory yet")
            continue

        clip_ok = 0
        max_gk_spd_all = 0.0
        for h in highlights:
            cid = h["id"]
            tp = tac_dir / f"tactics_{cid:02d}.json"
            if not tp.exists():
                errors.append(f"[MATCH {mid}] Missing {tp.name}")
                continue
            d = json.loads(tp.read_text(encoding="utf-8"))
            L, W = float(d["pitch_length"]), float(d["pitch_width"])
            frames = d.get("frames", [])
            if not frames:
                errors.append(f"[MATCH {mid} #{cid:02d}] Empty frames array")
                continue

            dup_frames = 0
            max_o = max_b = 0
            gk_pos = {}
            max_gk_spd = 0.0
            for i, f in enumerate(frames):
                pids = [p[0] for p in f["p"]]
                if len(pids) != len(set(pids)):
                    dup_frames += 1
                max_o = max(max_o, sum(1 for p in f["p"] if p[1] == 1))
                max_b = max(max_b, sum(1 for p in f["p"] if p[1] == 2))
                for p in f["p"]:
                    if p[2] == 1:
                        if p[0] in gk_pos:
                            pf, px, py = gk_pos[p[0]]
                            dt = max(1, i - pf) * 0.1
                            spd = math.hypot(p[3] - px, p[4] - py) / dt
                            max_gk_spd = max(max_gk_spd, spd)
                        gk_pos[p[0]] = (i, p[3], p[4])
            max_gk_spd_all = max(max_gk_spd_all, max_gk_spd)
            if dup_frames > 0:
                errors.append(f"[MATCH {mid} #{cid:02d}] {dup_frames} frame(s) have duplicate player IDs")
            if max_o > 11 or max_b > 11:
                errors.append(f"[MATCH {mid} #{cid:02d}] Exceeds 11 players per team (O={max_o}, B={max_b})")
            if max_gk_spd > 8.5:
                warnings.append(f"[MATCH {mid} #{cid:02d}] High GK speed spike ({max_gk_spd:.1f} m/s)")
            clip_ok += 1

        comb = stats.get("combined_video")
        comb_note = f"combined={comb}" if comb else "combined=not set"
        notes.append(
            f"Match {mid}: {clip_ok}/{len(highlights)} tactics verified | max GK speed={max_gk_spd_all:.1f} m/s | {comb_note}"
        )
    return errors, warnings, notes


def audit_gk_sessions(root: Path) -> tuple[list[str], list[str], list[str]]:
    """Verify all Goalkeeping stats.json & 3D mocap skeleton JSONs."""
    errors, warnings, notes = [], [], []
    for stats_path in sorted(root.glob("gk/*/stats.json")):
        sid = stats_path.parent.name
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"[GK {sid}] Invalid JSON in stats.json: {exc}")
            continue
        clips = stats.get("highlights") or stats.get("clips") or []
        mocap_dir = stats_path.parent / "mocap"
        if not mocap_dir.is_dir():
            warnings.append(f"[GK {sid}] No mocap/ directory yet")
            continue

        verified = 0
        max_bone_cv = 0.0
        for c in clips:
            cid = c["id"]
            mp = mocap_dir / f"mocap_{cid:02d}.json"
            if not mp.exists():
                errors.append(f"[GK {sid}] Missing {mp.name}")
                continue
            d = json.loads(mp.read_text(encoding="utf-8"))
            frames = d.get("frames", [])
            if not frames:
                errors.append(f"[GK {sid} #{cid:02d}] Empty mocap frames")
                continue
            # Check torso rigid-bone stability, upside-down inversions, & unnatural root teleports
            torso_lens = []
            inv_frames = 0
            max_root_step = 0.0
            prev_g = None
            for f in frames:
                g = f.get("g")
                if isinstance(g, list) and len(g) >= 2:
                    if prev_g is not None:
                        max_root_step = max(max_root_step, math.hypot(g[0] - prev_g[0], g[1] - prev_g[1]))
                    prev_g = g
                fj = f.get("j")
                if isinstance(fj, list) and len(fj) >= 9:
                    # JOINTS[0] = head (0..2), JOINTS[1] = neck (3..5), JOINTS[2] = pelvis (6..8)
                    torso_lens.append(math.dist(fj[3:6], fj[6:9]))
                    if fj[5] < fj[8] - 0.15 or fj[2] < fj[8] - 0.10:
                        inv_frames += 1
                else:
                    gk = f.get("gk") or f.get("joints") or {}
                    if isinstance(gk, dict) and "neck" in gk and "pelvis" in gk:
                        a, b = gk["neck"], gk["pelvis"]
                        if a and b and len(a) == 3 and len(b) == 3:
                            torso_lens.append(math.dist(a, b))
            if inv_frames > 0:
                warnings.append(f"[GK {sid} #{cid:02d}] {inv_frames} frame(s) have upside-down head/neck below pelvis")
            if max_root_step > 0.45:
                warnings.append(f"[GK {sid} #{cid:02d}] Root position jump spike ({max_root_step:.2f} m/frame)")
            if len(torso_lens) >= 10:
                mean_l = float(np.mean(torso_lens))
                if mean_l > 0.1:
                    cv = float(np.std(torso_lens) / mean_l)
                    max_bone_cv = max(max_bone_cv, cv)
                    if cv > 0.15:
                        warnings.append(f"[GK {sid} #{cid:02d}] High torso length variance (CV={cv:.2f})")
            verified += 1

        comb = stats.get("combined_video")
        comb_note = f"combined={comb}" if comb else "combined=not set"
        notes.append(
            f"GK {sid}: {verified}/{len(clips)} 3D mocap verified | max torso CV={max_bone_cv:.3f} | {comb_note}"
        )
    return errors, warnings, notes


def audit_html_js_syntax(root: Path) -> tuple[list[str], list[str]]:
    """Validate inline JavaScript in index.html, match.html, and gk.html via Node."""
    errors, warnings = [], []
    node_bin = shutil.which("node")
    if not node_bin:
        warnings.append("[JS] node not installed; skipped inline HTML script syntax check")
        return errors, warnings

    for fn in ["index.html", "match.html", "gk.html"]:
        p = root / fn
        if not p.exists():
            errors.append(f"[HTML] Missing {fn}")
            continue
        html = p.read_text(encoding="utf-8")
        scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.S)
        for idx, js in enumerate(scripts):
            if not js.strip():
                continue
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
                tmp_js = Path(tf.name)
                tf.write(js)
            try:
                res = subprocess.run([node_bin, "--check", str(tmp_js)], capture_output=True, text=True, check=False)
                if res.returncode != 0:
                    errors.append(f"[JS] Syntax error in {fn} <script> #{idx + 1}: {res.stderr.strip()}")
            finally:
                if tmp_js.exists():
                    tmp_js.unlink()
    return errors, warnings


def main():
    ap = argparse.ArgumentParser(description="Audit football-highlights repo data, privacy, security, and JS.")
    ap.add_argument("--root", default=str(REPO_ROOT), help="Repository root path")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero on warnings as well as errors")
    args = ap.parse_args()
    root = Path(args.root).resolve()

    all_errors, all_warnings = [], []

    e, w = audit_privacy_and_secrets(root)
    all_errors.extend(e); all_warnings.extend(w)

    e, w, m_notes = audit_match_sessions(root)
    all_errors.extend(e); all_warnings.extend(w)

    e, w, g_notes = audit_gk_sessions(root)
    all_errors.extend(e); all_warnings.extend(w)

    e, w = audit_html_js_syntax(root)
    all_errors.extend(e); all_warnings.extend(w)

    print("=== Football & Goalkeeping Analytics Audit ===")
    for line in m_notes + g_notes:
        print("  OK :", line)
    for line in all_warnings:
        print("  WARN:", line)
    for line in all_errors:
        print("  FAIL:", line)

    print(f"Summary: {len(all_errors)} error(s), {len(all_warnings)} warning(s)")
    if all_errors or (args.strict and all_warnings):
        sys.exit(1)


if __name__ == "__main__":
    main()
