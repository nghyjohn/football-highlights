#!/usr/bin/env python3
"""
publish_release.py — Cross-platform publisher for Match & Goalkeeping analyses.

What it does in one command:
  1. Builds a combined highest-resolution highlight reel (`MATCH_<ID>_Highlights_<RES>.mp4`
     or `GK_<ID>_Highlights_<RES>.mp4`) from the source clips in stats.json order.
  2. Creates or updates the GitHub Release (`match-<ID>` or `gk-<ID>`) and uploads:
       - All individual web-ready clips (`clips_dir/*.mp4`)
       - The combined highest-resolution highlight reel
  3. Updates `stats.json` with `video_base_url`, `combined_video`, `combined_resolution`,
     and `combined_size_mb` so teammates can stream individual clips OR download the full reel.
  4. Runs `pipeline/audit_data.py` to verify privacy, schema integrity, and zero broken links.

Usage:
  python3 pipeline/publish_release.py --kind match --id 20261219 \
      --web-clips-dir /path/to/1440p_clips --highres-clips-dir /path/to/4k_clips
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_data import REPO_ROOT
from build_combined_reel import build_combined_reel

DEFAULT_WORKER_URL = "https://wyk09fc.nghyjohn.workers.dev"


def run_gh(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], cwd=str(cwd), check=True, text=True)


def main():
    ap = argparse.ArgumentParser(description="Build combined high-res highlight reel and publish to GitHub Releases.")
    ap.add_argument("--kind", choices=["match", "gk"], required=True, help="Session type: match or gk")
    ap.add_argument("--id", required=True, dest="session_id", help="Session ID (e.g. 20261219)")
    ap.add_argument("--web-clips-dir", help="Folder of web-ready individual MP4 clips (defaults to matches/<id>/clips or gk/<id>/clips)")
    ap.add_argument("--highres-clips-dir", help="Optional folder of highest-res (e.g. 4K) clips for the combined reel; defaults to --web-clips-dir")
    ap.add_argument("--combined-file", help="Optional pre-built combined high-res MP4 path (skips rebuilding)")
    ap.add_argument("--worker-url", default=os.environ.get("WORKER_URL", DEFAULT_WORKER_URL), help="Cloudflare Worker video proxy base URL")
    ap.add_argument("--skip-individual", action="store_true", help="Only upload the combined high-res reel (keep existing individual clips)")
    ap.add_argument("--no-git-push", action="store_true", help="Skip git commit & push (upload release & update stats.json only)")
    ap.add_argument("--dry-run", action="store_true", help="Run pre-publish audit & tests + inspect assets without uploading or pushing")
    args = ap.parse_args()

    subdir = "matches" if args.kind == "match" else "gk"
    tag = f"{args.kind}-{args.session_id}"
    session_dir = REPO_ROOT / subdir / args.session_id
    stats_path = session_dir / "stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"Missing stats file: {stats_path}")

    # Step 0 (Fail-Fast Gate): Run strict privacy/schema audit + unit tests BEFORE building/uploading large videos!
    print("[Gate 1/2] Running strict pre-publish data & privacy audit...")
    subprocess.run([sys.executable, str(REPO_ROOT / "pipeline" / "audit_data.py"), "--strict"], check=True)
    tests_dir = REPO_ROOT / "tests"
    if tests_dir.is_dir():
        print("[Gate 2/2] Running unit tests...")
        subprocess.run([sys.executable, "-m", "pytest", "-q", str(tests_dir)], cwd=str(REPO_ROOT), check=True)

    web_clips_dir = Path(args.web_clips_dir).expanduser().resolve() if args.web_clips_dir else (session_dir / "clips")
    highres_dir = Path(args.highres_clips_dir).expanduser().resolve() if args.highres_clips_dir else web_clips_dir

    if args.dry_run:
        web_cnt = len(list(web_clips_dir.glob("*.mp4"))) if web_clips_dir.is_dir() else 0
        hr_cnt = len(list(highres_dir.glob("*.mp4"))) if highres_dir.is_dir() else 0
        print(
            f"[DRY-RUN OK] Pre-publish gates passed for '{tag}'. "
            f"Web clips found: {web_cnt} ({web_clips_dir.name}), high-res clips found: {hr_cnt}. "
            f"No GitHub Release upload or git push performed."
        )
        return

    # Step 1: Build (or reuse) combined highest-resolution highlight video
    tmp_dir = None
    if args.combined_file:
        combined_path = Path(args.combined_file).expanduser().resolve()
        if not combined_path.exists():
            raise FileNotFoundError(f"Combined file not found: {combined_path}")
        size_mb = round(combined_path.stat().st_size / (1024 * 1024), 1)
        res_label = "4K" if "4K" in combined_path.name.upper() else ("1440p" if "1440" in combined_path.name else "HD")
        reel_info = {"filename": combined_path.name, "size_mb": size_mb, "resolution": res_label}
    else:
        tmp_dir = tempfile.TemporaryDirectory(prefix=f"reel_{tag}_")
        prefix = "MATCH" if args.kind == "match" else "GK"
        tmp_out = Path(tmp_dir.name) / f"{prefix}_{args.session_id}_Highlights_HIGHRES.mp4"
        reel_info = build_combined_reel(stats_path, highres_dir, tmp_out)
        final_name = f"{prefix}_{args.session_id}_Highlights_{reel_info['resolution']}.mp4"
        combined_path = Path(tmp_dir.name) / final_name
        tmp_out.rename(combined_path)
        reel_info["filename"] = final_name
        print(
            f"Combined reel ready: {final_name} ({reel_info['resolution']}, "
            f"{reel_info['size_mb']} MB, {reel_info['clips_count']} clips)"
        )

    try:
        # Step 2: Gather assets to upload
        assets = []
        if not args.skip_individual:
            if not web_clips_dir.is_dir():
                raise FileNotFoundError(f"Missing web clips dir: {web_clips_dir}")
            assets.extend(sorted(p for p in web_clips_dir.glob("*.mp4") if p.name != combined_path.name))
        assets.append(combined_path)

        # Create or update GitHub Release
        check = subprocess.run(
            ["gh", "release", "view", tag],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        asset_strs = [str(p) for p in assets]
        if check.returncode == 0:
            print(f"Uploading {len(assets)} asset(s) to existing release '{tag}'...")
            run_gh(["release", "upload", tag, *asset_strs, "--clobber"], REPO_ROOT)
        else:
            title = f"{'Match' if args.kind == 'match' else 'Goalkeeping'} {args.session_id} Highlights"
            notes = (
                f"Individual highlight clips plus combined highest-resolution reel "
                f"(`{reel_info['filename']}`, {reel_info['resolution']}, {reel_info['size_mb']} MB)."
            )
            print(f"Creating release '{tag}' with {len(assets)} asset(s)...")
            run_gh(["release", "create", tag, *asset_strs, "--title", title, "--notes", notes], REPO_ROOT)
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    # Step 3: Update stats.json with video_base_url + combined high-res reel metadata
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    base_url = f"{args.worker_url.rstrip('/')}/{tag}/"
    stats["video_base_url"] = base_url
    stats["combined_video"] = reel_info["filename"]
    stats["combined_resolution"] = reel_info["resolution"]
    stats["combined_size_mb"] = reel_info["size_mb"]
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {stats_path.relative_to(REPO_ROOT)} -> combined_video={reel_info['filename']}")

    # Step 4: Run automated privacy & data QA audit
    subprocess.run([sys.executable, str(REPO_ROOT / "pipeline" / "audit_data.py")], check=True)

    # Step 5: Optional git commit & push
    if not args.no_git_push:
        subprocess.run(["git", "add", str(session_dir), "matches.json"], cwd=str(REPO_ROOT), check=True)
        subprocess.run(
            ["git", "commit", "-m", f"Publish {args.kind} {args.session_id} highlights + combined {reel_info['resolution']} reel"],
            cwd=str(REPO_ROOT),
            check=False,
        )
        subprocess.run(
            ["git", "-c", "http.postBuffer=524288000", "-c", "http.version=HTTP/1.1", "push", "origin", "main"],
            cwd=str(REPO_ROOT),
            check=True,
        )


if __name__ == "__main__":
    main()
