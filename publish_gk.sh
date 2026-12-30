#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./publish_gk.sh <SESSION_ID> [HIGHRES_CLIPS_DIR]
# Example:
#   ./publish_gk.sh 20261229 /path/to/4k_clips
#
# Automatically builds a combined highest-resolution highlight video, uploads all
# individual clips + the combined reel to GitHub Releases, updates stats.json,
# runs privacy/QA audits, and pushes to GitHub.

SESSION_ID="${1:-}"
HIGHRES_DIR="${2:-}"
if [ -z "$SESSION_ID" ]; then
  echo "Usage: ./publish_gk.sh <SESSION_ID> [HIGHRES_CLIPS_DIR]"
  exit 1
fi

ARGS=(--kind gk --id "$SESSION_ID")
if [ -n "$HIGHRES_DIR" ]; then
  ARGS+=(--highres-clips-dir "$HIGHRES_DIR")
fi

python3 pipeline/publish_release.py "${ARGS[@]}"
