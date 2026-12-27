#!/usr/bin/env bash
set -euo pipefail

# Usage: ./publish_match.sh 20261227
# Requires: gh CLI authenticated (`gh auth login`) and a GitHub remote configured (`git remote -v`).

MATCH_ID="${1:-}"
if [ -z "$MATCH_ID" ]; then
  echo "Usage: ./publish_match.sh <MATCH_ID>   (e.g., ./publish_match.sh 20261227)"
  exit 1
fi

CLIPS_DIR="matches/${MATCH_ID}/clips"
STATS_FILE="matches/${MATCH_ID}/stats.json"
TAG="match-${MATCH_ID}"

if [ ! -d "$CLIPS_DIR" ] || [ ! -f "$STATS_FILE" ]; then
  echo "Error: Missing $CLIPS_DIR or $STATS_FILE"
  exit 1
fi

REPO_SLUG=$(gh repo view --json nameWithOwner -q .nameWithOwner)
echo "Publishing match ${MATCH_ID} clips to GitHub Release '${TAG}' on ${REPO_SLUG}..."

if gh release view "$TAG" >/dev/null 2>&1; then
  echo "Release ${TAG} already exists; uploading/overwriting clips..."
  gh release upload "$TAG" "${CLIPS_DIR}"/*.mp4 --clobber
else
  gh release create "$TAG" "${CLIPS_DIR}"/*.mp4 --title "Match ${MATCH_ID} Highlights" --notes "Auto-zoomed & stabilized 1440p H.264 highlight clips for match ${MATCH_ID}."
fi

WORKER_URL="${WORKER_URL:-https://wyk09fc.nghyjohn.workers.dev}"
BASE_URL="${WORKER_URL%/}/${TAG}/"
python3 -c "
import json
p = '${STATS_FILE}'
with open(p) as f: d = json.load(f)
d['video_base_url'] = '${BASE_URL}'
with open(p, 'w') as f: json.dump(d, f, indent=2)
print('Updated video_base_url ->', d['video_base_url'])
"

git add "$STATS_FILE" matches.json index.html match.html
git commit -m "Publish match ${MATCH_ID} highlights" || echo "Nothing new to commit."
git push

OWNER="${REPO_SLUG%%/*}"
REPO="${REPO_SLUG##*/}"
echo ""
echo "Done! Share with teammates:"
echo "  Season Hub : https://${OWNER}.github.io/${REPO}/"
echo "  This Match : https://${OWNER}.github.io/${REPO}/match.html?id=${MATCH_ID}"
