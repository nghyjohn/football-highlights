# 11v11 Match Highlights & Stats (GitHub Pages + GitHub Releases)

Free, scalable team highlight hub built for unlimited upcoming matches:
- **GitHub Pages** hosts the lightweight Season Hub (`index.html`), shared viewer (`match.html`), and JSON stats (`< 1 MB` repo forever).
- **GitHub Releases** hosts each match's web-optimized 1440p H.264 highlight clips (`~800 MB` per match, up to 2 GB per file, unlimited free releases).

## Preview Locally Right Now
```bash
cd football-highlights-site
python3 -m http.server 8000
# Open http://localhost:8000 in Safari or Chrome
```

## First-Time Publish to GitHub (2 minutes)
1. Sign in to GitHub CLI (once):
   ```bash
   gh auth login
   ```
2. Create a public GitHub repo and push:
   ```bash
   cd football-highlights-site
   gh repo create football-highlights --public --source=. --remote=origin --push
   ```
3. Enable **GitHub Pages** (once):
   - In GitHub repo → **Settings → Pages → Build and deployment**: select **Deploy from a branch** → branch **`main`** / folder **`/(root)`** → **Save**.
4. Upload the 2026-12-27 clips to GitHub Releases & update `stats.json`:
   ```bash
   ./publish_match.sh 20261227
   ```
   Share `https://<your-username>.github.io/football-highlights/` with your teammates!

## Adding Future Matches
1. Put the new match's web H.264 clips in `matches/<YYYYMMDD>/clips/` and `stats.json` in `matches/<YYYYMMDD>/stats.json`.
2. Add one entry at the top of `matches.json`.
3. Run:
   ```bash
   ./publish_match.sh <YYYYMMDD>
   ```
