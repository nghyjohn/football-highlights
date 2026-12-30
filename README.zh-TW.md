# ⚽ 足球比賽與門將影片分析平台

> **語言切換：** [English](README.md) | **繁體中文**

一套免費、可跨平台執行的足球精華剪輯、**2D 全場戰術追蹤**與 **3D 剛性骨骼門將動作分析**平台，透過 **GitHub Pages + GitHub Releases + Cloudflare Worker** 免費託管，方便直接分享給隊友。

線上網站：**https://nghyjohn.github.io/football-highlights/**

---

## ✨ 系統功能一覽

| 模式 | 提供內容 | 線上檢視頁面 |
| :--- | :--- | :--- |
| **⚽ 11v11 比賽戰術** | 自動縮放＋防手震精華片段 + 同步 **2D 全場戰術板**（記憶式球員追蹤、播放時**點擊球員即時顯示跑速 `km/h`**、物理驗證足球軌跡、防線深度）＋ **最高畫質完整精華合集** | `match.html?id=<YYYYMMDD>` |
| **🧤 門將動作實驗室** | 球門後方精華片段 + 同步 **3D 剛性骨骼動畫**（`30 fps`、2D-IK 前傾物理校正、多視角切換、生物力學檢討建議）＋ **4K 完整精華合集** | `gk.html?id=<YYYYMMDD>` |
| **📱 手機友善總覽頁** | 簡潔單欄設計，支援分類篩選（全部 / 比賽 / 門將），同場次比賽與門將視角可一鍵切換 | `index.html` |

---

## 🚀 快速開始（任何電腦皆可執行 — macOS / Linux / Windows）

### 1. 安裝必備工具（只需安裝一次）
- **Python 3.10–3.12**（[python.org](https://www.python.org/)）
- **FFmpeg**（macOS：`brew install ffmpeg`；Ubuntu/Debian：`sudo apt install ffmpeg`；Windows：`winget install Gyan.FFmpeg`）
- **GitHub CLI (`gh`)**（macOS：`brew install gh`；Ubuntu：`sudo apt install gh`；Windows：`winget install GitHub.cli`）— 僅在發佈影片到 GitHub Releases 時需要。
- *（選用）* **Node.js 20+** — 供 `pipeline/audit_data.py` 檢查 HTML 頁面內的 JavaScript 語法。

### 2. 下載專案並安裝 Python 套件
```bash
git clone https://github.com/nghyjohn/football-highlights.git
cd football-highlights

python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell 請改用：.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
> **自動硬體加速偵測：** 程式會自動偵測目前電腦最快的運算裝置（**NVIDIA CUDA → Apple Silicon MPS → CPU**）與最快的 FFmpeg H.264 編碼器（**VideoToolbox → NVENC → libx264**），換電腦執行完全不需要修改程式碼！

### 3. 本機預覽網頁
```bash
python3 -m http.server 8000
# 用瀏覽器開啟 http://localhost:8000
```
> 小技巧：觀看任何比賽戰術片段時，**直接點擊或輕觸 2D 球場上的任一位球員圓點**，即可在影片播放中即時顯示該球員的**跑動速度（`km/h`）**、跑動狀態（Walk / Jog / Run / Sprint）與最高速度！

---

## 🎬 如何分析並發佈新比賽或門將影片

### 流程 A — 分析新的一場 11v11 比賽（2D 戰術板）
1. **剪輯精華片段**：將原始 4K 片段放在本機資料夾（例如 `raw_clips/`），並將網頁用 1440p 穩定縮放片段放入 `matches/<YYYYMMDD>/clips/`。
2. **建立 `matches/<YYYYMMDD>/stats.json`**：記錄每個精華片段的時間與資訊（`id`、`start`、`end`、`type`、`team`、`left_gk_team`、`right_gk_team`、`filename` 等，可直接參考 `matches/20261219/stats.json`）。
3. **執行 2D 全場戰術追蹤：**
   ```bash
   python3 pipeline/match_tactics_tracker.py \
     /path/to/4k_clips \
     /path/to/calib_<YYYYMMDD>.json \
     matches/<YYYYMMDD>/stats.json \
     matches/<YYYYMMDD>/tactics \
     all \
     tmp_verify/
   ```
   > **發佈前請務必先檢查 `tmp_verify/` 內的驗證疊圖！** 確認黃色球場線與真實白線貼齊、裁判與角球旗已過濾、且雙方門將皆正常追蹤。
4. *（選用：若同場比賽有拍攝球門後方門將視角）* 融合門將鏡頭座標補齊左門將位置：
   ```bash
   python3 pipeline/assist_match_gk_from_gkcam.py \
     --stats matches/<YYYYMMDD>/stats.json \
     --tactics-dir matches/<YYYYMMDD>/tactics \
     --gk-dir /path/to/raw_gk_videos
   ```
5. **在 `matches.json` 最上方新增這場比賽的項目**。
6. **自動合成最高畫質完整精華並發佈到 GitHub Releases + Pages：**
   ```bash
   ./publish_match.sh <YYYYMMDD> /path/to/4k_clips
   ```
   這行指令會自動完成：
   - 依 `stats.json` 順序合併所有片段為**最高畫質完整精華合集**（小於 GitHub 單檔 2 GB 上限時直接無損 4K 串流合併，超過時自動以最高位元率轉檔至 1.94 GB 內），
   - 上傳所有獨立精華片段**以及**完整高畫質合集到 GitHub Release `match-<YYYYMMDD>`，
   - 自動更新 `stats.json` 的 `video_base_url` 與網頁上的一鍵 **`⬇ Full 4K Reel`** 下載／觀看按鈕，
   - 執行 `pipeline/audit_data.py` 檢查資料品質與隱私安全，並推送到 GitHub！

### 流程 B — 分析新的門將訓練／比賽影片（3D 骨骼）
1. **執行 Tier-2 3D 動作捕捉 + 2D-IK 剛性骨骼求解：**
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
2. **觀看 `tmp_verify/gk_3d_overlay.mp4`**，確認攝影機視角與側面視角的 3D 骨骼動作準確（準備撲救時自然前傾、骨骼無異常伸縮）。
3. **在 `matches.json` 新增項目**後，一鍵合成 4K 完整合集並發佈：
   ```bash
   ./publish_gk.sh <YYYYMMDD> /path/to/4k_gk_clips
   ```

### 流程 C — 單獨產出最高畫質合併精華影片
```bash
python3 pipeline/build_combined_reel.py \
  --stats matches/20261219/stats.json \
  --clips-dir /path/to/4k_clips \
  --out MATCH_20261219_Highlights_4K.mp4
```

---

## 🧪 本機執行品質檢查、安全掃描與自動化測試

先安裝開發與安全掃描套件（只需執行一次）：
```bash
pip install -r requirements-dev.txt
```

隨時可執行完整驗證：
```bash
# 1. 隱私、機密外洩、比賽/門將資料正確性（每隊 <=11 人、門將速度、角球旗、骨骼長度一致性）與 HTML/JS 語法檢查
python3 pipeline/audit_data.py

# 2. 自動化單元測試與物理演算法測試
pytest -v tests/

# 3. Python 套件漏洞掃描與靜態程式碼安全檢查
pip-audit --desc on
bandit -r pipeline -ll -ii --skip B404,B603,B607
```

---

## 🔒 安全性、隱私防護與 GitHub 定期漏洞檢查

- **Git 儲存庫不存大型影片與個人路徑：** 所有 `.mp4` 與 `.pt` 模型權重都已加入 `.gitignore`（影片改放 GitHub Releases），`pipeline/audit_data.py` 也會自動阻擋任何寫死的 `/Users/...`、`/home/...` 本機路徑或 Token/API 金鑰。
- **GitHub 定期自動安全掃描：**
  - **`.github/dependabot.yml`**：每週一自動檢查 Python（`pip`）與 GitHub Actions 套件版本與安全更新，自動建立 PR。
  - **`.github/workflows/security-and-ci.yml`**：每次 `push`、PR 以及**每週一定時排程（UTC 03:00）**自動執行 **`pip-audit`**（CVE 套件漏洞掃描）、**`bandit`**（Python 靜態安全分析）、**`audit_data.py`** 與 **`pytest`**。

---

## 📁 專案目錄結構與技術文件

```text
├── index.html / match.html / gk.html   # 免建置、手機友善的互動式網頁介面
├── matches.json                        # 所有比賽與門將場次總索引
├── matches/<YYYYMMDD>/                 # 比賽統計與 2D 戰術追蹤 JSON
├── gk/<YYYYMMDD>/                      # 門將統計與 3D 骨骼動作 JSON
├── pipeline/                           # 跨平台 Python 追蹤、品質檢查與發佈工具
├── worker/cloudflare_worker.js         # 免費 Cloudflare Worker 影片串流代理程式
├── tests/test_pipeline.py              # 自動化 pytest 測試套件
├── .github/                            # Dependabot 與每週安全掃描／CI 工作流程
├── publish_match.sh / publish_gk.sh    # 一鍵發佈腳本（自動包含最高畫質合併精華）
└── TECHNICAL.zh-TW.md                  # 給初學者的技術架構與演算法詳解
```

想深入瞭解 2D 球場座標轉換、記憶式球員追蹤、足球物理軌跡演算法、3D 剛性骨骼逆向運動學（IK）與 Cloudflare 串流原理嗎？請閱讀 **[TECHNICAL.zh-TW.md](TECHNICAL.zh-TW.md)**！
