# ⚽ 足球比賽及龍門影片分析平台

> **語言切換：** [English](README.md) | **繁體中文（香港）**

一套免費、可跨平台運行的足球精華剪輯、**2D 全場戰術追蹤**及 **3D 剛性骨骼龍門動作分析**平台，透過 **GitHub Pages + GitHub Releases + Cloudflare Worker** 免費託管，方便直接分享給隊友重溫及檢討。

線上網站：**https://nghyjohn.github.io/football-highlights/**

## 目錄
- [1. 系統功能一覽](#1-系統功能一覽)
- [2. 快速開始（macOS / Linux / Windows）](#2-快速開始macos--linux--windows)
- [3. 如何分析並發佈新比賽或龍門影片](#3-如何分析並發佈新比賽或龍門影片)
  - [流程 A — 分析新的一場 11v11 比賽（2D 戰術板）](#流程-a--分析新的一場-11v11-比賽2d-戰術板)
  - [流程 B — 分析新的龍門訓練／比賽影片（3D 骨骼）](#流程-b--分析新的龍門訓練比賽影片3d-骨骼)
  - [流程 C — 單獨輸出最高解像度合併精華影片](#流程-c--單獨輸出最高解像度合併精華影片)
- [4. 本機執行質素檢查、安全掃描與自動化測試](#4-本機執行質素檢查安全掃描與自動化測試)
- [5. 安全性、私隱防護與 GitHub 定期漏洞檢查](#5-安全性私隱防護與-github-定期漏洞檢查)
- [6. 項目目錄結構與技術文件](#6-項目目錄結構與技術文件)

---

## 1. 系統功能一覽

| 模式 | 提供內容 | 線上檢視頁面 |
| :--- | :--- | :--- |
| **⚽ 11v11 比賽戰術** | 自動縮放＋防震精華片段 + 同步 **2D 全場戰術板**（記憶式球員追蹤、播放時**點擊球員即時顯示跑速 `km/h`**、物理驗證足球軌跡、防線深度）＋ **最高解像度完整精華合集** | `match.html?id=<YYYYMMDD>` |
| **🧤 龍門動作實驗室** | 龍門後方精華片段 + 同步 **3D 剛性骨骼動畫**（`30 fps`、2D-IK 前傾物理校正、多視角切換、生物力學檢討建議）＋ **4K 完整精華合集** | `gk.html?id=<YYYYMMDD>` |
| **📱 手機友善總覽頁** | 簡潔單欄設計，支援分類篩選（全部 / 比賽 / 龍門），同一場次的比賽及龍門視角可一鍵切換 | `index.html` |

---

## 2. 快速開始（macOS / Linux / Windows）

### 1. 安裝必備工具（只需安裝一次）
- **Python 3.10–3.12**（[python.org](https://www.python.org/)）
- **FFmpeg**（macOS：`brew install ffmpeg`；Ubuntu/Debian：`sudo apt install ffmpeg`；Windows：`winget install Gyan.FFmpeg`）
- **GitHub CLI (`gh`)**（macOS：`brew install gh`；Ubuntu/Debian：`sudo apt install gh`；Windows：`winget install GitHub.cli`）— 僅在發佈影片至 GitHub Releases 時需要。
- *（選用）* **Node.js 20+** — 供 `pipeline/audit_data.py` 檢查 HTML 頁面內的 JavaScript 語法。

### 2. 下載項目並安裝 Python 依賴套件
```bash
git clone https://github.com/nghyjohn/football-highlights.git
cd football-highlights
./scripts/bootstrap_cloud.sh
source .venv/bin/activate        # Windows PowerShell 請改用：.venv\Scripts\Activate.ps1
```
> **支援 Antigravity Web Portal / 雲端環境即開即用：** 本倉庫已內置 `AGENTS.md` 及 `.agents/skills/` 專屬技能（`analyze-football-match` 與 `analyze-goalkeeping`）。下次在 **Antigravity 網頁版／雲端環境**開啟此倉庫並上載新比賽或龍門影片（或貼上 YouTube 連結），AI 就會自動載入完整分析流程、透過 `./scripts/bootstrap_cloud.sh` 配置環境、驗證疊圖、合成最高解像度精華合集並發佈上 GitHub！
>
> **自動硬件加速偵測：** 程式會自動偵測目前電腦最快的運算裝置（**NVIDIA CUDA → Apple Silicon MPS → CPU**）及最快的 FFmpeg H.264 編碼器（**VideoToolbox → NVENC → libx264**），轉到其他電腦運行完全毋須修改程式碼！

### 3. 本機預覽網頁
```bash
python3 -m http.server 8000
# 用瀏覽器開啟 http://localhost:8000
```
> 小貼士：觀看任何比賽戰術片段時，**直接點擊或輕按 2D 球場上任何一位球員圓點**，即可在影片播放期間即時顯示該球員的**跑動速度（`km/h`）**、跑動狀態（Walk / Jog / Run / Sprint）以及最高速度！

---

## 3. 如何分析並發佈新比賽或龍門影片

### 流程 A — 分析新的一場 11v11 比賽（2D 戰術板）
1. **剪輯精華片段**：將原始 4K 片段放在本機資料夾（例如 `raw_clips/`），並將網頁用 1440p 防震縮放片段放入 `matches/<YYYYMMDD>/clips/`。
2. **建立 `matches/<YYYYMMDD>/stats.json`**：記錄每段精華的時間與資料（`id`、`start`、`end`、`type`、`team`、`left_gk_team`、`right_gk_team`、`filename` 等，可直接參考 `matches/20261219/stats.json`）。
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
   > **發佈前請務必先檢查 `tmp_verify/` 內的驗證疊圖！** 確認黃色球場線與真實白線貼齊、球證／旁證及角球旗已過濾，並且雙方龍門均正常追蹤。
4. *（選用：若同場比賽有拍攝龍門後方鏡頭）* 融合龍門鏡頭座標補齊左龍門位置：
   ```bash
   python3 pipeline/assist_match_gk_from_gkcam.py \
     --stats matches/<YYYYMMDD>/stats.json \
     --tactics-dir matches/<YYYYMMDD>/tactics \
     --gk-dir /path/to/raw_gk_videos
   ```
5. **在 `matches.json` 最上方新增這場比賽的紀錄**。
6. **自動合成最高解像度完整精華並發佈至 GitHub Releases + Pages：**
   ```bash
   ./publish_match.sh <YYYYMMDD> /path/to/4k_clips
   ```
   這行指令會自動完成：
   - 按 `stats.json` 順序合併所有片段為**最高解像度完整精華合集**（小於 GitHub 單檔 2 GB 上限時直接無損 4K 串流合併，超出時自動以最高位元率轉碼至 1.94 GB 內），
   - 上載所有獨立精華片段**連同**完整高畫質合集至 GitHub Release `match-<YYYYMMDD>`，
   - 自動更新 `stats.json` 的 `video_base_url` 及網頁上的一鍵 **`⬇ Full 4K Reel`** 下載／觀看按鈕，
   - 執行 `pipeline/audit_data.py` 檢查資料質素及私隱安全，並推送至 GitHub！

### 流程 B — 分析新的龍門訓練／比賽影片（3D 骨骼）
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
2. **觀看 `tmp_verify/gk_3d_overlay.mp4`**，確認鏡頭視角及側面視角的 3D 骨骼動作準確（準備救波時自然前傾、骨骼無異常伸縮）。
3. **在 `matches.json` 新增紀錄**後，一鍵合成 4K 完整合集並發佈：
   ```bash
   ./publish_gk.sh <YYYYMMDD> /path/to/4k_gk_clips
   ```

### 流程 C — 單獨輸出最高解像度合併精華影片
```bash
python3 pipeline/build_combined_reel.py \
  --stats matches/20261219/stats.json \
  --clips-dir /path/to/4k_clips \
  --out MATCH_20261219_Highlights_4K.mp4
```

---

## 4. 本機執行質素檢查、安全掃描與自動化測試

先安裝開發與安全掃描套件（只需執行一次）：
```bash
pip install -r requirements-dev.txt
```

隨時可執行完整驗證：
```bash
# 1. 私隱、機密外洩、比賽/龍門資料完整性（每隊 <=11 人、龍門速度、角球旗、骨骼長度一致性）及 HTML/JS 語法檢查
python3 pipeline/audit_data.py

# 2. 自動化單元測試及物理演算法測試
pytest -v tests/

# 3. Python 依賴套件漏洞掃描及靜態程式碼安全檢查
pip-audit --desc on
bandit -r pipeline -ll -ii --skip B404,B603,B607
```

---

## 5. 安全性、私隱防護與 GitHub 定期漏洞檢查

- **Git 倉庫不存放大型影片與個人路徑：** 所有 `.mp4` 及 `.pt` 模型權重均已加入 `.gitignore`（影片改放 GitHub Releases），`pipeline/audit_data.py` 亦會自動阻擋任何寫死的 `/Users/...`、`/home/...` 本機路徑或 Token／API 密鑰。
- **GitHub 定期自動安全掃描：**
  - **`.github/dependabot.yml`**：每逢星期一自動檢查 Python（`pip`）及 GitHub Actions 套件版本與安全更新，自動建立 PR。
  - **`.github/workflows/security-and-ci.yml`**：每次 `push`、PR 以及**每逢星期一定時排程（UTC 03:00）**自動執行 **`pip-audit`**（CVE 依賴漏洞掃描）、**`bandit`**（Python 靜態安全分析）、**`audit_data.py`** 及 **`pytest`**。

---

## 6. 項目目錄結構與技術文件

```text
├── index.html / match.html / gk.html   # 免建置、手機友善的互動式網頁介面
├── matches.json                        # 所有比賽及龍門場次總索引
├── matches/<YYYYMMDD>/                 # 比賽統計與 2D 戰術追蹤 JSON
├── gk/<YYYYMMDD>/                      # 龍門統計與 3D 骨骼動作 JSON
├── pipeline/                           # 跨平台 Python 追蹤、質素檢查與發佈工具
├── worker/cloudflare_worker.js         # 免費 Cloudflare Worker 影片串流代理程式
├── tests/test_pipeline.py              # 自動化 pytest 測試套件
├── .github/                            # Dependabot 及每週安全掃描／CI 工作流程
├── publish_match.sh / publish_gk.sh    # 一鍵發佈腳本（自動包含最高解像度合併精華）
└── TECHNICAL.zh-HK.md                  # 給初學者的技術架構與演算法詳解
```

想深入瞭解 2D 球場座標轉換、記憶式球員追蹤、足球物理軌跡演算法、3D 剛性骨骼逆向運動學（IK）以及 Cloudflare 串流原理？請閱讀 **[TECHNICAL.zh-HK.md](TECHNICAL.zh-HK.md)**！
