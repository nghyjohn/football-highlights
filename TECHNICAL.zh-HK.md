# 🧠 技術深入指南 — 工具詞彙、原理與流程圖詳解（初學者友善）

> **語言切換：** [English](TECHNICAL.md) | **繁體中文（香港）**

這份指南用最淺白的香港用語，逐一解釋項目中**每一個依賴套件與技術名詞的意思**，並配以流程圖說明每一步究竟在做甚麼——由原始 4K 球場影片一路到手機瀏覽器播放。

## 目錄
- [1. 速查詞彙表：每個依賴套件與工具的白話解釋](#1-速查詞彙表每個依賴套件與工具的白話解釋)
- [2. 大局觀：整體系統與免費影片串流架構](#2-大局觀整體系統與免費影片串流架構)
- [3. 比賽 2D 戰術追蹤五步流程（`pipeline/match_tactics_tracker.py`）](#3-比賽-2d-戰術追蹤五步流程pipelinematch_tactics_trackerpy)
  - [步驟 1 及 2：把畫面像素換算成球場公尺（單應性矩陣 Homography & SIFT）](#步驟-1-及-2把畫面像素換算成球場公尺單應性矩陣-homography--sift)
  - [步驟 3：六分塊 4K 偵測 ＋ 遮擋腳部還原](#步驟-3六分塊-4k-偵測--遮擋腳部還原)
  - [步驟 4：波衫顏色辨識、過濾非球員及記憶式追蹤](#步驟-4波衫顏色辨識過濾非球員及記憶式追蹤)
  - [步驟 5：物理足球軌跡求解（`solve_physics_ball_trajectory`）](#步驟-5物理足球軌跡求解solve_physics_ball_trajectory)
- [4. 2D 戰術板「點擊球員即時顯示跑速（km/h）」（`match.html`）](#4-2d-戰術板點擊球員即時顯示跑速kmhmatchhtml)
- [5. 龍門 3D 剛性骨骼動作實驗室（`pipeline/gk_*`）](#5-龍門-3d-剛性骨骼動作實驗室pipelinegk_)
- [6. 最高解像度合集、自動檢查與每週安全掃描流程](#6-最高解像度合集自動檢查與每週安全掃描流程)
- [7. 未來分析新比賽的實用貼士](#7-未來分析新比賽的實用貼士)

---

## 1. 速查詞彙表：每個依賴套件與工具的白話解釋

你完全毋須電腦視覺背景亦能看懂整套系統。以下列出 `requirements.txt` 內每一個套件及外部工具的實際用途：

### 核心 Python 依賴套件（`requirements.txt`）
| 套件 / 名詞 | 白話解釋 | 在本項目中的實際用途 |
| :--- | :--- | :--- |
| **`ultralytics`（YOLO11）** | 一款高速 AI 視覺模型（「You Only Look Once」），負責在畫面中框出物體 | 在 4K 影片中找出每位**球員**、**龍門**、**足球**，以及**2D 人體關節點**（膊頭、膝頭、腳眼等） |
| **`torch` & `torchvision`（PyTorch）** | 深度學習引擎，負責在你的顯示卡或晶片上運行 AI 模型（NVIDIA 顯示卡用 **CUDA**、Apple Mac 晶片用 **MPS**、否則自動改用 **CPU**） | 驅動 YOLO11 運算，令每段 4K 精華只需約 1 分鐘完成追蹤，而非數小時 |
| **`opencv-contrib-python-headless`（OpenCV）** | 經典電腦視覺工具庫，負責讀寫影片、裁切畫面、分析顏色及比對背景特徵 | 讀取影片幀、執行 **SIFT** 背景對齊（追蹤鏡頭搖鏡）、分辨波衫顏色（**HSV / LAB**）及繪製驗證疊圖 |
| **`numpy`** | 高速數值與矩陣運算庫 | 計算 3×3 球場座標轉換矩陣、球員距離、速度及平滑平均值 |
| **`scipy`** | 科學數學及最佳化運算庫 | 在 3D 龍門骨骼求解中執行**最小平方法最佳化**，令剛性骨骼貼合 4K 畫面像素 |
| **`mediapipe`** | Google 推出的現成人體骨架偵測工具 | 在球網後方先估算初步 3D 人體關鍵點，作為後續剛性骨骼 IK 精修的參考 |
| **`pillow` & `matplotlib`** | 圖片儲存及圖表繪製庫 | 供 Ultralytics／OpenCV 工具內部使用，以及輸出多張縮圖合併驗證圖 |
| **`requests` & `urllib3`** | Python 標準網頁下載工具 | 首次在新電腦運行時，自動從網上下載 YOLO11 權重檔 |

### 開發、安全掃描與外部工具（`requirements-dev.txt` 及系統工具）
| 工具 / 名詞 | 白話解釋 | 在本項目中的實際用途 |
| :--- | :--- | :--- |
| **`FFmpeg` / `ffprobe`** | 萬能指令列剪片及影片格式檢查工具 | 剪輯精華、抽取 10 fps 畫面、**無損合併最高解像度 4K/1440p 完整精華合集**，以及檢查影片解像度與位元率 |
| **`Node.js`** | JavaScript 執行環境 | 讓 `pipeline/audit_data.py` 自動檢查 `index.html`、`match.html`、`gk.html` 內的 JavaScript 有否語法錯誤 |
| **`pytest`** | Python 自動化測試工具 | 在 ~1 秒內跑完 11 項單元測試（足球物理、球證過濾、剛性骨骼、私隱檢查） |
| **`pip-audit`** | Python 套件漏洞掃描器 | 每週自動將所有已安裝 Python 套件比對 PyPI / OSV 的 **CVE**（已知安全漏洞）資料庫 |
| **`bandit`** | 靜態程式碼安全掃描器（**SAST**） | 掃描 `pipeline/` 內所有 Python 程式碼，揪出高危寫法（如指令注入、寫死密碼等） |
| **GitHub Pages** | GitHub 內置免費靜態網站託管服務 | 託管 `index.html`、`match.html`、`gk.html` 及輕量級 JSON 數據（總計 `< 5 MB`） |
| **GitHub Releases** | 附屬於 GitHub 倉庫的免費大檔託管空間（**單檔上限 2 GB**，發佈次數無上限） | 存放獨立 `.mp4` 精華片段以及**最高解像度完整精華合集** |
| **Cloudflare Worker** | 運行於 Cloudflare 全球節點的輕量免費代理程式 | 代理串流 GitHub Releases 的 `.mp4` 並改寫標頭為 `video/mp4`，令 iPhone／Safari 可直接線上播放而不會強制下載 |
| **Dependabot** | GitHub 內置自動依賴更新機械人 | 每週自動檢查 Python 套件及 GitHub Actions 有否新版本或安全修補，並自動開 PR |

---

## 2. 大局觀：整體系統與免費影片串流架構

為了省卻昂貴的影片伺服器與雲端 GPU 費用，我們把**耗時的 AI 分析留在本機免費跑**，網上只放極細的 HTML／JSON，影片則免費放在 GitHub Releases：

```mermaid
flowchart LR
    Raw["原始 4K 比賽 / 龍門影片"] --> Cut["獨立精華片段 + 最高解像度合集 (FFmpeg)"]
    Raw --> AI["本機 Python AI 分析管線 (pipeline/)"]
    AI --> JSON["輕量級追蹤數據 JSON (<100 KB/段)"]
    Cut --> GHRel["GitHub Releases (免費，單檔 <=2 GB)"]
    GHRel --> CF["Cloudflare Worker (video/mp4 + Range)"]
    JSON --> GHPages["GitHub Pages (index.html, match.html, gk.html)"]
    CF --> Browser["手機 / 電腦瀏覽器 (影片與 2D/3D 1:1 同步)"]
    GHPages --> Browser
```

### 為什麼要在 GitHub Releases 前面加上 Cloudflare Worker？
GitHub Releases 下載 `.mp4` 時預設標頭為 `application/octet-stream`（「普通下載檔」），會令 iOS Safari 強制下載而無法在網頁內播放。`worker/cloudflare_worker.js`（約 70 行程式碼）就在中間做輕量轉換：

```mermaid
sequenceDiagram
    participant Phone as "手機 / 瀏覽器"
    participant CF as "Cloudflare Worker"
    participant GH as "GitHub Releases"
    Phone->>CF: "GET /match-20261219/HL_08.mp4 (Range: bytes=0-1MB)"
    Note over CF: "1. 用嚴格白名單驗證網址 (防止 SSRF 攻擊)"
    CF->>GH: "轉發 GET 及 Range 區段請求"
    GH-->>CF: "206 Partial Content (Content-Type: application/octet-stream)"
    Note over CF: "2. 改寫標頭為 video/mp4 + 邊緣快取"
    CF-->>Phone: "206 Partial Content (video/mp4 -> 即時播放及拖拉快轉!)"
```

---

## 3. 比賽 2D 戰術追蹤五步流程（`pipeline/match_tactics_tracker.py`）

由單一台場邊鏡頭還原俯視 2D 戰術地圖，總共經過 **5 個步驟**：

```mermaid
flowchart LR
    S1["1. 四錨點校正\n(像素 -> 公尺)"] --> S2["2. 搖鏡追蹤\n(SIFT + 平滑跨鏡)"]
    S2 --> S3["3. 六分塊 4K YOLO\n(+ 遮擋腳部還原)"]
    S3 --> S4["4. 過濾與記憶\n(2.5秒ID/留龍門)"]
    S4 --> S5["5. 物理足球求解\n(零亂跳 + 入波)"]
```

### 步驟 1 及 2：把畫面像素換算成球場公尺（單應性矩陣 Homography & SIFT）
- **單應性矩陣（Homography）：** 一個 3×3 數學矩陣，能把斜角拍攝的草地拉平成正上方俯視的 `101.2 m × 62.0 m` 平面圖——因此只要知道球員腳底在畫面哪個像素 `(u, v)`，就能立即算出他在球場上的真實公尺位置 `(X, Y)`。
- **四個參考錨點（`left`、`mid`、`center`、`right`）：** 因為場邊鏡頭會左右搖鏡，我們針對 4 個角度標記場內清晰白線（18 碼大禁區、6 碼小禁區、中圈、中線），避開畫面最底緣被廣角鏡拉彎的邊線，令 4K 投影誤差控制在 **11–20 像素**（約 0.25–0.4 公尺精度）。
- **SIFT（尺度不變特徵轉換）：** 在每幀找出數百個不會移動的背景「指紋」（大廈、圍欄、門柱、樹林），精準算出鏡頭相對錨點轉動了多少。
- **零延遲跨鏡平滑（Cross-Fade）：** 當鏡頭由 `mid` 切換到 `left` 時，錨點間 3–5 公尺的微細落差容易把球員一分為二。系統在切換點前後 `±5` 幀做對稱加權過渡，**零延遲**且**杜絕雙重分身**。

### 步驟 3：六分塊 4K 偵測 ＋ 遮擋腳部還原
直接把 4K 畫面縮細交給 YOLO 會漏掉遠處邊線球員及細小的白波，因此我們將每幀切成 **6 塊重疊區域**：
- **上方 4 塊遠景區（放大 `1.5×`）**：令遠方球員及皮球清晰可辨。
- **下方 2 塊近景區（`1.0×`）**：覆蓋至最底緣 `y = 2160`，與遠景區保持 **`400 px` 垂直重疊**，確保在畫面底部衝刺的翼鋒永不被裁走。

**遮擋腳部還原（Bottom-Occlusion Foot Recovery）運作原理：**
```mermaid
flowchart LR
    BBox["後方球員雙腳被\n前方球員身體遮擋"] --> CutBox["YOLO 框停在腰部\n(投影後會偏後約 5 公尺!)"]
    CutBox --> Check{"框底落在前方球員體內\n且高度 < 預期身高 78%?"}
    Check -- "是" --> Fix["按頭部 Y 及前方球員比例\n推算真實落地腳點"]
    Check -- "否" --> Keep["沿用正常鞋底位置"]
    Fix --> Pitch["準確的 2D 球場 (X, Y) 座標"]
    Keep --> Pitch
```

### 步驟 4：波衫顏色辨識、過濾非球員及記憶式追蹤
- **HSV 與 LAB 色彩空間（白話解釋）：** 傳統 RGB 紅綠藍值一遇陽光陰影就會失準；**HSV** 把「色相（顏色本身，如橙／天藍／黃）」、「飽和度（鮮艷度）」和「明度（光暗）」分開計算；**LAB** 則把波衫亮度直接與球員腳邊草地對比，所以陽光或陰影下都能準確分隊。
- **保留真球員及龍門、過濾干擾物：**
  - **球證與旁證：** 在禁區外自動過濾鮮黃衫旁證（`H 22–32`）及淡米黃衫球證（`H 10–31`、低飽和、無藍色）。
  - **保護黃／亮綠衫龍門：** 禁區內豁免球證過濾，並對螢光黃／亮綠龍門波衫（`H 30–62`）優先標記為 **`GK`**；龍門線前後亦放寬 `±3.5 m` 邊界，避免企在龍門線上或跳起救波的龍門消失。
  - **角球旗與門柱後觀眾：** 自動移除球場四角靜止不動的橙紅角球旗（移動半徑 `< 1.2 m`）及門柱後方靜止不動且非隊衣／非龍門衣色的觀眾（`< 0.65 m`）。
- **記憶式球員追蹤（避免 2D 畫面突然加人或減人）：**
```mermaid
flowchart LR
    Det["當前畫面所有偵測"] --> Match["隊色一致＋速度預測配對\n(記住被遮擋球員最長 2.5 秒)"]
    Match --> Stitch["跨鏡軌跡縫合\n(合併並存的新舊分身)"]
    Stitch --> Birth["防閃爍門檻\n(須持續出現 >= 0.8 秒)"]
    Birth --> GKStitch["龍門軌跡縫合\n(單一連續 GK 點，限速 <= 7.2 m/s)"]
    GKStitch --> Stable["穩定 2D 戰術板 (每隊 <=11 人、長效 ID)"]
```

### 步驟 5：物理足球軌跡求解（`solve_physics_ball_trajectory`）
YOLO 常把白波褲、螢光黃波襪或草地白點誤當足球。我們用 **二階 Viterbi 動態規劃**（在所有候選球點之間找出最符合真實物理的唯一最佳路線）：

```mermaid
flowchart LR
    RawB["原始 YOLO\n足球偵測"] --> F1["1. 踢走白波褲\n與黃/橙色波襪"]
    F1 --> F2["2. 踢走草地\n靜態雜訊點"]
    F2 --> DP["3. Viterbi 物理尋路\n(無人不可轉>28度\n跨段 <=34 m/s)"]
    DP --> Comp["4. 補齊遮擋路線\n(<=1.4秒傳波\n及入波延伸)"]
```

---

## 4. 2D 戰術板「點擊球員即時顯示跑速（km/h）」（`match.html`）

播放或暫停期間，點擊／輕按 2D 球場上任何一位球員圓點：

```mermaid
flowchart LR
    Tap["點擊 / 輕按球員圓點\n(24 px 觸控半徑)"] --> Win["置中 0.4 秒時間窗\n(取前後各 0.2 秒座標)"]
    Win --> Math["換算 m/s -> km/h\n(乘 3.6，限制於 0..36 km/h)"]
    Math --> EMA["EMA 指數平滑 (alpha=0.22)\n60 fps 流暢更新不跳動"]
    EMA --> UI["發光選取環 + 懸浮 km/h 標籤\n+ 底部狀態欄顯示步速區間及最高速"]
    UI --> Follow["短暫被擋 (< 0.8 秒)?\n自動重新接回同隊最近球員"]
```

- **EMA（指數移動平均）白話解釋：** 每幀把 `22%` 新速度混合 `78%` 上一幀速度，令數字像汽車錶板般順滑過渡，不會因單幀微震而亂跳。
- **步速顏色區間：** `< 6 km/h` 步行（灰）、`6–14` 慢跑（綠）、`14–21` 快跑（琥珀黃）、`≥ 21 km/h` 衝刺（紅橙）。

---

## 5. 龍門 3D 剛性骨骼動作實驗室（`pipeline/gk_*`）

一般單鏡頭 3D 骨架模型單靠猜測景深，在球網後面容易把身體拉長縮短，甚至把前傾撲救誤判成「後仰」。我們的 4 步流程徹底解決：

```mermaid
flowchart LR
    Clip["龍門後方 4K 魚眼片段"] --> Calib["等距魚眼鏡頭 3D 校正\n(門柱 + 6碼/18碼禁區)"]
    Calib --> Pose2D["YOLO11m-Pose 4K 2D 關節點\n+ 3D 重力足球軌跡"]
    Pose2D --> IK["剛性骨骼 2D-IK 求解器\n(鎖定真人骨長 +\n最小化 4K 像素重投影誤差)"]
    IK --> Bio["生物力學過濾器\n(禁關節反向超伸 +\n草地接地 >= 4 cm)"]
    Bio --> View3D["gk.html 互動式 3D 實驗室\n(6 種視角、30 fps 同步)"]
```

- **IK（逆向運動學，Inverse Kinematics）白話解釋：** 我們先固定真人骨骼長度（軀幹 `0.53 m`、上臂 `0.30 m`、前臂 `0.27 m`、大腿 `0.42 m`、小腿 `0.41 m`），再自動調整各關節角度，直到 3D 骨架投影回 4K 影片時幾乎完全重疊在真實龍門身上（誤差約 `1.4–10 px`）。
- **點解前傾姿勢會自動準確？** 因為軀幹長度固定為 `0.53 m`，當龍門彎腰前傾令鏡頭中膊頭與盆骨距離縮短時，演算法必須把軀幹往前傾（`+25° 至 +38°`）才能對齊畫面像素，不會再出現不合理後仰！

---

## 6. 最高解像度合集、自動檢查與每週安全掃描流程

```mermaid
flowchart LR
    Trigger["每次 Push / PR / 逢星期一排程"] --> J1["工作 1：程式碼安全及測試\n- Bandit 靜態安全掃描\n- audit_data.py (私隱、密鑰、格式、JS)\n- pytest (11 項單元與物理測試)"]
    Trigger --> J2["工作 2：依賴套件漏洞掃描\n- pip-audit 比對 PyPI / OSV CVE 資料庫"]
    Dep["每週 Dependabot\n(星期一 04:00 UTC)"] --> PR["自動開啟安全及套件版本更新 PR"]
```

- **最高解像度完整精華合集（`pipeline/build_combined_reel.py`）：** 嚴格依 `stats.json` 次序合併。如所有片段編碼與解像度一致且總容量 `≤ 1.94 GB`（留安全空間低於 GitHub Releases 的 2 GB 上限），直接用 **FFmpeg 無損串流合併（`-c copy`）**，數秒完成且零畫質損耗；否則自動以最高可用 H.264 位元率轉檔並加上 `+faststart` 供瀏覽器即時播放。
- **私隱及資料體檢（`pipeline/audit_data.py`）：** 自動攔截任何 `/Users/` 或 `/home/` 本機路徑、密鑰 Token、重複球員 ID、每隊 `> 11` 人、瞬移龍門或 HTML/JS 語法錯誤。

---

## 7. 未來分析新比賽的實用貼士

1. **發佈前先檢查 1–2 段驗證疊圖**，確認球場線、球員及門將追蹤準確再跑整場。
2. **不要盡信攝影機自動計分牌**——以實際入波畫面核對比數。
3. **以足球及禁區動態為主，勿過度依賴場邊歡呼聲**——友誼賽雜音多且未必吹哨。
4. **按波衫選對顏色模式**：橙衫對天藍衫用 `orange_vs_blue`，淺色混穿對深色用 `light_vs_dark`。
5. **原始大檔留於本機：** 數十 GB 原片放本機或外置硬碟，透過 `./publish_match.sh` 或 `./publish_gk.sh` 將精華及完整高畫質合集上載至 GitHub Releases，保持 Git 倉庫長期輕量。
