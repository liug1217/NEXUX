# NEXUXAI 多人協作平台：Phase 1 技術現況報告與部署方案

日期：2026-11-29。本報告根據實際檢查程式碼、伺服器與硬體寫成，不以畫面判斷後端是否完成。

## 1. 模型訓練狀態

- 目前**沒有任何訓練在進行**。General、Code 與 5 個 LoRA 外掛都已在 Kaggle 練完並傳回本機。
- 網站開發不會修改訓練程式（`ownllm/trainer.py`、`scripts/kaggle_run.py`）、任何權重或 checkpoint。

## 2. 現況總表

| 項目 | 現況 | 結論 |
| --- | --- | --- |
| 前端 | 單一檔案 `NEXUX.html`（原生 JS，約 2,300 行），Vercel 靜態部署到 ai.nexuxai.net（`vercel.json` 只把 `/` 指到 `NEXUX.html`） | 已存在 |
| 後端 | `scripts/serve.py`：Python 標準函式庫 `http.server`，在這台電腦的 8790 埠，只有 `/api/info`、`/api/chat`（上傳入口已關閉） | 只有 AI 推論，**沒有帳號、聊天室、會議 API** |
| 對外連線 | Tailscale Funnel：`https://node-1.tailfdfee1.ts.net/nexux` → 127.0.0.1:8790（HTTPS 由 Tailscale 提供；`/` 是智行地圖，不能動） | 已存在 |
| 資料庫 | **沒有**。對話、團隊成員、設定、回饋全部存在各自瀏覽器的 localStorage（`nx.convs`、`nx.team`、`nx.settings`…） | 需要新增 |
| 帳號／登入 | 沒有 | 需要新增 |
| 多人聊天室、邀請、通知 | 沒有 | 需要新增 |
| 即時通訊 | 沒有（只有一般 HTTP 請求） | 需要新增 |
| AI 成員 | 前端團隊資料（9 位內建＋自訂），存在 localStorage | 已存在，需搬到後端才能多人共用 |
| AI 協作 | 前端協作引擎：自動選成員、平行（依 GPU 排程）／順序／討論、整合結論 | 已存在，需改成後端事件驅動、AI 自行決定協作方式 |
| 模型 | General、Code、Coder／Security／STEM／Insight／Lingua 外掛（合併在 General 上）、舊版 NEXUX-1 | 已存在；**專長回答品質仍差** |
| 推論能力 | GTX 1660 SUPER 6GB，一次一個請求（`parallel_slots = 1`），8 個模型常駐約佔 3.1GB | 只能排隊推論，不能真正平行 |
| Team 按鈕 | 打開 AI 成員選單（加入對話、+1、協作方式、管理團隊、新增成員） | 已存在；要加「人類使用者／邀請」分頁 |
| SVG 圖示 | 每位成員一個 SVG（`COLLAB.icon`）；**本次已修好重複圖示**：訊息只留大圖示、團隊面板改用同一套 SVG | 已修復 |
| TTS | 沒有 | 需要新增 |
| 文字浮水印 | 沒有；但推論程式 `ownllm/generate.py` 是我們自己的，可以直接控制 logits 與取樣（第 34～47 行） | 可做原型 |

本機可用資源：RAM 24GB、磁碟剩 660GB、Python 3.11、SQLite 3.45、Pillow 已安裝；FastAPI、argon2、websockets 尚未安裝。

## 3. 部署方案（需要決定）

前端在 `ai.nexuxai.net`（Vercel），後端在這台電腦。登入 Cookie 要安全（HttpOnly、Secure、SameSite），前後端最好在**同一個網站（nexuxai.net）**底下，否則瀏覽器會擋第三方 Cookie。

| 方案 | 做法 | 費用 | 優點 | 限制 |
| --- | --- | --- | --- | --- |
| **A1. 本機後端＋Vercel 轉送** | 後端改用 FastAPI＋SQLite 跑在這台電腦；`ai.nexuxai.net/api/*` 由 Vercel 轉送到 Tailscale 網址，Cookie 屬於 ai.nexuxai.net；即時訊息用一次性票證直接連 Tailscale 的 WebSocket | 0 元 | 不用改 DNS，馬上能做 | 電腦關機、斷網時帳號與聊天室都不能用；家用網路頻寬 |
| **A2. 本機後端＋Cloudflare Tunnel** | 同上，但用 Cloudflare Tunnel 開 `api.nexuxai.net`，Cookie 可以設在 nexuxai.net | 0 元 | 網址正式、WebSocket 單純 | 要把 nexuxai.net 的 DNS 移到 Cloudflare（會影響正式網站設定）；電腦關機一樣停擺 |
| **B. 雲端後端＋家裡推論** | 帳號、聊天室、資料庫、即時通訊放雲端（小型 VPS 或 Render／Fly.io＋託管 PostgreSQL）；家裡電腦主動連上雲端領取 AI 工作 | 約每月 5～20 美元 | 電腦關機時網站、帳號、聊天室照常，只有 AI 回答會排隊 | 每月費用；要申請雲端帳號 |

**建議**：先用 A1 在本機開發與測試全部功能（程式寫成之後可以直接搬到 B）；使用者變多或需要 24 小時服務時再改 B。

## 4. TTS 模型（Fun-CosyVoice3-0.5B-2512）

| 項目 | 結果 |
| --- | --- |
| 權重授權 | Apache-2.0（模型卡另有「學術用途」免責聲明，不是授權條款，但商用前要再確認） |
| 程式授權 | Apache-2.0 |
| 語言 | 9 種語言含中文，18 種以上方言口音；**沒有特別提到繁體中文或台灣口音**，台灣用語讀音要實測 |
| 下載大小 | **9.75GB** |
| 環境 | 官方只支援 Linux（Python 3.10、torch 2.3.1＋CUDA 12.1）；Windows 只有 CPU 版 ONNX，GPU 加速沒有官方支援 → 建議在 WSL2 裡跑 |
| 硬體 | 官方沒寫顯示卡需求；這台 6GB 顯示卡已被 8 個模型佔 3.1GB，可能要和模型分時使用 |
| 聲音複製 | 支援零樣本聲音複製 → 只能用有授權或本人同意的聲音素材 |

需要你同意才能進行：下載 9.75GB、在 WSL2 安裝 Linux 版環境。

## 5. 實作順序（照任務的 Phase 3～9）

1. Phase 3 帳號：FastAPI＋SQLite（WAL 模式＋每日備份）、Argon2id（argon2-cffi）、伺服器端 Session、Pillow 重新編碼頭像。
2. Phase 4 聊天室與邀請：ChatRoom／Member／Invitation／Notification、WebSocket 即時推送、所有 API 後端驗權。
3. Phase 5 協作引擎：搬到後端，事件佇列＋成員狀態＋輪數限制，AI 自行決定協作方式。
4. Phase 6 自主會議：會議頁面、通知、使用者加入／離開、會議紀錄。
5. Phase 7 TTS：獨立 TTS Engine（可替換模型），等你同意下載後實作。
6. Phase 8 浮水印：先寫推論層設計與原型（綠名單統計式＋伺服器簽章分開），不影響現有推論。
7. Phase 9 整體測試。

## 6. 已完成（本次）

- Phase 2：修好重複的成員圖示（已實作、已測試：電腦版、手機版截圖，主控台無錯誤）。
