# own_llm：從零訓練的自有語言模型

- 權重**從隨機初始化開始**，不使用任何預訓練模型、不呼叫任何雲端 AI API。
- PyTorch 自寫 Decoder-only Transformer（GPT-2 風格）＋ 自己訓練的 Byte-level BPE tokenizer。
- 針對 **GTX 1660 SUPER 6GB** 設計（FP16 AMP）。
- 技術選型說明：[docs/TECH_REPORT.md](docs/TECH_REPORT.md)；實際測試紀錄：[docs/TEST_RESULTS.md](docs/TEST_RESULTS.md)

> ⚠️ `data/raw/sample/` 只有手寫的小型範例資料，**只用來確認系統能運作**。在上面訓練出的模型只會記住範例內容，不代表具備真正的聊天能力。

## 專案結構

```
own_llm/
├─ NEXUX.html              網頁聊天介面（搭配 scripts/serve.py）
├─ configs/                tiny（測試）/ small（第一代）/ medium（資料多時）
├─ data/
│  ├─ raw/                 原始資料（*.txt 一般文字、*.jsonl 對話）
│  ├─ tokenizer/           訓練好的 tokenizer.json
│  └─ processed/           train.bin / val.bin / meta.json
├─ ownllm/                 核心套件
│  ├─ config.py            設定檔
│  ├─ model.py             Transformer 模型
│  ├─ tokenizer.py         BPE tokenizer 訓練 / 編碼
│  ├─ data.py              清理、對話格式、切分、Dataset
│  ├─ trainer.py           訓練迴圈（AMP、梯度累積、裁剪、排程、驗證、恢復）
│  ├─ checkpoint.py        checkpoint 保存 / 載入
│  ├─ generate.py          文字生成與多輪對話（推論）
│  └─ utils.py             種子、裝置、VRAM
├─ scripts/                命令列入口（見下方）
├─ tests/                  pytest 單元測試
├─ runs/<run_name>/        ckpt_last.pt、ckpt_best.pt、metrics.csv、config.json
└─ docs/
```

## 最快開始：網頁聊天

雙擊 **`啟動NEXUX.bat`**：會自動載入模型（優先用程式碼模型 `runs/code_small_v1/ckpt_best.pt`），並打開瀏覽器 http://127.0.0.1:8790。
回答裡的程式碼會放在 IDE 程式碼框中：有行號和語法上色，可以直接編輯（Tab 縮排、換行自動縮排），也能複製、下載、還原；HTML / CSS / JavaScript 可以按「▶ 執行」在沙盒中預覽。

## 程式碼專長模型（第二代資料）

```powershell
python scripts/collect_code_corpus.py
```
從本機已安裝的 Python 收集寬鬆授權（PSF/MIT/BSD/Apache）的程式碼，不連網路，授權清單見 `data/raw/code_local/SOURCES.md`。
```powershell
python scripts/gen_code_dialogues.py --n 6000
```
生成中文程式問答。每題 Python 解答都會實際執行測試，JS 用 Node 驗證，HTML 會檢查標籤。
```powershell
python scripts/train_tokenizer.py --config configs/code_small.json
```
```powershell
python scripts/prepare_data.py --config configs/code_small.json
```
```powershell
python scripts/train.py --config configs/code_small.json
```
`configs/code_small.json` 的 `data.repeat` 可以設定各資料群組（`data/raw/` 第一層子資料夾）的加權倍數。

## 使用方式（Windows PowerShell，在 own_llm 資料夾內執行）

```powershell
python scripts/check_env.py
```
```powershell
python scripts/train_tokenizer.py --config configs/small.json
```
```powershell
python scripts/prepare_data.py --config configs/small.json
```
```powershell
python scripts/train.py --config configs/small.json
```
中斷（Ctrl+C）後繼續：
```powershell
python scripts/train.py --config configs/small.json --resume auto
```
評估：
```powershell
python scripts/evaluate.py --ckpt runs/small_v1/ckpt_best.pt
```
終端機聊天（/reset 清除、/exit 離開）：
```powershell
python scripts/chat.py --ckpt runs/small_v1/ckpt_best.pt
```
網頁聊天：先啟動伺服器，再開瀏覽器 http://127.0.0.1:8790
```powershell
python scripts/serve.py --ckpt runs/small_v1/ckpt_best.pt
```
測試：
```powershell
python -m pytest tests -v
```
```powershell
python scripts/overfit_test.py
```

## 加入自己的資料

把**有權使用**的資料放進 `data/raw/`（可建子資料夾），然後依序重跑 tokenizer → prepare_data → train。
換資料後 tokenizer 會改變，舊 checkpoint 要配舊 tokenizer（checkpoint 內已附帶自己的 tokenizer，推論不受影響）。

## 訓練與推論的分離

- 訓練：`scripts/train.py` → `ownllm/trainer.py`（model.train()、反向傳播、更新權重）
- 推論：`chat.py` / `serve.py` / `generate.py` → `ownllm/generate.py`（model.eval()、torch.no_grad()，不改權重）
