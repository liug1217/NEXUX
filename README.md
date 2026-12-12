# NEXUX-1

**NEXUX AI 股份有限公司** 從零自主研發的第一代通用型 AI 語言模型。

- 🧠 **完全自研**：模型架構、斷詞器、訓練流程都由 NEXUX 從零打造，不使用任何別人的預訓練模型
- 🌐 **通用型**：聊天、知識問答、寫作、翻譯、數學、程式設計，每個領域都可能是它的強項
- 📐 **50M 參數**：精確 50,473,472 個參數
- 🔁 **持續訓練**：一輪接一輪加入新語料，模型持續進步
- 🔥 **PyTorch** 實作，在 **Kaggle** GPU 上訓練

## 專案結構

```
NEXUX/
├─ nexux/        核心程式：模型、斷詞器、訓練、推論
├─ scripts/      命令列工具（語料處理、訓練、聊天）
├─ configs/      模型與訓練設定；configs/data/ 是每一版的資料配方
├─ data/         語料（每種格式依用途放對應資料夾，JSONL 為標準）
├─ tokenizer/    訓練好的斷詞器
├─ kaggle/       Kaggle 訓練 notebook
├─ tests/        自動測試
└─ docs/         架構、語料規範、訓練與持續訓練、路線圖
```

## 快速開始

所有指令都從專案根目錄執行。

```bash
pip install -r requirements.txt

# 1. 準備通用語料
python scripts/download_corpus.py --source zhwiki --max_docs 600000 --to_traditional
python scripts/download_corpus.py --source enwiki --max_docs 100000
python scripts/download_corpus.py --source fineweb_edu --max_docs 200000
python scripts/download_corpus.py --source math --max_docs 60000
python scripts/download_corpus.py --source code_python --max_docs 100000
python scripts/build_identity.py
python scripts/validate_corpus.py

# 2. 斷詞器與訓練資料 v1
python scripts/train_tokenizer.py
python scripts/prepare_data.py --mix configs/data/v1.yaml

# 3. 預訓練（50M）→ 對話微調
python scripts/model_info.py --config configs/nexux1_50m.yaml
torchrun --standalone --nproc_per_node=2 scripts/train.py --config configs/nexux1_50m.yaml
python scripts/train.py --config configs/nexux1_sft.yaml

# 4. 聊天
python scripts/chat.py --ckpt checkpoints/nexux1-50m/round1-sft/ckpt_best.pt
```

在 Kaggle 上訓練請用 [kaggle/nexux1_train.ipynb](kaggle/nexux1_train.ipynb)。

## 文件

- [技術架構](docs/ARCHITECTURE.md)
- [語料規範與格式用途](docs/DATA_SPEC.md)
- [訓練與持續訓練](docs/TRAINING.md)
- [研發路線圖](docs/ROADMAP.md)

## 測試

```bash
python -m pytest tests
```
