# NEXUX-1 技術架構

## 原則
- **完全自研**：模型架構、斷詞器詞彙表、訓練流程、權重全部由 NEXUX 從零產生，不載入任何別人的預訓練模型。
- **通用型**：語料涵蓋知識、通識、數學、程式、聊天等多個領域。
- **持續訓練**：一輪接一輪，不斷加入新語料（見 [TRAINING.md](TRAINING.md)）。
- **框架**：PyTorch（之後需要時再加入其他框架）。
- **算力**：Kaggle 免費 GPU（2 × T4 16GB，每週約 30 小時，單次 12 小時）。

## 整體流程

```
data/raw/（任何格式，待整理）
   │ convert_to_jsonl.py / download_corpus.py / build_identity.py
   ▼
data/corpus/（每種格式依用途放對應資料夾）──validate_corpus.py 檢查
   │ train_tokenizer.py（只做一次）
   ▼
tokenizer/nexux_tokenizer.json（自訓 BPE，32,000 詞）
   │ prepare_data.py --mix configs/data/v1.yaml
   ▼
data/processed/v1/train.bin, val.bin（每一輪一個資料版本）
   │ train.py --config configs/nexux1_50m.yaml（預訓練）
   ▼
checkpoints/nexux1-50m/round1/
   ├─ ckpt_stable.pt ──→ 下一輪持續訓練的起點
   └─ ckpt_best.pt
        │ train.py --config configs/nexux1_sft.yaml（對話微調）
        ▼
checkpoints/nexux1-50m/round1-sft/ckpt_best.pt（NEXUX-1：會聊天、認識自己）
   │ chat.py
   ▼
對話
```

## 模型（`nexux/model.py`）

Decoder-only Transformer：

| 元件 | 做法 |
|---|---|
| 正規化 | RMSNorm（pre-norm） |
| 位置編碼 | RoPE 旋轉位置編碼 |
| 注意力 | 多頭因果注意力，PyTorch `scaled_dot_product_attention` |
| 前饋層 | SwiGLU |
| 詞嵌入 | 輸入輸出共用（tie embeddings） |

**NEXUX-1 規格（[configs/nexux1_50m.yaml](../configs/nexux1_50m.yaml)）**

| d_model | 層數 | 注意力頭 | 前饋 | 詞彙 | 長度 | 參數量 |
|---|---|---|---|---|---|---|
| 512 | 10 | 8（每頭 64 維） | 1,536 | 32,000 | 1,024 | **50,473,472** |

參數組成：詞嵌入 16,384,000 ＋ 注意力 10,485,760 ＋ 前饋 23,592,960 ＋ 正規化 10,752。
訓練開始時程式會核對實際參數量，不一致就停止。

## 斷詞器（`nexux/tokenizer.py`）

- Byte-level BPE，用 `tokenizers` 套件在**我們自己的語料**上訓練（套件只是工具）。
- 特殊 token：`<|endoftext|>` `<|pad|>` `<|system|>` `<|user|>` `<|assistant|>` `<|end|>`
- 對話格式：`<|user|>問題<|end|><|assistant|>回答<|end|>`
- 整個 NEXUX-1 世代共用同一個斷詞器（換斷詞器 = 新世代）。

## 訓練（`nexux/train.py`）

- fp16 混合精度 + GradScaler（T4 不支援 bf16）
- AdamW、梯度裁切、梯度累積
- 學習率 wsd（warmup → 穩定 → 降溫），穩定期結束存 `ckpt_stable.pt` 給下一輪接續
- `torchrun` 多 GPU（DDP）
- 每 `save_interval` 步存 `ckpt_last.pt`；驗證進步時存 `ckpt_best.pt`
- 到 `max_hours` 自動存檔停止；`--resume_from` 接續
- checkpoint 記錄訓練歷史（每一輪的資料、步數、tokens）與累計 tokens

## 程式碼結構

```
nexux/            核心套件
  config.py       設定檔格式、精確參數量計算
  formats.py      格式用途規則與多格式讀取
  corpus.py       語料讀寫與檢查
  tokenizer.py    斷詞器與對話格式
  model.py        NEXUX-1 模型
  data.py         訓練資料載入
  train.py        訓練主程式（含持續訓練）
  generate.py     推論與對話
scripts/          命令列工具（從專案根目錄執行）
configs/          模型、訓練、資料配方（configs/data/）設定
kaggle/           Kaggle notebook
tests/            自動測試
```
