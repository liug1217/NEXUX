# 技術方案報告（Phase 1）

## 1. 公開技術比較（只借鑑架構與方法，不使用任何權重）

| 項目 | GPT-2 (2019) | GPT-3 (2020) | Llama 系列 | Qwen 系列 | 我們第一代的選擇 |
|---|---|---|---|---|---|
| 架構 | Decoder-only Transformer | Decoder-only | Decoder-only | Decoder-only | **Decoder-only** |
| Tokenizer | Byte-level BPE | Byte-level BPE | SentencePiece BPE（Llama 3 改 tiktoken BPE） | Byte-level BPE | **Byte-level BPE（自己訓練）** |
| 位置編碼 | 可學習絕對位置 | 可學習絕對位置 | RoPE | RoPE | **可學習絕對位置**（最簡單、短 context 夠用） |
| 正規化 | Pre-LayerNorm | Pre-LayerNorm | Pre-RMSNorm | Pre-RMSNorm | **Pre-LayerNorm** |
| FFN | GELU, 4x | GELU, 4x | SwiGLU | SwiGLU | **GELU, 4x** |
| 注意力 | MHA + causal mask | MHA（部分 sparse） | MHA → GQA | GQA | **MHA + causal mask** |
| Embedding/輸出共享 | 是 | 是 | 否 | 視版本 | **是（省參數）** |
| Optimizer | Adam | AdamW, β2=0.95 | AdamW, β2=0.95 | AdamW | **AdamW, β2=0.95, wd=0.1** |
| LR 排程 | warmup + cosine | warmup + cosine | warmup + cosine | warmup + cosine | **warmup + cosine** |
| Loss | 下一個 token 的 cross entropy | 同左 | 同左 | 同左 | **同左** |

結論：RoPE、RMSNorm、SwiGLU、GQA 在大模型上有效，但對 1000~2000 萬參數、context 256 的小模型效益很小，卻增加除錯難度。第一代採用 **GPT-2 風格**，架構最透明、最容易驗證。第二代再逐項替換並用驗證 loss 做 A/B 比較。

## 2. 各元件說明

- **Tokenizer / BPE**：從 256 個 byte 出發，反覆合併最常出現的相鄰組合。byte-level 保證任何文字（中文、emoji、符號）都能編碼，不會有未知字。用 `tokenizers` 函式庫的 BPE **訓練器**在我們自己的資料上從零訓練（不下載任何現成詞表）。
- **Embedding**：token id → 向量（`wte`），位置 → 向量（`wpe`），兩者相加。
- **Multi-Head Self-Attention**：Q/K/V 投影後分成多頭，`softmax(QK^T/√d)V`。
- **Causal Mask**：每個位置只能看自己與之前的 token，訓練時才能平行預測「下一個字」。使用 PyTorch `scaled_dot_product_attention(is_causal=True)`，並有單元測試驗證「改未來 token 不影響過去 logits」。
- **FFN**：Linear(d→4d) → GELU → Linear(4d→d)。
- **LayerNorm（Pre-LN）**：在 attention / FFN 之前做正規化，加殘差連接，深層訓練較穩定。
- **Cross Entropy Loss**：預測下一個 token 的機率分布與真實 token 的交叉熵；`exp(loss)` 即 perplexity。
- **AdamW**：只對 2D 權重（Linear、Embedding）做 weight decay，bias/LayerNorm 不做。
- **LR Scheduler**：前 N 步線性 warmup，之後 cosine 衰減到 min_lr。
- **評估**：驗證集 loss / perplexity、固定 prompt 生成樣本、小資料過度擬合測試。

## 3. 硬體適配（GTX 1660 SUPER, 6GB, Turing sm_75）

- Turing 沒有 Tensor Core（1660 系列），但 FP16 運算速度約為 FP32 的 2 倍；**BF16 是軟體模擬，很慢**。→ 使用 **FP16 autocast + GradScaler**。
- Flash Attention 需要 sm_80 以上，PyTorch 會自動退回 memory-efficient attention。
- 實測可用 VRAM 約 5.1GB（桌面程式佔用約 0.9GB）。
- 參數記憶體估算：每個參數 FP32 權重 4B + 梯度 4B + AdamW 兩個狀態 8B = 16B。
  - small（約 1400 萬參數）≈ 0.22GB，其餘給 activation，非常寬裕。
  - 實測峰值見 `docs/TEST_RESULTS.md`。

## 4. 模型規格

| 設定檔 | 層數 | 頭數 | 維度 | Context | 用途 |
|---|---|---|---|---|---|
| `configs/tiny.json` | 2 | 2 | 64 | 64 | 單元測試 / 過度擬合測試 |
| `configs/small.json` | 6 | 6 | 384 | 256 | 第一代正式訓練 |
| `configs/medium.json` | 8 | 8 | 512 | 512 | 有更多資料後使用（已測 VRAM） |

## 5. 技術限制（誠實說明）

1. 模型能力主要取決於**資料量**。目前只有範例資料（幾十 KB），模型只會記住範例內容，**不具備真正的聊天能力**。
2. 一般經驗：要有基本語言流暢度，至少需要數千萬到上億 token 的合法授權中文語料。
3. 第一代對所有 token 計算 loss（含使用者發言）；之後可改為只對 AI 回答計算 loss（SFT loss mask）。
4. 生成未實作 KV cache，context 256 時速度足夠；擴大 context 時再加入。
