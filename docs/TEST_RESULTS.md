# 實際測試紀錄（2026-11-28）

以下全部是實際執行後的輸出，沒有任何捏造。

## Phase 0：環境

| 項目 | 結果 |
|---|---|
| Python | 3.11.9 |
| PyTorch | 2.5.1+cu121 |
| CUDA | 可用（驅動回報 CUDA 13.4） |
| GPU | NVIDIA GeForce GTX 1660 SUPER，compute 7.5 |
| VRAM | 總共 6144 MB，可用約 5138 MB（桌面程式佔約 0.9 GB） |
| FP16 matmul | 正常 |
| 已安裝套件 | numpy 2.4.6、tokenizers 0.23.3、tqdm 4.70.1、pytest 9.2.0（**沒有安裝任何新套件**） |
| 工作資料夾 | 只有兩個國道遊戲專案資料夾，沒有既有的 AI 資料或 checkpoint；AI 專案建在獨立的 `own_llm/` 子資料夾，沒有動到遊戲檔案 |

## Phase 3：核心測試

### pytest（`python -m pytest tests -v`）：15 / 15 通過

| 測試 | 驗證內容 |
|---|---|
| test_forward_and_initial_loss[cpu/cuda] | forward 輸出形狀正確；隨機初始化 loss ≈ ln(vocab) |
| test_causal_mask | 修改未來 token，不影響過去位置的 logits |
| test_weight_tying_and_block_size | embedding / 輸出層共享權重；超出 context 會報錯 |
| test_training_reduces_loss[cpu/cuda] | 60 步後 loss 降到不到初始的一半 |
| test_lr_schedule | warmup + cosine 數值正確 |
| test_checkpoint_roundtrip_and_generate | 存檔後載回的權重完全相同；載回後生成結果相同；同 seed 取樣可重現；超長對話歷史不會出錯 |
| test_clean_text_keeps_fullwidth_punct | 清理資料時保留全形標點 |
| test_tokenizer_roundtrip | 中文、英文、emoji、罕見字都能編碼後原樣還原 |
| test_special_tokens_single_ids | 特殊 token 各自只佔一個 id |
| test_tokenizer_save_load | tokenizer 存檔 / 載入結果一致 |
| test_bpe_compresses | BPE 編碼後的 token 數比 byte 數少 |
| test_prepare_dataset_reproducible | 資料處理可重現；訓練 / 驗證切分正確；y 是 x 右移一位 |
| test_load_documents_counts | 範例資料讀取正確 |

### 過度擬合測試（`python scripts/overfit_test.py`）：通過

```
step    1  loss 5.9185
step  300  loss 0.0584
✓ 重現：<|user|>你好<|end|><|assistant|>你好！我是我們自行訓練的 AI。<|end|>
✓ 重現：<|user|>今天天氣如何？<|end|><|assistant|>我沒有連網，無法查詢天氣喔。<|end|>
✓ 重現：台北一〇一曾經是世界最高的建築物。
```
loss 無法降到 0 是正常的：兩句都以 `<|user|>` 開頭，下一個字是「你」還是「今」本來就無法預測，理論下限約 0.05~0.06。

### Tokenizer / 資料處理
- 87 份文件、5,635 字元；目標 vocab 8000，**實際 1308**（資料太少，學不出更多合併）
- 訓練 2,281 tokens、驗證 325 tokens（78 / 9 份文件）

### 中斷恢復（tiny 設定：`--stop-at 20`，再 `--resume auto`）
從第 20 步正確接續，學習率依原本的排程繼續下降，loss 持續變低：
```
20,6.39906,6.72282,6.891e-04   ← 中斷點
25,6.26806,,4.896e-04          ← 恢復後
40,6.03532,6.63654,1.018e-04
```

### CPU 備援
`--device cpu` 可以正常訓練（tiny，10 步）。

### VRAM 實測（`scripts/vram_probe.py`，FP16 AMP）
| 設定 | 參數 | 峰值 VRAM | 速度 |
|---|---|---|---|
| small（vocab 8000） | 13.7M | 1061 MB | 約 5,800 tokens/s |
| medium（vocab 16000） | 33.4M | 2076 MB | 約 2,460 tokens/s |

兩種設定都遠低於 6GB 上限。

## Phase 4：第一次實際 GPU 訓練（small，300 步）

11.12M 參數（vocab 1308），每步 8,192 tokens，用時約 340 秒，峰值 VRAM 650 MB。

| step | train loss | val loss |
|---|---|---|
| 50 | 2.190 | **6.457**（最佳） |
| 100 | 0.388 | 8.216 |
| 200 | 0.032 | 9.133 |
| 300 | 0.016 | 9.377 |

**解讀**：訓練 loss 從 7 左右降到 0.016，代表模型確實在學；但驗證 loss 持續上升，是典型的**過度擬合**。只有 2,281 個訓練 token，模型只是把範例背下來，沒有學到一般規律。這符合預期，**不代表模型具備聊天能力**。

### 發現並修正的問題
1. `model.py`：targets 不是連續記憶體時 `view` 會出錯 → 改用 `reshape`
2. `checkpoint.py`：用 `map_location=cuda` 載入時，RNG 狀態被搬到 GPU，導致恢復訓練失敗 → 先轉回 CPU 再還原
3. **對話完全答錯（重要）**：第一次訓練後，輸入「你好」，模型回答「二加三等於多少？」
   - 原因：訓練視窗的起點固定（stride 128），每段對話永遠只出現在一兩個固定的絕對位置；我們用的是可學習的絕對位置編碼，所以模型把內容跟位置綁死了。推論時提示從位置 0 開始，是訓練時從沒看過的情況。
   - 修正：訓練時每個視窗**隨機選起點**；每份文件（含第一份）前面加 `<|endoftext|>`，推論提示也加上，讓訓練和推論的格式一致。
   - 舊的訓練結果保留在 `runs/small_v1_old_fixed_offset/` 供對照。

修正後的評估（`scripts/evaluate.py`，ckpt_last）：
```
[台灣] → 位於東亞，是一座四面環海的島嶼。島上有高聳的山脈，也有平坦的平原，北回歸線從嘉義和花蓮通過。
使用者：你好      模型：你好！我是我們自行訓練的 AI。
使用者：你是誰？  模型：我是我們團隊自行訓練的小型語言模型。
```

## Phase 5：本機對話

### 終端機（`scripts/chat.py`，用管線送入輸入，greedy）
```
你：你好            模型：你好！我是我們自行訓練的 AI。
你：我肚子餓了      模型：我住在一台 Windows 電腦的硬碟裡。          ← 錯
你：推薦吃什麼？    模型：我是我們團隊自行訓練的小型語言模型。      ← 錯
你：/reset         （已清除對話歷史）
你：你可以上網嗎？  模型：我沒有真正的感情，我只是根據學過的文字…  ← 錯（這題在驗證集，沒訓練過）
```
程式功能（載入、多輪、清除、離開）全部正常；答錯是資料不足造成的實際結果。

### 網頁（`scripts/serve.py` + `NEXUX.html`）
- `/api/info`、`/api/chat`、首頁都正常
- 用 API 測多輪對話：「你好」→「你好！我是我們自行訓練的 AI。」，「你會做什麼？」→「我可以陪你聊天，也可以回答一些簡單的問題。」（第一次約 0.97 秒，之後約 0.16 秒）
- 在瀏覽器實際打字送出也正常，回答由模型即時產生

## 結論與下一步

整條流程（tokenizer → 資料 → GPU 訓練 → checkpoint → 恢復 → 評估 → 終端機 / 網頁對話）都已實際驗證可用。
**目前的瓶頸是資料，不是程式。**下一步：
1. 收集**有權使用**的繁體中文語料（建議先累積到數百萬 token 以上），放進 `data/raw/`
2. 重新訓練 tokenizer（vocab 8000~16000），用 small 設定訓練，觀察驗證 loss 是否能跟著下降
3. 加入 SFT loss mask（只對 AI 回答計算 loss）
4. 資料變多後改用 medium 設定，並逐項試驗 RoPE、RMSNorm、SwiGLU
