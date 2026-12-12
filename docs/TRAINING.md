# NEXUX-1 訓練與持續訓練

NEXUX-1 是**持續訓練**的模型：第一輪之後，會不斷加入新語料、接續訓練，模型越練越強。

## 模型規格

| 項目 | 值 |
|---|---|
| 參數量 | **50,473,472**（精確值，訓練開始時程式會核對） |
| 架構 | d_model 512、10 層、8 個注意力頭、SwiGLU 前饋 1536 |
| 詞彙量 | 32,000（NEXUX 自訓 BPE） |
| 上下文長度 | 1,024 tokens |
| 設定檔 | [configs/nexux1_50m.yaml](../configs/nexux1_50m.yaml) |

驗證參數量：`python scripts/model_info.py --config configs/nexux1_50m.yaml`

## 第 1 輪

```bash
python scripts/train_tokenizer.py                         # 斷詞器只訓練一次，之後每輪共用
python scripts/prepare_data.py --mix configs/data/v1.yaml  # → data/processed/v1
torchrun --standalone --nproc_per_node=2 scripts/train.py --config configs/nexux1_50m.yaml
python scripts/train.py --config configs/nexux1_sft.yaml   # 對話微調
```

- 約 10.5 億 tokens（20 倍參數量）。超過 Kaggle 單次 11 小時會自動存檔，下次用 `--resume_from` 接續。
- 產出：`checkpoints/nexux1-50m/round1/`
  - `ckpt_last.pt`：最新狀態（斷點續練）
  - `ckpt_best.pt`：驗證最佳（拿去做 SFT）
  - `ckpt_stable.pt`：**穩定期結束的權重（下一輪持續訓練從這裡接）**

## 為什麼用 wsd 學習率

wsd = warmup → **stable（穩定）** → decay（降溫）。

- 一般的 cosine 排程，學習率會一路降到最低，模型「定型」之後再接著練，效果會變差。
- wsd 大部分時間維持固定學習率，只在最後 20% 降溫。穩定期結束時另存 `ckpt_stable.pt`。
- 下一輪從 `ckpt_stable.pt` 接，模型還在「可以繼續學」的狀態；每一輪最後的降溫只是為了產出當輪可用的版本。

## 第 2 輪之後（持續訓練）

1. **加語料**：新增一份資料配方 `configs/data/v2.yaml`（可以保留舊語料、加入新語料、調整比例）。舊版本不要改，方便追溯。
2. **準備資料**：`python scripts/prepare_data.py --mix configs/data/v2.yaml`
3. **新增訓練設定**：複製 `configs/nexux1_50m.yaml` 成 `configs/nexux1_50m_round2.yaml`，修改：
   ```yaml
   train:
     run_name: round2
     init_from: checkpoints/nexux1-50m/round1/ckpt_stable.pt
     out_dir: checkpoints/nexux1-50m/round2
     data_dir: data/processed/v2
     warmup_steps: 200      # 接續訓練只需要短暫 warmup
     max_steps: 8000        # 這一輪要練的步數
   ```
   模型結構會自動沿用上一輪，不用改 `model` 區塊。
4. **訓練 + SFT**：預訓練完成後，用新的 `ckpt_best.pt` 重新做一次 SFT。

## 訓練紀錄

每個 checkpoint 都記錄：
- `history`：每一輪的名稱、用的資料、步數、tokens、開始時間
- `tokens_seen`：從第 1 輪開始累計看過的 token 總數

每一輪結束時會印出「累計已訓練 N 輪、X.XXB tokens」。訓練過程的 loss 寫在各輪資料夾的 `log.jsonl`。

## 注意事項

- **斷詞器不能換**：換了斷詞器，之前的權重就不能用。真的要換，等於開新的世代（NEXUX-2）。
- **模型結構不能改**：參數量固定在 50M。要更大的模型，就是新版本。
- 每一輪都要保存 checkpoint 到 Kaggle Dataset，否則 Kaggle 執行結束後檔案會消失。
