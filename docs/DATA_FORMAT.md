# 標準資料格式（v1）

所有訓練資料統一放在 `data/standard/<資料集名稱>/`，每個資料集一個資料夾：

```
data/standard/
└─ zh_code_instruct_synth/
   ├─ data-00000.jsonl     資料本體（每行一筆 JSON，UTF-8，超過 64MB 自動分檔）
   ├─ dataset_card.md      資料集說明卡：來源、授權、用途、產生方式、注意事項
   └─ stats.json           統計：筆數、字元數、類型 / 語言分布、產生時間
```

## 每筆紀錄的欄位

| 欄位 | 必填 | 說明 |
|---|---|---|
| `id` | 是 | 全域唯一，格式 `<資料集>-<流水號>` |
| `type` | 是 | `chat`（對話）、`code`（程式碼檔案）、`text`（一般文字 / 文件） |
| `lang` | 是 | 自然語言用 BCP-47（`zh-Hant`、`en`）；程式碼用語言名（`python`、`javascript`、`html`、`css`、`sql`） |
| `source` | 是 | 來源說明（原始檔相對路徑、產生器名稱、或「原創手寫」） |
| `license` | 是 | SPDX 授權代號或說明（例如 `PSF-2.0`、`MIT`、`原創（專案自有）`） |
| `tags` | 否 | 字串陣列，例如 `["python", "debug"]` |
| `messages` | type=chat 時必填 | `[{"role": "user"|"assistant", "content": "..."}]`，至少一組，user 開頭 |
| `text` | type=code/text 時必填 | 文字內容 |

範例：

```json
{"id": "zh_code_concepts-000001", "type": "chat", "lang": "zh-Hant", "source": "原創手寫", "license": "原創（專案自有）", "tags": ["python", "概念"], "messages": [{"role": "user", "content": "list 和 tuple 差在哪？"}, {"role": "assistant", "content": "..."}]}
{"id": "code_python_local-000001", "type": "code", "lang": "python", "source": "python_stdlib/json/__init__.py", "license": "PSF-2.0", "text": "..."}
```

## 規則

1. **只收有權使用的資料**：原創、或授權在允許清單內（PSF / MIT / BSD / Apache-2.0 / ISC / 0BSD / BlueOak-1.0.0 / Unlicense / CC0）。授權不明一律排除。
2. 每個資料集必須有 `dataset_card.md` 寫明來源與授權。
3. 產生資料的程式放在 `scripts/`，資料可以從程式完整重建。
4. 資料集內去重複（以內容 SHA-256 判斷）。
5. 訓練時的加權倍數在設定檔 `data.repeat` 設定，以資料集名稱為鍵。

## 工具

- `scripts/build_datasets.py`：產生或重建所有標準資料集
- `scripts/validate_datasets.py`：檢查每筆紀錄是否符合本規格
- `ownllm/dataset_io.py`：讀寫函式庫
