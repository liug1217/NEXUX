# NEXUX 語料規範

**原則：每種格式有自己的用途，不是什麼都往裡塞。** 標準格式是 JSONL（UTF-8，一行一筆 JSON）。

## 格式用途

| 格式 | 用途 | 為什麼用它 | 放在哪裡 |
|---|---|---|---|
| `.jsonl` | **標準格式**，所有語料 | 一行一筆，可以串流讀取、隨時附加，壞一行不影響其他行 | 所有 `corpus/` 資料夾 |
| `.parquet` | **大型資料集**（下載的公開語料） | 欄式壓縮，檔案小、讀取快，幾十 GB 也不吃記憶體 | `pretrain/`、`code/` |
| `.txt` | **長篇純文字**：書籍、文章 | 最單純，沒有多餘結構 | `pretrain/` |
| `.md` | **結構化文件**：技術文件、教學 | 保留標題、列表、程式碼區塊，模型能學到文件結構 | `pretrain/` |
| 程式碼檔（`.py` `.js` `.java` …30 多種） | **原始程式碼** | 保留完整檔案，模型學到真實的程式結構；依副檔名自動標記語言 | `code/` |
| `.csv` `.tsv` | **團隊撰寫的問答**（用 Excel / Google 試算表） | 非工程人員也能直接編輯，一列一題 | `sft/` |
| `.gz` | **壓縮**大型 `.jsonl` `.txt` `.md` | 省 70～80% 空間 | 跟原格式同一個資料夾 |
| `.json` | **設定與中繼資料**，不當語料 | 整份要一次讀進記憶體，不適合大量資料 | `tokenizer/`、`data/processed/meta.json` |
| `.yaml` | **設定檔** | 人看得懂、可加註解 | `configs/`、`data/identity/profile.yaml` |
| `.bin` | **訓練用 token**（自動產生） | GPU 讀取最快 | `data/processed/` |
| `.pt` | **模型 checkpoint**（自動產生） | PyTorch 標準 | `checkpoints/` |

放錯資料夾的檔案**訓練時不會讀取**，`scripts/validate_corpus.py` 會列出來並說明原因。

其他格式（`.json` 資料、網頁匯出、別的欄位名稱）先放 `data/raw/`，用 `scripts/convert_to_jsonl.py` 整理成 JSONL 再放進 `corpus/`。

文字編碼自動辨識：UTF-8、Big5、GB18030。

**CSV / Parquet 自動辨識的欄位**
- 對話（`sft/`）：`問題/答案`、`問/答`、`question/answer`、`instruction/output`、`prompt/response`
- 文字（`pretrain/`、`code/`）：`text`、`content`、`body`、`article`

## 資料夾

| 資料夾 | 用途 | 可放的格式 | 進 git |
|---|---|---|---|
| `data/raw/` | 還沒整理的原始資料 | 任何格式（待轉檔） | ✗ |
| `data/corpus/pretrain/` | 一般文字：文章、百科、書籍、文件 | `.jsonl` `.parquet` `.txt` `.md`（可 `.gz`） | ✗（太大） |
| `data/corpus/code/` | 程式碼 | 程式碼檔、`.jsonl` `.parquet`（可 `.gz`） | ✗（太大） |
| `data/corpus/sft/` | 對話：日常聊天、程式問答 | `.jsonl` `.csv` `.tsv` | ✓ |
| `data/corpus/identity/` | NEXUX-1 身分對話（自動產生） | `.jsonl` | ✓ |
| `data/identity/profile.yaml` | NEXUX-1 身分設定（身分語料的來源） | YAML | ✓ |
| `data/processed/` | 斷詞後的訓練檔（自動產生） | .bin | ✗ |
| `data/examples/` | 格式範例 | JSONL | ✓ |

## 標準 JSONL 格式

不論檔案格式，讀進來後都會變成以下兩種資料。

### 文字語料（pretrain / code）

```json
{"id": "選填", "text": "內容（必填）", "source": "zhwiki", "lang": "zh", "license": "CC BY-SA 4.0"}
```

### 對話語料（sft / identity）

```json
{"id": "選填", "messages": [
  {"role": "system", "content": "選填，只能放第一則"},
  {"role": "user", "content": "使用者說的話"},
  {"role": "assistant", "content": "NEXUX-1 的回答"}
], "source": "nexux_team", "tags": ["chat"]}
```

規則：
- `role` 只能是 `system`、`user`、`assistant`
- 至少一則 `user`、一則 `assistant`，**最後一則必須是 `assistant`**
- 可以多輪（user → assistant → user → assistant …）
- 訓練時只學 `assistant` 的內容

## 撰寫對話語料的原則

NEXUX-1 的對話語料要由 **NEXUX 團隊自己撰寫或收集**：
- ❌ 不可以用 ChatGPT、Claude、Gemini 等其他 AI 產生的內容當訓練資料（違反這些服務的使用條款，也不符合「完全自研」）
- ✅ 團隊成員自己寫的對話、公司客服紀錄（需去除個資）、授權允許的公開問答資料

NEXUX-1 是**通用型**模型，對話語料要涵蓋各個領域，每個領域都可能成為它的強項。建議數量（第一代，之後持續增加）：

| 領域 | 範例 | 建議筆數 | tags |
|---|---|---|---|
| 日常聊天 | 打招呼、心情、閒聊、生活建議 | 800 | `chat` |
| 知識問答 | 歷史、地理、科學、健康、文化 | 800 | `knowledge` + 學科 |
| 寫作 | 寫信、摘要、改寫、文案、短文 | 500 | `writing` |
| 翻譯 | 中英互譯、解釋詞語 | 300 | `translation` |
| 數學與推理 | 計算、應用題、邏輯題（附步驟） | 500 | `math` |
| 程式設計 | 寫函式、解釋程式、除錯 | 500 | `code` + 語言 |
| 多輪對話 | 追問、修正、延續話題 | 300 | `multi_turn` |
| 身分問答 | 自動產生（改 `profile.yaml`） | — | `identity` |

各領域比例要平衡，不要讓某一類特別多，模型才不會偏科。

回答風格：繁體中文、友善、簡潔；不知道就說不知道。

## 常用指令

```bash
# 轉檔
python scripts/convert_to_jsonl.py data/raw/文章資料夾 --kind pretrain --source 名稱 --out data/corpus/pretrain/名稱.jsonl
python scripts/convert_to_jsonl.py data/raw/程式碼資料夾 --kind code --source 名稱 --license MIT --out data/corpus/code/名稱.jsonl
python scripts/convert_to_jsonl.py data/raw/問答.csv --kind sft --q_field 問題 --a_field 答案 --out data/corpus/sft/名稱.jsonl

# 下載公開語料（來源登記在 data/sources.yaml）
python scripts/download_corpus.py --list
python scripts/download_corpus.py --source zhwiki --max_docs 200000 --to_traditional

# 產生身分語料
python scripts/build_identity.py

# 檢查全部語料
python scripts/validate_corpus.py
```
