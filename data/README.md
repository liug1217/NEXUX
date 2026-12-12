# data/

NEXUX-1 的所有語料都在這裡。**每種格式有自己的用途，只放在對應的資料夾；標準格式是 JSONL。** 完整規範見 [docs/DATA_SPEC.md](../docs/DATA_SPEC.md)。

```
data/
├─ raw/            還沒整理的原始資料，任何格式（不進 git）
├─ corpus/         訓練語料
│  ├─ pretrain/    文章、書籍、文件：.jsonl .parquet .txt .md（不進 git）
│  ├─ code/        程式碼：程式碼檔 .jsonl .parquet（不進 git）
│  ├─ sft/         對話：.jsonl，或團隊用試算表寫的 .csv .tsv
│  └─ identity/    NEXUX-1 身分對話 .jsonl（由 build_identity.py 產生）
├─ identity/
│  └─ profile.yaml NEXUX-1 身分設定 ← CEO 請在這裡補公司資料
├─ processed/      斷詞後的訓練檔（自動產生，不進 git）
├─ examples/       格式範例
└─ sources.yaml    公開語料來源與授權登記
```
