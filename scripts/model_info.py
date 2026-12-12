"""顯示模型設定的精確參數量與組成（不需要 PyTorch）。

  python scripts/model_info.py --config configs/nexux1_50m.yaml
"""

from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401
from nexux.config import load_config

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="NEXUX 模型參數量")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    m, t = load_config(args.config)
    d, h = m.d_model, m.ffn_hidden
    attn, mlp, norms = 4 * d * d, 3 * d * h, 2 * d
    embed = m.vocab_size * d
    total = m.param_count()

    print(f"設定：{args.config}")
    print(f"  d_model {d}｜層數 {m.n_layers}｜注意力頭 {m.n_heads}（每頭 {d // m.n_heads} 維）"
          f"｜前饋 {h}｜詞彙 {m.vocab_size:,}｜長度 {m.max_seq_len}")
    print(f"  詞嵌入（輸入輸出共用）{embed:>14,}")
    print(f"  注意力 × {m.n_layers:<2}         {attn * m.n_layers:>14,}")
    print(f"  前饋層 × {m.n_layers:<2}         {mlp * m.n_layers:>14,}")
    print(f"  正規化               {norms * m.n_layers + d:>14,}")
    print(f"  總參數量             {total:>14,}（{total / 1e6:.2f}M）")
    tokens = t.batch_size * t.grad_accum * m.max_seq_len
    print(f"\n訓練：每步 {tokens:,} tokens × GPU 數；{t.max_steps:,} 步")
    for gpus in (1, 2):
        total_tokens = tokens * gpus * t.max_steps
        print(f"  {gpus} 張 GPU：共 {total_tokens / 1e9:.2f}B tokens（{total_tokens / total:.0f} 倍參數量）")


if __name__ == "__main__":
    main()
