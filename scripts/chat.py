"""和 NEXUX-1 聊天。

  python scripts/chat.py --ckpt checkpoints/nexux1-50m/round1-sft/ckpt_best.pt
  python scripts/chat.py --ckpt checkpoints/nexux1-50m/round1-sft/ckpt_best.pt --prompt "你是誰？"
  python scripts/chat.py --ckpt checkpoints/nexux1-50m/round1/ckpt_best.pt --complete "臺灣最高的山是"

對話中輸入 /reset 清除歷史、/exit 離開。
"""

from __future__ import annotations

import argparse
import sys

import yaml

import _bootstrap  # noqa: F401
from nexux.generate import Chat, complete, load_model

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def default_system_prompt(profile_path: str) -> str:
    try:
        with open(profile_path, encoding="utf-8") as f:
            p = yaml.safe_load(f)
        return p["system_prompt"].format(**{k: v for k, v in p.items() if isinstance(v, str)})
    except (OSError, KeyError):
        return ""


def main():
    ap = argparse.ArgumentParser(description="和 NEXUX-1 聊天")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--prompt", help="只問一題就結束")
    ap.add_argument("--complete", help="純文字接續模式（測試預訓練模型）")
    ap.add_argument("--system", help="自訂系統提示詞（預設讀 data/identity/profile.yaml）")
    ap.add_argument("--no_system", action="store_true", help="不使用系統提示詞")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    model, tok, device = load_model(args.ckpt, args.device, args.tokenizer)
    gen = {"temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p}

    if args.complete:
        print(complete(model, tok, device, args.complete, args.max_new_tokens, **gen))
        return

    system = "" if args.no_system else (args.system or default_system_prompt("data/identity/profile.yaml"))
    chat = Chat(model, tok, device, system, args.max_new_tokens, **gen)

    if args.prompt:
        print(chat.ask(args.prompt))
        return

    print(f"NEXUX-1 已就緒（{device}）。輸入 /reset 清除對話、/exit 離開。\n")
    while True:
        try:
            text = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/reset":
            chat.reset()
            print("（已清除對話）\n")
            continue
        print(f"NEXUX-1：{chat.ask(text)}\n")


if __name__ == "__main__":
    main()
