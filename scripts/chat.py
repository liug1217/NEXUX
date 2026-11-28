"""本機互動聊天（純推論，不會更新模型權重）。
python scripts/chat.py --ckpt runs/small_v1/ckpt_best.pt
指令：/reset 清除對話歷史、/exit 離開"""
import _bootstrap  # noqa: F401
import argparse

from ownllm.checkpoint import load_for_inference
from ownllm.generate import chat_reply
from ownllm.utils import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--temperature", type=float, default=0.7, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = get_device(a.device)
    model, tok, cfg, st = load_for_inference(a.ckpt, device)
    print(f"已載入自有模型：{a.ckpt}（第 {st['step']} 步，{model.num_params() / 1e6:.2f}M 參數，{device}）")
    print("輸入文字開始對話；/reset 清除歷史，/exit 離開。\n")

    history: list[dict] = []
    while True:
        try:
            user = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            history.clear()
            print("（已清除對話歷史）\n")
            continue
        history.append({"role": "user", "content": user})
        reply = chat_reply(model, tok, history, max_new_tokens=a.max_new_tokens,
                           temperature=a.temperature, top_k=a.top_k, top_p=a.top_p)
        history.append({"role": "assistant", "content": reply})
        print(f"模型：{reply}\n")
    print("再見！")


if __name__ == "__main__":
    main()
