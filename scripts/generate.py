"""文字續寫：python scripts/generate.py --ckpt runs/small_v1/ckpt_best.pt --prompt "台灣" """
import _bootstrap  # noqa: F401
import argparse

from ownllm.checkpoint import load_for_inference
from ownllm.generate import complete
from ownllm.utils import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    model, tok, _, _ = load_for_inference(a.ckpt, get_device(a.device))
    print(a.prompt + complete(model, tok, a.prompt, max_new_tokens=a.max_new_tokens, temperature=a.temperature,
                              top_k=a.top_k, top_p=a.top_p, seed=a.seed))


if __name__ == "__main__":
    main()
