"""本機網頁聊天伺服器（只用 Python 標準函式庫，不連任何雲端 API）。
python scripts/serve.py --ckpt runs/small_v1/ckpt_best.pt
然後用瀏覽器開 http://127.0.0.1:8790"""
import _bootstrap  # noqa: F401
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ownllm.checkpoint import load_for_inference
from ownllm.generate import chat_reply
from ownllm.utils import get_device

HTML = Path(__file__).resolve().parent.parent / "NEXUX.html"


def make_handler(model, tok, info):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")   # 允許直接雙擊開啟 NEXUX.html（file://）
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Private-Network", "true")   # 公開網站（ai.nexuxai.net）連到 Tailscale 主機時需要
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_OPTIONS(self):
            self._send(204, b"", "text/plain")

        def do_GET(self):
            if self.path in ("/", "/NEXUX.html", "/AI.html", "/index.html"):
                self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._json(200, info)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/chat":
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                history = [m for m in req["history"] if m.get("role") in ("user", "assistant") and m.get("content")]
                if not history or history[-1]["role"] != "user":
                    return self._json(400, {"error": "最後一則必須是使用者訊息"})
                kw = dict(
                    temperature=float(req.get("temperature", 0.7)),
                    top_k=int(req.get("top_k", 40)),
                    top_p=float(req.get("top_p", 0.9)),
                    max_new_tokens=max(1, min(int(req.get("max_new_tokens", 400)), 800)),
                )
                with lock:   # GPU 一次只處理一個請求
                    reply = chat_reply(model, tok, history, **kw)
                self._json(200, {"reply": reply})
            except Exception as e:  # noqa: BLE001
                self._json(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, fmt, *args):
            print("[serve]", fmt % args)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="不指定時依序找 nexux1、mix_small_v2、code_small_v1、small_v1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if a.ckpt is None:
        root = Path(__file__).resolve().parent.parent / "runs"
        for cand in ("nexux1/ownllm_infer.pt", "mix_small_v2/ckpt_best.pt", "code_small_v1/ckpt_best.pt", "small_v1/ckpt_last.pt"):
            if (root / cand).exists():
                a.ckpt = str(root / cand)
                break
        else:
            raise SystemExit("找不到任何 checkpoint，請先訓練模型或用 --ckpt 指定")
    device = get_device(a.device)
    model, tok, cfg, st = load_for_inference(a.ckpt, device)
    info = {"ckpt": a.ckpt, "step": st["step"], "params_M": round(model.num_params() / 1e6, 2),
            "device": str(device), "block_size": cfg.model.block_size, "vocab_size": tok.vocab_size,
            "best_val": st.get("best_val")}
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(model, tok, info))
    print(f"模型已載入：{info}")
    print(f"請用瀏覽器開啟 http://127.0.0.1:{a.port}  （Ctrl+C 停止）")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
