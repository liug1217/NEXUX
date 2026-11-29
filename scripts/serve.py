"""本機網頁聊天伺服器（只用 Python 標準函式庫，不連任何雲端 API）。可同時載入多個模型，網頁依 model 參數選擇。

python scripts/serve.py                      # 自動載入找得到的模型（NEXUX-1、General、Code）
python scripts/serve.py --ckpt runs/x.pt     # 只載入指定的一個（舊用法）
python scripts/serve.py --model general=runs/nexux-1-general/ownllm_infer.pt --model code=...
然後用瀏覽器開 http://127.0.0.1:8790"""
import _bootstrap  # noqa: F401
import argparse
import hmac
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ownllm.checkpoint import load_for_inference
from ownllm.generate import chat_reply
from ownllm.utils import get_device

ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / "NEXUX.html"
# 模型註冊資料：代號 → (顯示名稱, 用途, 預設檔案候選)。AGENT_MODELS = 可以讓「團隊」裡的 AI 成員選用的模型及其類型（內建成員只顯示同類型的模型）
AGENT_MODELS = {"general": "general", "code": "code", "security": "security", "stem": "stem", "insight": "insight", "lingua": "lingua"}
CATALOG = {
    "nexux1": ("NEXUX-1（舊版）", "舊版混合模型（一般對話＋程式一起訓練），保留供比較",
               ["runs/nexux1/ownllm_infer.pt", "runs/mix_small_v2/ckpt_best.pt", "runs/code_small_v1/ckpt_best.pt", "runs/small_v1/ckpt_last.pt"]),
    "general": ("NEXUX-1 General", "一般聊天、知識問答、分析與推理", ["runs/nexux-1-general/ownllm_infer.pt"]),
    "code": ("NEXUX-1 Code", "程式生成、理解、除錯與技術問題", ["runs/nexux-1-code/ownllm_infer.pt"]),
    "security": ("NEXUX-1 Security", "資安工程師、資安顧問共用：程式碼安全、防詐騙、密碼與隱私", ["runs/nexux-1-security/ownllm_infer.pt"]),
    "stem": ("NEXUX-1 STEM", "科學顧問、數學顧問共用：數學解題與驗算、科學原理", ["runs/nexux-1-stem/ownllm_infer.pt"]),
    "insight": ("NEXUX-1 Insight", "研究顧問、資料分析師共用：資料分析、技術比較、研究方法", ["runs/nexux-1-insight/ownllm_infer.pt"]),
    "lingua": ("NEXUX-1 Lingua", "語言顧問專用：校正、改寫、翻譯與寫作", ["runs/nexux-1-lingua/ownllm_infer.pt"]),
}


def load_models(pairs, device):
    models, infos = {}, []
    for key, path in pairs:
        name, desc, _ = CATALOG.get(key, (key, "", []))
        if not path:
            infos.append({"key": key, "name": name, "desc": desc, "loaded": False, "agent": key in AGENT_MODELS, "kind": AGENT_MODELS.get(key)})
            continue
        model, tok, cfg, st = load_for_inference(path, device)
        models[key] = (model, tok)
        infos.append({"key": key, "name": name, "desc": desc, "loaded": True, "agent": key in AGENT_MODELS, "kind": AGENT_MODELS.get(key), "ckpt": str(path), "step": st["step"],
                      "params_M": round(model.num_params() / 1e6, 2), "block_size": cfg.model.block_size,
                      "vocab_size": tok.vocab_size, "best_val": st.get("best_val"), "device": str(device)})
        print(f"已載入 {name}：{path}（第 {st['step']} 步）")
    return models, infos


def make_handler(models, infos, default):
    lock = threading.Lock()
    base = next(i for i in infos if i["key"] == default)
    info = dict(base, models=infos, default=default)   # 保留舊欄位（單一模型時的格式），另外列出全部模型

    class Handler(BaseHTTPRequestHandler):
        upload_lock = threading.Lock()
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
            if self.path.startswith("/api/upload"):
                return self._upload()
            if self.path != "/api/chat":
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                history = [m for m in req["history"] if m.get("role") in ("user", "assistant") and m.get("content")]
                if not history or history[-1]["role"] != "user":
                    return self._json(400, {"error": "最後一則必須是使用者訊息"})
                want = req.get("model") or default
                key = want if want in models else default        # 要求的模型還沒載入 → 用預設模型，並在回應中註明
                model, tok = models[key]
                kw = dict(
                    temperature=float(req.get("temperature", 0.7)),
                    top_k=int(req.get("top_k", 40)),
                    top_p=float(req.get("top_p", 0.9)),
                    max_new_tokens=max(1, min(int(req.get("max_new_tokens", 400)), 800)),
                )
                with lock:   # GPU 一次只處理一個請求
                    reply = chat_reply(model, tok, history, **kw)
                self._json(200, {"reply": reply, "model": key, "requested": want, "fallback": key != want})
            except Exception as e:  # noqa: BLE001
                self._json(500, {"error": f"{type(e).__name__}: {e}"})

        def _upload(self):
            """臨時上傳入口：只有啟動時設定環境變數 NEXUX_UPLOAD_TOKEN 才存在。
            分塊上傳（可多條連線同時傳）：?model=代號&offset=位置&total=總大小 → 寫入 .part；
            全部傳完再 ?model=代號&total=總大小&commit=1 → 檢查檔案內的 model_key 相符才替換（舊檔改名保留）。"""
            from urllib.parse import parse_qs, urlparse
            token = os.environ.get("NEXUX_UPLOAD_TOKEN", "")
            if len(token) < 24:
                return self._json(404, {"error": "not found"})
            if not hmac.compare_digest(self.headers.get("X-Upload-Token", ""), token):
                return self._json(403, {"error": "forbidden"})
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            key = q.get("model", "")
            if key not in CATALOG or key == "nexux1":
                return self._json(400, {"error": "未登記的模型代號"})
            total = int(q.get("total", 0))
            if not (1_000_000 < total < 400_000_000):
                return self._json(400, {"error": "檔案大小不合理"})
            d = ROOT / "runs" / f"nexux-1-{key}"
            d.mkdir(parents=True, exist_ok=True)
            part = d / "ownllm_infer.pt.part"
            if q.get("commit"):
                import torch
                if not part.exists() or part.stat().st_size != total:
                    return self._json(400, {"error": f"檔案不完整（{part.stat().st_size if part.exists() else 0}/{total}）"})
                try:
                    st = torch.load(part, map_location="cpu", weights_only=False)
                    got = (st.get("extra") or {}).get("model_key")
                    assert got == key, f"檔案內的 model_key 是 {got}，不是 {key}"
                except Exception as e:  # noqa: BLE001
                    part.unlink(missing_ok=True)
                    return self._json(400, {"error": f"檔案驗證失敗：{e}"})
                dst = d / "ownllm_infer.pt"
                if dst.exists():
                    dst.replace(d / "ownllm_infer.prev.pt")   # 舊檔保留，不刪除
                part.replace(dst)
                print(f"[upload] 已收到 {key}：{dst}（{total / 1e6:.1f} MB，第 {st.get('step')} 步）", flush=True)
                return self._json(200, {"ok": True, "model": key, "step": st.get("step")})
            off = int(q.get("offset", -1))
            n = int(self.headers.get("Content-Length", 0))
            if off < 0 or n <= 0 or n > 64_000_000 or off + n > total:
                return self._json(400, {"error": "分塊範圍不正確"})
            data = self.rfile.read(n)
            if len(data) != n:
                return self._json(400, {"error": "分塊不完整"})
            with self.upload_lock:
                if not part.exists():
                    with open(part, "wb") as f:
                        f.truncate(total)
            with open(part, "r+b") as f:
                f.seek(off); f.write(data)
            return self._json(200, {"ok": True, "offset": off, "bytes": n})

        def log_message(self, fmt, *args):
            print("[serve]", fmt % args)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="只載入這一個 checkpoint（當作 NEXUX-1）")
    ap.add_argument("--model", action="append", default=[], help="代號=檔案，例如 general=runs/nexux-1-general/ownllm_infer.pt")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if a.ckpt:
        pairs = [("nexux1", a.ckpt)]
    elif a.model:
        pairs = [tuple(x.split("=", 1)) for x in a.model]
    else:   # 自動：每個模型找第一個存在的檔案；找不到的標成「尚未上線」
        pairs = [(k, next((str(ROOT / c) for c in cands if (ROOT / c).exists()), None)) for k, (_, _, cands) in CATALOG.items()]
    device = get_device(a.device)
    models, infos = load_models(pairs, device)
    if not models:
        raise SystemExit("找不到任何 checkpoint，請先訓練模型或用 --ckpt 指定")
    # 新模型上線後預設用 General；舊版 NEXUX-1 保留，可在選單手動選
    default = next((k for k in ("general", "nexux1") if k in models), next(iter(models)))
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(models, infos, default))
    print(f"預設模型：{default}；可用：{list(models)}")
    print(f"請用瀏覽器開啟 http://127.0.0.1:{a.port}  （Ctrl+C 停止）")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
