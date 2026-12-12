"""端到端測試：小語料 → 斷詞器 → 斷詞 → 預訓練 → SFT → 對話，全部在 CPU 上幾秒內跑完。"""

import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nexux.config import ModelConfig, TrainConfig  # noqa: E402
from nexux.generate import Chat, load_model  # noqa: E402
from nexux.model import NexuxLM  # noqa: E402
from nexux.tokenizer import IGNORE, NexuxTokenizer  # noqa: E402
from nexux.train import train  # noqa: E402


def run(*args, cwd):
    r = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8")
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_nexux1_is_really_50m():
    """configs/nexux1_50m.yaml 建出來的模型，實際參數量就是 50,473,472。"""
    from nexux.config import load_config
    mcfg, _ = load_config(str(ROOT / "configs" / "nexux1_50m.yaml"))
    model = NexuxLM(mcfg)
    assert model.num_params() == mcfg.param_count() == 50_473_472


def test_model_forward_and_generate():
    cfg = ModelConfig(vocab_size=100, max_seq_len=32, d_model=32, n_layers=2, n_heads=4)
    model = NexuxLM(cfg)
    assert model.num_params() == cfg.param_count()
    x = torch.randint(0, 100, (2, 16))
    _, loss = model(x, x)
    assert torch.isfinite(loss)
    loss.backward()
    out = model.eval().generate(x[:1, :4], max_new_tokens=5)
    assert out.shape == (1, 9)


def test_end_to_end(tmp_path):
    corpus = tmp_path / "data" / "corpus"
    (corpus / "pretrain").mkdir(parents=True)
    (corpus / "sft").mkdir(parents=True)
    lines = [json.dumps({"text": f"第{i}篇：NEXUX-1 是 NEXUX AI 的模型。def add(a, b): return a + b"},
                        ensure_ascii=False) for i in range(60)]
    (corpus / "pretrain" / "a.jsonl").write_text("\n".join(lines), encoding="utf-8")
    sft = [json.dumps({"messages": [{"role": "user", "content": "你是誰？"},
                                    {"role": "assistant", "content": "我是 NEXUX-1。"}]},
                      ensure_ascii=False)]
    (corpus / "sft" / "a.jsonl").write_text("\n".join(sft), encoding="utf-8")

    tok_cfg = tmp_path / "tok.yaml"
    tok_path = tmp_path / "tok.json"
    tok_cfg.write_text(
        f"vocab_size: 400\nmin_frequency: 1\ninputs: ['{(corpus / 'pretrain').as_posix()}', "
        f"'{(corpus / 'sft').as_posix()}']\noutput: '{tok_path.as_posix()}'\n", encoding="utf-8")
    run("scripts/train_tokenizer.py", "--config", str(tok_cfg), cwd=ROOT)
    run("scripts/validate_corpus.py", str(corpus), cwd=ROOT)

    processed = tmp_path / "processed"
    run("scripts/prepare_data.py", "--inputs", str(corpus / "pretrain"), "--tokenizer",
        str(tok_path), "--out_dir", str(processed), "--val_ratio", "0.2", cwd=ROOT)

    tok = NexuxTokenizer(str(tok_path))
    ids, labels = tok.encode_chat([{"role": "user", "content": "你是誰？"},
                                   {"role": "assistant", "content": "我是 NEXUX-1。"}])
    assert len(ids) == len(labels)
    learned = [i for i, l in zip(ids, labels) if l != IGNORE]
    assert tok.decode(learned) == "我是 NEXUX-1。"
    assert learned[-1] == tok.end_id

    mcfg = ModelConfig(vocab_size=400, max_seq_len=32, d_model=32, n_layers=2, n_heads=4)
    common = dict(tokenizer_path=str(tok_path), batch_size=4, grad_accum=2, max_steps=6,
                  warmup_steps=2, eval_interval=3, eval_steps=2, save_interval=3, log_interval=2,
                  dtype="fp32")
    pre_dir = tmp_path / "ckpt_pre"
    train(mcfg, TrainConfig(stage="pretrain", out_dir=str(pre_dir), data_dir=str(processed), **common))
    assert (pre_dir / "ckpt_last.pt").exists() and (pre_dir / "ckpt_best.pt").exists()

    assert (pre_dir / "ckpt_stable.pt").exists()  # wsd 穩定期結束的存檔

    # 斷點續練：再跑到第 8 步
    train(mcfg, TrainConfig(stage="pretrain", out_dir=str(pre_dir), data_dir=str(processed),
                            **{**common, "max_steps": 8}))
    last = torch.load(pre_dir / "ckpt_last.pt", weights_only=False)
    assert last["step"] == 8 and len(last["history"]) == 1

    # 持續訓練第 2 輪：從穩定期存檔接續，歷史與累計 tokens 要延續
    r2_dir = tmp_path / "ckpt_round2"
    train(mcfg, TrainConfig(stage="pretrain", run_name="round2", out_dir=str(r2_dir),
                            data_dir=str(processed), init_from=str(pre_dir / "ckpt_stable.pt"),
                            **common))
    r2 = torch.load(r2_dir / "ckpt_last.pt", weights_only=False)
    stable = torch.load(pre_dir / "ckpt_stable.pt", weights_only=False)
    assert [h["run_name"] for h in r2["history"]] == [pre_dir.name, "round2"]
    assert r2["tokens_seen"] == stable["tokens_seen"] + r2["history"][-1]["tokens"]

    sft_dir = tmp_path / "ckpt_sft"
    train(mcfg, TrainConfig(stage="sft", out_dir=str(sft_dir), init_from=str(pre_dir / "ckpt_best.pt"),
                            sft_files=[{"path": str(corpus / "sft"), "repeat": 3}], **common))

    model, tok2, device = load_model(str(sft_dir / "ckpt_best.pt"), "cpu", str(tok_path))
    reply = Chat(model, tok2, device, system_prompt="你是 NEXUX-1。", max_new_tokens=8).ask("你是誰？")
    assert isinstance(reply, str)
