import math

import pytest
import torch

from ownllm.checkpoint import load_for_inference, save_checkpoint
from ownllm.config import Config, ModelConfig
from ownllm.generate import chat_reply, generate_ids
from ownllm.model import GPT
from ownllm.trainer import lr_at

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def small_cfg(vocab=300, T=32):
    return ModelConfig(vocab_size=vocab, block_size=T, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


@pytest.mark.parametrize("device", DEVICES)
def test_forward_and_initial_loss(device):
    torch.manual_seed(0)
    m = GPT(small_cfg()).to(device)
    x = torch.randint(0, 300, (4, 32), device=device)
    logits, loss = m(x, x)
    assert logits.shape == (4, 32, 300)
    # 隨機初始化時 loss 應接近 ln(vocab)
    assert abs(loss.item() - math.log(300)) < 0.5


def test_causal_mask():
    """改變未來的 token，不應影響過去位置的輸出。"""
    torch.manual_seed(0)
    m = GPT(small_cfg()).eval()
    x = torch.randint(0, 300, (1, 32))
    x2 = x.clone()
    x2[0, 20:] = torch.randint(0, 300, (12,))
    with torch.no_grad():
        a, _ = m(x)
        b, _ = m(x2)
    assert torch.allclose(a[0, :20], b[0, :20], atol=1e-5)
    assert not torch.allclose(a[0, 20:], b[0, 20:], atol=1e-5)


def test_weight_tying_and_block_size():
    m = GPT(small_cfg())
    assert m.lm_head.weight.data_ptr() == m.wte.weight.data_ptr()
    with pytest.raises(ValueError):
        m(torch.zeros(1, 33, dtype=torch.long))


@pytest.mark.parametrize("device", DEVICES)
def test_training_reduces_loss(device):
    torch.manual_seed(0)
    m = GPT(small_cfg()).to(device)
    opt = m.configure_optimizer(3e-3, 0.1, (0.9, 0.95), device)
    x = torch.randint(0, 300, (8, 33), device=device)
    losses = []
    for _ in range(60):
        _, loss = m(x[:, :-1], x[:, 1:])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5


def test_lr_schedule():
    tc = Config().train
    tc.lr, tc.min_lr, tc.warmup_steps, tc.max_steps = 1e-3, 1e-4, 10, 110
    assert lr_at(0, tc) == pytest.approx(1e-4)
    assert lr_at(9, tc) == pytest.approx(1e-3)
    assert lr_at(60, tc) == pytest.approx(5.5e-4)
    assert lr_at(110, tc) == pytest.approx(1e-4)


def test_checkpoint_roundtrip_and_generate(tok, tmp_path):
    cfg = Config()
    cfg.model = small_cfg(vocab=tok.vocab_size, T=64)
    torch.manual_seed(0)
    m = GPT(cfg.model)
    opt = m.configure_optimizer(1e-3, 0.1, (0.9, 0.95), "cpu")
    p = tmp_path / "c.pt"
    save_checkpoint(p, m, opt, None, 7, 1.23, cfg, tok)
    m2, tok2, cfg2, st = load_for_inference(p, "cpu")
    assert st["step"] == 7 and cfg2.model.n_embd == 32
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), k
    ids = tok.encode("台灣")
    out1 = generate_ids(m, ids, max_new_tokens=10, temperature=0)
    out2 = generate_ids(m2, tok2.encode("台灣"), max_new_tokens=10, temperature=0)
    assert out1 == out2 and len(out1) == 10
    # 取樣模式 + 同 seed 可重現
    s1 = generate_ids(m, ids, max_new_tokens=10, temperature=1.0, seed=3)
    s2 = generate_ids(m, ids, max_new_tokens=10, temperature=1.0, seed=3)
    assert s1 == s2
    # 多輪對話：歷史超過 context 也不會出錯
    hist = [{"role": "user", "content": "你好" * 30}, {"role": "assistant", "content": "嗨" * 30},
            {"role": "user", "content": "你是誰？"}]
    r = chat_reply(m, tok, hist, max_new_tokens=8, temperature=0)
    assert isinstance(r, str)
