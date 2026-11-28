import json

import numpy as np

from ownllm.data import TokenWindowDataset, clean_text, format_dialogue, load_documents, prepare_dataset
from ownllm.tokenizer import SPECIAL_TOKENS, OwnTokenizer


def test_clean_text_keeps_fullwidth_punct():
    s = clean_text("你好，世界！\r\n\r\n\r\n\x00第二行   ")
    assert s == "你好，世界！\n\n第二行"


def test_tokenizer_roundtrip(tok):
    for text in ["你好！我是我們自行訓練的 AI。", "Hello 123 🙂", "從未出現過的字：龘靐"]:
        assert tok.decode(tok.encode(text)) == text


def test_special_tokens_single_ids(tok):
    for t in SPECIAL_TOKENS:
        ids = tok.encode(t)
        assert len(ids) == 1, t
    s = format_dialogue([{"role": "user", "content": "你好"}], add_generation_prompt=True)
    ids = tok.encode(s)
    assert ids[0] == tok.user_id and ids[-1] == tok.assistant_id and tok.end_id in ids


def test_tokenizer_save_load(tok, tmp_path):
    p = tmp_path / "tok.json"
    tok.save(p)
    t2 = OwnTokenizer.load(p)
    assert t2.encode("台灣最高的山") == tok.encode("台灣最高的山")
    assert OwnTokenizer.from_str(tok.to_str()).vocab_size == tok.vocab_size


def test_bpe_compresses(tok):
    text = "台灣最高的山是玉山"
    assert len(tok.encode(text)) < len(text.encode("utf-8"))


def test_prepare_dataset_reproducible(tok, tmp_path):
    from conftest import SAMPLE_DIR
    m1 = prepare_dataset(SAMPLE_DIR, tok, tmp_path / "a", 0.1, 1337)
    m2 = prepare_dataset(SAMPLE_DIR, tok, tmp_path / "b", 0.1, 1337)
    assert m1["docs_sha256"] == m2["docs_sha256"]
    a = np.fromfile(tmp_path / "a" / "train.bin", dtype=np.uint16)
    b = np.fromfile(tmp_path / "b" / "train.bin", dtype=np.uint16)
    assert np.array_equal(a, b)
    assert m1["num_train_docs"] + m1["num_val_docs"] == m1["num_docs"]
    assert m1["num_val_docs"] >= 1
    meta = json.loads((tmp_path / "a" / "meta.json").read_text(encoding="utf-8"))
    assert meta["train_tokens"] == a.size

    ds = TokenWindowDataset(tmp_path / "a" / "train.bin", 32, 16)
    x, y = ds[3]
    assert x.shape == (32,) and y.shape == (32,)
    assert (x[1:] == y[:-1]).all()  # y 是 x 右移一位


def test_load_documents_counts(sample_docs):
    assert len(sample_docs) > 50
    assert any(d.startswith("<|user|>") for d in sample_docs)
    assert any(not d.startswith("<|user|>") for d in sample_docs)
