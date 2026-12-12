import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nexux.corpus import JsonlWriter, iter_records, validate_record  # noqa: E402


def test_text_record():
    assert validate_record({"text": "你好"}) == []
    assert validate_record({"text": "  "})
    assert validate_record({"text": "x"}, expect="chat")


def test_chat_record():
    ok = {"messages": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "嗨"}]}
    assert validate_record(ok) == []
    assert validate_record(ok, expect="text")
    bad_last = {"messages": [{"role": "user", "content": "你好"}]}
    assert validate_record(bad_last)
    bad_role = {"messages": [{"role": "bot", "content": "a"}, {"role": "assistant", "content": "b"}]}
    assert validate_record(bad_role)
    late_system = {"messages": [{"role": "user", "content": "a"}, {"role": "system", "content": "s"},
                                {"role": "assistant", "content": "b"}]}
    assert validate_record(late_system)


def test_examples_are_valid():
    for name in ("pretrain_example.jsonl", "sft_example.jsonl"):
        for line in (ROOT / "data" / "examples" / name).read_text(encoding="utf-8").splitlines():
            assert validate_record(json.loads(line)) == [], line


def test_writer_dedupes(tmp_path):
    out = tmp_path / "a.jsonl"
    with JsonlWriter(out) as w:
        w.write({"text": "同一段"})
        w.write({"text": "同一段"})
        w.write({"text": ""})
    assert w.written == 1 and w.skipped == 2
    recs = list(iter_records(out))
    assert recs[0]["id"]
