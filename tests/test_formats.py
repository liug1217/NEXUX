"""格式用途測試：每種格式只在對應的資料夾被讀取。不需要 PyTorch：python tests/test_formats.py"""

import gzip
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nexux.corpus import iter_records, validate_record  # noqa: E402
from nexux.formats import file_ext, folder_kind, scan_files  # noqa: E402


def j(obj):
    return json.dumps(obj, ensure_ascii=False)


def build_corpus(root: Path) -> Path:
    c = root / "data" / "corpus"
    pre, code, sft = c / "pretrain", c / "code", c / "sft"
    for d in (pre, code, sft):
        d.mkdir(parents=True)

    # pretrain：.jsonl .parquet(略) .txt .md .gz 正確；.csv .json .py 放錯
    (pre / "wiki.jsonl").write_text(j({"text": "JSONL 文章"}), encoding="utf-8")
    (pre / "book.txt").write_bytes("Big5 編碼的繁體書籍".encode("cp950"))
    (pre / "guide.md").write_text("# 標題\n\nMarkdown 文件", encoding="utf-8")
    (pre / "big.jsonl.gz").write_bytes(gzip.compress(j({"text": "壓縮文章"}).encode("utf-8")))
    (pre / "wrong.csv").write_text("text\nCSV 不該在這\n", encoding="utf-8")
    (pre / "wrong.json").write_text(j([{"text": "JSON 不該在這"}]), encoding="utf-8")
    (pre / "wrong.py").write_text("x = 1\n", encoding="utf-8")
    (pre / "README.md").write_text("說明檔，略過", encoding="utf-8")

    # code：程式碼檔、.jsonl 正確；.txt 放錯
    (code / "add.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (code / "app.js").write_text("const x = 1;\n", encoding="utf-8")
    (code / "collected.jsonl").write_text(j({"text": "int main() {}", "lang": "c"}), encoding="utf-8")
    (code / "notes.txt").write_text("不該在這", encoding="utf-8")
    (code / "__pycache__").mkdir()
    (code / "__pycache__" / "x.py").write_text("ignored = 1", encoding="utf-8")

    # sft：.jsonl .csv .tsv 正確；.md .json 放錯
    (sft / "chat.jsonl").write_text(j({"messages": [{"role": "user", "content": "嗨"},
                                                    {"role": "assistant", "content": "你好！"}]}),
                                    encoding="utf-8")
    (sft / "team.csv").write_text("問題,答案\n你是誰？,我是 NEXUX-1。\n", encoding="utf-8")
    (sft / "team.tsv").write_text("question\tanswer\n1+1?\t2\n", encoding="utf-8")
    (sft / "wrong.md").write_text("不該在這", encoding="utf-8")
    (sft / "wrong.json").write_text(j([{"question": "a", "answer": "b"}]), encoding="utf-8")
    return c


def test_file_ext():
    assert file_ext(Path("a.jsonl.gz")) == (".jsonl", True)
    assert file_ext(Path("A.CSV")) == (".csv", False)


def test_folder_rules():
    with tempfile.TemporaryDirectory() as tmp:
        c = build_corpus(Path(tmp))
        assert folder_kind(c / "pretrain" / "x.txt") == "pretrain"
        assert folder_kind(Path(tmp) / "code" / "x.py") is None  # 不在 corpus/ 底下

        for kind, good, bad in [
            ("pretrain", {"wiki.jsonl", "book.txt", "guide.md", "big.jsonl.gz"},
             {"wrong.csv", "wrong.json", "wrong.py"}),
            ("code", {"add.py", "app.js", "collected.jsonl"}, {"notes.txt"}),
            ("sft", {"chat.jsonl", "team.csv", "team.tsv"}, {"wrong.md", "wrong.json"}),
        ]:
            ok, rejected = scan_files(c / kind)
            assert {f.name for f in ok} == good, kind
            assert {f.name for f, _ in rejected} == bad, kind


def test_reading():
    with tempfile.TemporaryDirectory() as tmp:
        c = build_corpus(Path(tmp))
        texts = [r["text"] for r in iter_records(c / "pretrain")]
        assert sorted(texts) == sorted(["JSONL 文章", "Big5 編碼的繁體書籍", "# 標題\n\nMarkdown 文件", "壓縮文章"])

        code = list(iter_records(c / "code"))
        assert {r.get("lang") for r in code} == {"python", "javascript", "c"}

        chats = list(iter_records(c / "sft"))
        assert len(chats) == 3
        for r in chats:
            assert validate_record(r, expect="chat") == []


def test_unicode_line_separators_kept():
    """文章裡的 U+2028、U+2029、\\x85 不能被當成換行（維基百科真的有這種字元）。"""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "data" / "corpus" / "pretrain"
        d.mkdir(parents=True)
        text = "第一段 第二段 第三段\x85第四段"
        (d / "a.jsonl").write_text(j({"text": text}) + "\n" + j({"text": "另一篇"}) + "\n",
                                   encoding="utf-8")
        texts = [r["text"] for r in iter_records(d)]
        assert texts == [text, "另一篇"]
        sft = Path(tmp) / "data" / "corpus" / "sft"
        sft.mkdir(parents=True)
        (sft / "q.csv").write_text("問題,答案\n你好 嗎,很好\n", encoding="utf-8")
        recs = list(iter_records(sft))
        assert recs[0]["messages"][0]["content"] == "你好 嗎"


def test_raw_reads_everything():
    """data/raw/ 不受用途限制（轉檔工具用）。"""
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "data" / "raw"
        raw.mkdir(parents=True)
        (raw / "a.json").write_text(j([{"text": "原始 JSON"}]), encoding="utf-8")
        (raw / "image.png").write_bytes(b"\x89PNG")
        ok, rejected = scan_files(raw)
        assert [f.name for f in ok] == ["a.json"]
        assert [f.name for f, _ in rejected] == ["image.png"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("✓", name)
