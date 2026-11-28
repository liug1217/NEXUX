import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ownllm.data import load_documents  # noqa: E402
from ownllm.tokenizer import OwnTokenizer  # noqa: E402

SAMPLE_DIR = ROOT / "data" / "raw" / "sample"


@pytest.fixture(scope="session")
def sample_docs():
    docs, _ = load_documents(SAMPLE_DIR)
    return docs


@pytest.fixture(scope="session")
def tok(sample_docs):
    return OwnTokenizer.train(sample_docs, vocab_size=2000, min_frequency=2)
