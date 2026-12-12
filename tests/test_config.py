"""設定與參數量測試。不需要 PyTorch：python tests/test_config.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nexux.config import ModelConfig, TrainConfig  # noqa: E402


def test_nexux1_50m_param_count():
    m = ModelConfig(vocab_size=32000, max_seq_len=1024, d_model=512, n_layers=10, n_heads=8,
                    ffn_hidden=1536)
    assert m.param_count() == 50_473_472


def test_50m_yaml_matches():
    try:
        from nexux.config import load_config
        m, t = load_config(str(ROOT / "configs" / "nexux1_50m.yaml"))
    except ImportError:  # 沒裝 pyyaml 時略過
        return
    assert m.param_count() == 50_473_472
    assert t.lr_schedule == "wsd"


def test_bad_schedule_rejected():
    try:
        TrainConfig(lr_schedule="linear")
    except ValueError:
        return
    raise AssertionError("應該拒絕未知的 lr_schedule")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("✓", name)
