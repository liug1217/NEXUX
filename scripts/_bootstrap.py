"""讓 scripts/ 下的程式可以 import 專案根目錄的 ownllm 套件。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ownllm.utils import setup_console  # noqa: E402

setup_console()
