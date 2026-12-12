"""讓 scripts/ 底下的程式可以 import nexux 套件（從專案根目錄執行）。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
