"""pytest 共享配置：让测试能 import app，并保证不碰真实索引文件。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))