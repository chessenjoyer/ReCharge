"""Command interface for :mod:`soh.yohannes.xjtu_piekan_article_audit`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from soh.yohannes import xjtu_piekan_article_audit as _implementation


if __name__ == "__main__":
    _implementation.run()
else:
    sys.modules[__name__] = _implementation
