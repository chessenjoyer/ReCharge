"""Command interface for :mod:`soh.xjtu.xjtu_baselines`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from soh.xjtu import xjtu_baselines as _implementation


if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
