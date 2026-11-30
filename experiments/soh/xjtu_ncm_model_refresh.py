"""Command interface for :mod:`soh.yohannes.xjtu_ncm_model_refresh`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from soh.yohannes import xjtu_ncm_model_refresh as _implementation


if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
