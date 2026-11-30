"""Command interface for :mod:`soh.liu.pikan_final_benchmark_report`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from soh.liu import pikan_final_benchmark_report as _implementation


if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
