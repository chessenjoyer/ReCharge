"""Compatibility entry point for `python -m benchmarks.check_release`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_release import *


if __name__ == "__main__":
    main()
