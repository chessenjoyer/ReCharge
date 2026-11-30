"""Command interface for :mod:`soh.liu.pikan_author_honest_blends`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from soh.liu import pikan_author_honest_blends as _implementation


if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
