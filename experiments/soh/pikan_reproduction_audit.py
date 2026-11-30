"""Command interface for :mod:`soh.liu.pikan_reproduction_audit`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from soh.liu import pikan_reproduction_audit as _implementation


if __name__ == "__main__":
    _implementation.audit()
else:
    sys.modules[__name__] = _implementation
