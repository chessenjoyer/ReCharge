"""Dispatch the original script paths and import aliases to the installed experiments."""

from importlib import import_module
from pathlib import Path
import sys


def forward(caller, module_name):
    root = str(Path(__file__).resolve().parents[2])
    if not sys.path or sys.path[0] != root:
        sys.path.insert(0, root)
    module = import_module(module_name)
    if caller == "__main__":
        module.main()
    else:
        sys.modules[caller] = module
