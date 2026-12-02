#!/usr/bin/env python
"""Backward-compatible MPS entry point. Prefer `python run.py --device auto`."""
from __future__ import annotations

import sys

from run import main

if __name__ == "__main__":
    has_device = any(
        arg == "--device" or arg.startswith("--device=") for arg in sys.argv[1:]
    )
    if not has_device:
        sys.argv += ["--device", "mps"]
    has_backend = any(
        arg == "--backend" or arg.startswith("--backend=") for arg in sys.argv[1:]
    )
    if not has_backend:
        sys.argv += ["--backend", "torch"]
    raise SystemExit(main())
