"""Entry point for `python3 -m cuda_xray`."""
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
