#!/usr/bin/env python3
"""One-time (or periodic) download from Massive → data/ warehouse. Not used by Streamlit."""
from __future__ import annotations

import sys

from massive_data_engine import download_and_warehouse


def main() -> int:
    try:
        meta = download_and_warehouse()
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    print("Warehouse updated:")
    for key, val in meta.items():
        print(f"  {key}: {val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
