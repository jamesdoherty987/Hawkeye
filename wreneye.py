#!/usr/bin/env python3
"""
Wreneye — main entry point.

  python wreneye.py
  python wreneye.py --list
  python -m wreneye
"""

from __future__ import annotations

from wreneye.live import main

if __name__ == "__main__":
    raise SystemExit(main())
