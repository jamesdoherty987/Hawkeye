#!/usr/bin/env python3
"""
Run Hawkeye on the bundled demo stereo clip (samples/demo_goal/).

Same as the offline video command used for a known GOAL event:

  python hawkeye.py --video-left samples/demo_goal/left.mp4 \\
                    --video-right samples/demo_goal/right.mp4

Or from the Start screen: **Demo clip**.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hawkeye.demo_clip import DEMO_DIR, demo_paths
from hawkeye.live import main as hawkeye_main


def main() -> int:
    paths = demo_paths()
    if paths is None:
        print(f"ERROR: demo clip not found in {DEMO_DIR}", file=sys.stderr)
        print("  Expected left.mp4 and right.mp4", file=sys.stderr)
        return 1
    left, right = paths
    print(f"Demo clip: {DEMO_DIR}")
    print(f"  L = {left.name}")
    print(f"  R = {right.name}")
    sys.argv = [
        str(ROOT / "hawkeye.py"),
        "--video-left",
        str(left),
        "--video-right",
        str(right),
    ]
    return int(hawkeye_main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
