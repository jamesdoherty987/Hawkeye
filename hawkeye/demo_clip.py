"""Bundled offline demo clip (sample stereo pair under samples/demo_goal/)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "samples" / "demo_goal"
DEMO_LEFT = DEMO_DIR / "left.mp4"
DEMO_RIGHT = DEMO_DIR / "right.mp4"
ENTRY = ROOT / "hawkeye.py"


def demo_available() -> bool:
    return DEMO_LEFT.is_file() and DEMO_RIGHT.is_file()


def demo_paths() -> tuple[Path, Path] | None:
    if not demo_available():
        return None
    return DEMO_LEFT, DEMO_RIGHT


def is_demo_session(video_left: str | None, video_right: str | None) -> bool:
    """True when this process was started on the bundled demo pair."""
    if not video_left or not video_right:
        return False
    try:
        return (
            Path(video_left).resolve() == DEMO_LEFT.resolve()
            and Path(video_right).resolve() == DEMO_RIGHT.resolve()
        )
    except OSError:
        return False


def spawn_demo_process() -> None:
    """
    Start a fresh Hawkeye on the bundled demo pair, then let the caller quit.

    Do not use os.execv — Qt/CUDA on Windows leaves a dead shell after replace.
    """
    paths = demo_paths()
    if paths is None:
        raise FileNotFoundError(
            f"Demo clip missing — expected {DEMO_LEFT.name} + {DEMO_RIGHT.name} in {DEMO_DIR}"
        )
    left, right = paths
    cmd = [
        sys.executable,
        str(ENTRY),
        "--video-left",
        str(left),
        "--video-right",
        str(right),
    ]
    print(f"  Starting demo: {left.parent.name}/")
    kwargs: dict = {"cwd": str(ROOT)}
    if sys.platform == "win32":
        # New console so Qt teardown in this process cannot kill the demo
        kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE  # type: ignore[attr-defined]
    subprocess.Popen(cmd, **kwargs)
