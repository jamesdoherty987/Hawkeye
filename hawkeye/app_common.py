"""
Shared app helpers used by local live and laptop --from-pi.

Keeps Align click/snap logic in one place so both modes behave the same.
"""

from __future__ import annotations

from enum import Enum, auto

import cv2
import numpy as np

from hawkeye import stereo_plane_calib as plane

WINDOW = "Hawkeye"


class Mode(Enum):
    START = auto()
    HELP = auto()
    ALIGN = auto()
    PLAY = auto()
    RESULT = auto()
    REPLAY = auto()


def window_client_size(name: str = WINDOW) -> tuple[int, int] | None:
    try:
        rect = cv2.getWindowImageRect(name)
        if rect is not None and len(rect) >= 4 and int(rect[2]) > 16 and int(rect[3]) > 16:
            return int(rect[2]), int(rect[3])
    except cv2.error:
        pass
    return None


def click_to_panel(
    mx: int,
    my: int,
    layout: dict,
    view_l: np.ndarray,
    view_r: np.ndarray,
) -> tuple[str, tuple[int, int]] | None:
    nw, nh = layout["nw"], layout["nh"]
    if nw <= 0 or nh <= 0:
        return None
    x0, y0 = layout["x0"], layout["y0"]
    if not (x0 <= mx < x0 + nw and y0 <= my < y0 + nh):
        return None
    sx = (mx - x0) * layout["src_w"] / nw
    sy = (my - y0) * layout["src_h"] / nh
    pair_y0 = layout.get("pair_y0", 0)
    pair_h = layout["pair_h"]
    split_x = layout["split_x"]
    if not (pair_y0 <= sy < pair_y0 + pair_h):
        return None
    sy_pair = sy - pair_y0
    if sx < split_x and split_x > 0:
        x = max(0, min(view_l.shape[1] - 1, int(sx * view_l.shape[1] / split_x)))
        y = max(0, min(view_l.shape[0] - 1, int(sy_pair * view_l.shape[0] / pair_h)))
        return "L", (x, y)
    if layout["src_w"] > split_x:
        lx = sx - split_x
        rw = layout["src_w"] - split_x
        x = max(0, min(view_r.shape[1] - 1, int(lx * view_r.shape[1] / rw)))
        y = max(0, min(view_r.shape[0] - 1, int(sy_pair * view_r.shape[0] / pair_h)))
        return "R", (x, y)
    return None


def nudge_click_pts(
    pts: list[tuple[int, int]],
    dx: float,
    dy: float,
) -> list[tuple[int, int]]:
    """Shift stored Align clicks with an overlay drag."""
    if not pts or (abs(dx) < 1e-6 and abs(dy) < 1e-6):
        return pts
    return [
        (int(round(p[0] + dx)), int(round(p[1] + dy)))
        for p in pts
    ]


def pin_from_clicks(
    P: np.ndarray,
    pts: list[tuple[int, int]],
    baseline: float,
    extend_up: float,
    preferred_post_x: float,
) -> tuple[
    tuple[tuple[float, float], tuple[float, float]] | None,
    float | None,
]:
    """BOT/TOP click segment + which upright (±half) to draw through it."""
    ordered = plane._ordered_bot_top(pts)
    if ordered is None:
        return None, None
    bot, top = ordered
    half = baseline / 2.0
    px = plane._pick_post_x(
        P, bot, top, half, 0.0, extend_up, preferred=preferred_post_x,
    )
    return ((float(bot[0]), float(bot[1])), (float(top[0]), float(top[1]))), px


def try_snap(
    side: str,
    clicks: plane.ClickState,
    P1: np.ndarray,
    P2: np.ndarray,
    baseline: float,
    extend_up: float,
    snap_l: np.ndarray | None,
    snap_r: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    half = baseline / 2.0
    changed = False
    if side == "L" and len(clicks.far_l) >= 2:
        aff, _m, note, _px = plane.overlay_snap_to_clicks(
            P1, clicks.far_l, +half, 0.0, extend_up,
        )
        if aff is None:
            print(f"  Left snap skipped — {note}")
        else:
            snap_l = aff
            changed = True
            print(f"  Left overlay locked  {note}")
    if side == "R" and len(clicks.far_r) >= 2:
        aff, _m, note, _px = plane.overlay_snap_to_clicks(
            P2, clicks.far_r, -half, 0.0, extend_up,
        )
        if aff is None:
            print(f"  Right snap skipped — {note}")
        else:
            snap_r = aff
            changed = True
            print(f"  Right overlay locked  {note}")
    return snap_l, snap_r, changed


def print_mode_banner(mode: str, detail: str = "") -> None:
    line = f"  Mode  {mode}"
    if detail:
        line += f"  ·  {detail}"
    print(line)
