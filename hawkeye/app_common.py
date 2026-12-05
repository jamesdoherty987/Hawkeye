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


def open_main_window(
    width: int = 1400,
    height: int = 900,
    *,
    name: str = WINDOW,
    x: int = 80,
    y: int = 60,
) -> None:
    """Create the OpenCV window on-screen (Windows often leaves it off-monitor)."""
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(name, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        pass
    cv2.resizeWindow(name, int(width), int(height))
    cv2.moveWindow(name, int(x), int(y))
    # Force a first paint so the window actually appears
    boot = np.zeros((max(240, height // 3), max(480, width // 2), 3), dtype=np.uint8)
    boot[:] = (32, 32, 32)
    cv2.putText(
        boot, "Hawkeye", (24, 80),
        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (240, 240, 240), 2, cv2.LINE_AA,
    )
    cv2.imshow(name, boot)
    cv2.waitKey(1)
    _raise_window_win32(name)
    try:
        cv2.setWindowProperty(name, cv2.WND_PROP_TOPMOST, 0)
    except cv2.error:
        pass


def _raise_window_win32(title: str) -> None:
    """Bring the OpenCV window to the foreground on Windows if possible."""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, title)
        if not hwnd:
            return
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
    except Exception:
        pass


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
    y_hi = max(float(extend_up), plane.POST_RAY_Y_HI * 0.25, 8.0)
    px = plane._pick_post_x(
        P, bot, top, half, plane.POST_RAY_Y_LO, y_hi, preferred=preferred_post_x,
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
    """Per-cam 2D overlay snap (residual fit after geometry lock)."""
    half = baseline / 2.0
    y_hi = max(float(extend_up), plane.POST_RAY_Y_HI * 0.25, 8.0)
    changed = False
    if side == "L" and len(clicks.far_l) >= 2:
        aff, _m, note, _px = plane.overlay_snap_to_clicks(
            P1, clicks.far_l, +half, plane.POST_RAY_Y_LO, y_hi,
        )
        if aff is None:
            print(f"  Left snap skipped — {note}")
        else:
            snap_l = aff
            changed = True
            print(f"  Left overlay locked  {note}")
    if side == "R" and len(clicks.far_r) >= 2:
        aff, _m, note, _px = plane.overlay_snap_to_clicks(
            P2, clicks.far_r, -half, plane.POST_RAY_Y_LO, y_hi,
        )
        if aff is None:
            print(f"  Right snap skipped — {note}")
        else:
            snap_r = aff
            changed = True
            print(f"  Right overlay locked  {note}")
    return snap_l, snap_r, changed


def lock_align_geometry(
    clicks: plane.ClickState,
    P1: np.ndarray,
    P2: np.ndarray,
    Po1: np.ndarray,
    Po2: np.ndarray,
    baseline: float,
    extend_up: float,
    snap_l: np.ndarray | None,
    snap_r: np.ndarray | None,
) -> tuple[
    float | None,
    np.ndarray | None,
    np.ndarray | None,
    str,
]:
    """
    Both-post Align → measured baseline + light overlay snaps.

    Returns (new_baseline_or_None, snap_l, snap_r, note).
    On stereo failure, keeps config baseline but still builds overlay snaps so
    Align can finish (note starts with "fallback").
    Caller rebuilds camera poses / P from new_baseline when not None.
    """
    if not clicks.both_posts_ready():
        return None, snap_l, snap_r, "need far+near bar/sky marks on both cameras"

    est = plane.estimate_posts_from_clicks(clicks, P1, P2)
    used_fallback = False
    if est is None:
        # Still unlock Align — yellow posts follow clicks; width stays config
        new_baseline = float(baseline)
        note = (
            f"fallback baseline {new_baseline:.3f}m "
            "(stereo post lock failed — check L/R marks match)"
        )
        used_fallback = True
        print(f"  Plane lock soft-fail — {note}")
    else:
        new_baseline, _lx, _rx, note = est

    half = new_baseline / 2.0
    y_hi = max(float(extend_up), plane.POST_RAY_Y_HI * 0.25, 8.0)
    sl, sr = snap_l, snap_r
    if len(clicks.far_l) >= 2:
        aff, _m, snote, _px = plane.overlay_snap_to_clicks(
            Po1, clicks.far_l, +half, plane.POST_RAY_Y_LO, y_hi,
        )
        if aff is not None:
            sl = aff
            print(f"  Left overlay  {snote}")
        elif len(clicks.near_l) >= 2:
            # Far snap failed — try near upright on this cam
            aff, _m, snote, _px = plane.overlay_snap_to_clicks(
                Po1, clicks.near_l, -half, plane.POST_RAY_Y_LO, y_hi,
            )
            if aff is not None:
                sl = aff
                print(f"  Left overlay (near)  {snote}")
    if len(clicks.far_r) >= 2:
        aff, _m, snote, _px = plane.overlay_snap_to_clicks(
            Po2, clicks.far_r, -half, plane.POST_RAY_Y_LO, y_hi,
        )
        if aff is not None:
            sr = aff
            print(f"  Right overlay  {snote}")
        elif len(clicks.near_r) >= 2:
            aff, _m, snote, _px = plane.overlay_snap_to_clicks(
                Po2, clicks.near_r, +half, plane.POST_RAY_Y_LO, y_hi,
            )
            if aff is not None:
                sr = aff
                print(f"  Right overlay (near)  {snote}")

    # If snaps still missing, synthesize identity so Align can complete
    if sl is None:
        sl = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    if sr is None:
        sr = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    if used_fallback:
        print(f"  Plane locked (fallback)  {note}")
    else:
        print(f"  Plane locked from posts  {note}")
    return float(new_baseline), sl, sr, note


def print_mode_banner(mode: str, detail: str = "") -> None:
    line = f"  Mode  {mode}"
    if detail:
        line += f"  ·  {detail}"
    print(line)
