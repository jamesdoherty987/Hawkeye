"""
Premium broadcast-style HUD for Hawkeye live.

Dark charcoal panels, lime/amber accents, clear hierarchy — easy to scan
on a pitch laptop without covering the ball.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# ── Palette (BGR) ────────────────────────────────────────────────────────────
BG = (16, 18, 22)
BG_SOFT = (28, 30, 36)
LINE = (48, 52, 60)
TEXT = (245, 245, 245)
MUTED = (160, 165, 175)
ACCENT = (90, 200, 255)       # amber/sky — setup & align
PLAY = (110, 230, 150)        # lime — live
REPLAY = (100, 170, 255)      # warm — replay
OK = (90, 210, 130)
WARN = (80, 160, 255)
BAD = (70, 70, 255)
GOAL = (70, 230, 120)
WIDE = (60, 60, 255)


def _fill_round(img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                color: tuple[int, int, int], radius: int = 10, alpha: float = 0.88) -> None:
    """Soft rounded panel (approx with filled rect + corner circles)."""
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return
    overlay = img.copy()
    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(overlay, (cx, cy), r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)


def _text(img: np.ndarray, s: str, org: tuple[int, int], scale: float,
          color: tuple[int, int, int], thick: int = 1) -> None:
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _text_size(s: str, scale: float, thick: int = 1) -> tuple[int, int]:
    (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    return tw, th


def mode_color(mode_name: str) -> tuple[int, int, int]:
    return {
        "HELP": ACCENT,
        "ALIGN": ACCENT,
        "PLAY": PLAY,
        "WATCH": PLAY,
        "CHECK": WARN,
        "REC": BAD,
        "RESULT": GOAL,
        "REPLAY": REPLAY,
    }.get(mode_name, TEXT)


def draw_top_bar(
    img: np.ndarray,
    mode_name: str,
    fps: float,
    subtitle: str = "",
) -> int:
    """Brand strip across the top. Returns bar height."""
    h, w = img.shape[:2]
    bar_h = 44
    _fill_round(img, 8, 8, w - 8, 8 + bar_h, BG, radius=12, alpha=0.82)
    cv2.rectangle(img, (8, 8), (w - 8, 8 + bar_h), LINE, 1, cv2.LINE_AA)

    _text(img, "HAWKEYE", (22, 38), 0.72, TEXT, 2)
    brand_w, _ = _text_size("HAWKEYE", 0.72, 2)

    col = mode_color(mode_name)
    chip = mode_name
    cw, ch = _text_size(chip, 0.48, 1)
    cx0 = 22 + brand_w + 18
    cy0 = 16
    _fill_round(img, cx0, cy0, cx0 + cw + 18, cy0 + ch + 12, BG_SOFT, 8, 0.95)
    cv2.rectangle(img, (cx0, cy0), (cx0 + cw + 18, cy0 + ch + 12), col, 1, cv2.LINE_AA)
    _text(img, chip, (cx0 + 9, cy0 + ch + 6), 0.48, col, 1)

    right = f"{fps:.0f} fps"
    rw, _ = _text_size(right, 0.48, 1)
    _text(img, right, (w - 22 - rw, 38), 0.48, MUTED, 1)

    if subtitle:
        _text(img, subtitle, (cx0 + cw + 32, 38), 0.42, MUTED, 1)
    return bar_h + 12


def draw_bottom_dock(
    img: np.ndarray,
    primary: str,
    keys: list[str],
    accent: tuple[int, int, int] | None = None,
) -> int:
    """Bottom instruction dock — one primary line + key chips. Returns dock height."""
    h, w = img.shape[:2]
    dock_h = 64 if keys else 48
    y1 = h - dock_h - 8
    _fill_round(img, 8, y1, w - 8, h - 8, BG, 12, 0.88)
    border = accent or LINE
    cv2.rectangle(img, (8, y1), (w - 8, h - 8), border, 1, cv2.LINE_AA)

    _text(img, primary, (22, y1 + 28), 0.55, TEXT if accent is None else accent, 1)

    x = 22
    y = y1 + 48
    for chip in keys:
        tw, th = _text_size(chip, 0.38, 1)
        _fill_round(img, x, y - th - 4, x + tw + 14, y + 4, BG_SOFT, 6, 0.95)
        cv2.rectangle(img, (x, y - th - 4), (x + tw + 14, y + 4), LINE, 1, cv2.LINE_AA)
        _text(img, chip, (x + 7, y), 0.38, MUTED, 1)
        x += tw + 22
        if x > w - 80:
            break
    return dock_h + 16


@dataclass(frozen=True)
class CalibStep:
    """One guided click in the Align wizard."""

    index: int          # 0..3, or 4 when done
    side: str           # "L" | "R" | ""
    point: str          # "BOTTOM" | "TOP" | ""
    title: str
    detail: str
    done: bool


def get_calib_step(
    far_l: int,
    far_r: int,
    snap_l: bool,
    snap_r: bool,
) -> CalibStep:
    """Next action for guided calibration (4 clicks total)."""
    if far_l < 1:
        return CalibStep(
            0, "L", "BOTTOM",
            "Click BOTTOM of the FAR post",
            "Use the LEFT image only  ·  the post across the goal from this camera",
            False,
        )
    if far_l < 2:
        return CalibStep(
            1, "L", "TOP",
            "Click TOP of the same post",
            "LEFT image  ·  higher up the same far post",
            False,
        )
    if far_r < 1:
        return CalibStep(
            2, "R", "BOTTOM",
            "Click BOTTOM of the FAR post",
            "Use the RIGHT image only  ·  the post across the goal from this camera",
            False,
        )
    if far_r < 2:
        return CalibStep(
            3, "R", "TOP",
            "Click TOP of the same post",
            "RIGHT image  ·  higher up the same far post",
            False,
        )
    if snap_l and snap_r:
        return CalibStep(
            4, "", "",
            "Calibration locked",
            "Overlay matches both cameras  ·  press Enter to Play  (auto-saved)",
            True,
        )
    return CalibStep(
        3, "R", "TOP",
        "Almost there — finish the last click",
        "Need TOP on the RIGHT image",
        False,
    )


def draw_align_progress(
    img: np.ndarray,
    far_l: int,
    far_r: int,
    snap_l: bool,
    snap_r: bool,
) -> None:
    """Four-step calibrate wizard — current step is emphasized."""
    h, w = img.shape[:2]
    step = get_calib_step(far_l, far_r, snap_l, snap_r)
    labels = ["1 · L bottom", "2 · L top", "3 · R bottom", "4 · R top"]
    done_flags = [
        far_l >= 1,
        far_l >= 2 or snap_l,
        far_r >= 1,
        far_r >= 2 or snap_r,
    ]
    n = 4
    total_w = min(640, w - 48)
    x0 = (w - total_w) // 2
    y = 28
    gap = total_w // n

    # Soft backdrop so steps read on busy sky
    _fill_round(img, x0 - 12, y - 18, x0 + total_w + 12, y + 36, BG, 12, 0.55)

    for i, label in enumerate(labels):
        cx = x0 + i * gap + gap // 2
        done = done_flags[i]
        current = (i == step.index) and not step.done
        if done:
            col = OK
        elif current:
            col = ACCENT
        else:
            col = MUTED
        radius = 11 if current else 8
        cv2.circle(img, (cx, y), radius, col if done or current else LINE, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, y), radius, col, 2, cv2.LINE_AA)
        if current:
            cv2.circle(img, (cx, y), radius + 5, col, 1, cv2.LINE_AA)
        if i < n - 1:
            x1 = cx + radius + 2
            x2 = x0 + (i + 1) * gap + gap // 2 - 10
            link = OK if done and done_flags[i + 1] else LINE
            cv2.line(img, (x1, y), (x2, y), link, 2, cv2.LINE_AA)
        tw, _ = _text_size(label, 0.38, 1)
        _text(img, label, (cx - tw // 2, y + 24), 0.38, col, 1)


def draw_calib_coach(
    img_l: np.ndarray,
    img_r: np.ndarray,
    step: CalibStep,
    now: float,
    toast: str = "",
) -> None:
    """
    Guided Align overlays:
      • Dim the inactive camera
      • Thick border on the active camera
      • Large prompt card: what to click
      • Soft target hint (bottom vs top of frame)
    """
    pulse = 0.55 + 0.45 * abs((now * 2.0) % 2.0 - 1.0)

    def _dim(img: np.ndarray, amount: float = 0.48) -> None:
        overlay = np.zeros_like(img)
        cv2.addWeighted(overlay, amount, img, 1.0 - amount, 0, img)

    def _active_border(img: np.ndarray, color: tuple[int, int, int]) -> None:
        h, w = img.shape[:2]
        cv2.rectangle(img, (3, 3), (w - 4, h - 4), color, 5, cv2.LINE_AA)
        cv2.rectangle(img, (8, 8), (w - 9, h - 9), color, 1, cv2.LINE_AA)

    def _prompt(img: np.ndarray, side_label: str) -> None:
        h, w = img.shape[:2]
        lines = [
            f"{side_label}  ·  step {step.index + 1}/4",
            step.title,
            step.detail,
        ]
        scales = (0.45, 0.70, 0.40)
        thicks = (1, 2, 1)
        colors = (MUTED, TEXT, ACCENT)
        pad_x, pad_y = 18, 14
        widths, heights = [], []
        for line, sc, th in zip(lines, scales, thicks):
            tw, thh = _text_size(line, sc, th)
            widths.append(tw)
            heights.append(thh)
        box_w = min(w - 24, max(widths) + pad_x * 2)
        box_h = sum(heights) + pad_y * 2 + 16
        x0 = (w - box_w) // 2
        y0 = 56
        _fill_round(img, x0, y0, x0 + box_w, y0 + box_h, BG, 14, 0.88)
        border = tuple(int(c * pulse + 40 * (1 - pulse)) for c in ACCENT)
        cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), border, 2, cv2.LINE_AA)
        y = y0 + pad_y + heights[0]
        for line, sc, th, col, hh in zip(lines, scales, thicks, colors, heights):
            tw, _ = _text_size(line, sc, th)
            _text(img, line, (x0 + (box_w - tw) // 2, y), sc, col, th)
            y += hh + 8

        # Soft target ring: bottom third for BOTTOM, upper third for TOP
        if step.point == "BOTTOM":
            ty = int(h * 0.72)
        elif step.point == "TOP":
            ty = int(h * 0.28)
        else:
            return
        tx = w // 2
        r = int(28 + 8 * pulse)
        cv2.circle(img, (tx, ty), r, ACCENT, 2, cv2.LINE_AA)
        cv2.circle(img, (tx, ty), 4, ACCENT, -1, cv2.LINE_AA)
        tip = f"aim here ≈ {step.point.lower()} of far post"
        tw, _ = _text_size(tip, 0.40, 1)
        _fill_round(img, tx - tw // 2 - 10, ty + r + 6, tx + tw // 2 + 10, ty + r + 28, BG, 8, 0.75)
        _text(img, tip, (tx - tw // 2, ty + r + 22), 0.40, ACCENT, 1)

    def _ready(img: np.ndarray) -> None:
        h, w = img.shape[:2]
        _active_border(img, OK)
        msg = "LOCKED"
        tw, th = _text_size(msg, 0.7, 2)
        x0 = (w - tw) // 2 - 16
        y0 = 58
        _fill_round(img, x0, y0, x0 + tw + 32, y0 + th + 20, BG, 12, 0.8)
        cv2.rectangle(img, (x0, y0), (x0 + tw + 32, y0 + th + 20), OK, 2, cv2.LINE_AA)
        _text(img, msg, (x0 + 16, y0 + th + 10), 0.7, OK, 2)

    if step.done:
        _ready(img_l)
        _ready(img_r)
    elif step.side == "L":
        _dim(img_r, 0.52)
        _active_border(img_l, ACCENT)
        _prompt(img_l, "LEFT CAMERA")
    elif step.side == "R":
        _dim(img_l, 0.52)
        _active_border(img_r, ACCENT)
        _prompt(img_r, "RIGHT CAMERA")

    if toast:
        # Toast on both for visibility
        for img in (img_l, img_r):
            h, w = img.shape[:2]
            tw, th = _text_size(toast, 0.50, 1)
            x0 = (w - tw) // 2 - 14
            y0 = h - 56
            _fill_round(img, x0, y0, x0 + tw + 28, y0 + th + 18, BG, 10, 0.9)
            cv2.rectangle(img, (x0, y0), (x0 + tw + 28, y0 + th + 18), WARN, 1, cv2.LINE_AA)
            _text(img, toast, (x0 + 14, y0 + th + 8), 0.50, WARN, 1)


def draw_call_banner(
    img: np.ndarray,
    call: str,
    banner: str,
    color: tuple[int, int, int],
) -> None:
    if not banner:
        return
    h, w = img.shape[:2]
    label = banner.upper()
    tw, th = _text_size(label, 1.1, 3)
    pw, ph = tw + 48, th + 28
    x0 = (w - pw) // 2
    y0 = 70
    _fill_round(img, x0, y0, x0 + pw, y0 + ph, BG, 14, 0.78)
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), color, 3, cv2.LINE_AA)
    _text(img, label, (x0 + 24, y0 + ph - 14), 1.1, color, 3)


def draw_rec_chip(img: np.ndarray, frames: int, now: float) -> None:
    """Top-right recording indicator."""
    h, w = img.shape[:2]
    pulse = 0.5 + 0.5 * abs((now * 2.4) % 2.0 - 1.0)
    label = f"REC  {frames}"
    tw, th = _text_size(label, 0.55, 2)
    x1, y1 = w - tw - 36, 58
    x2, y2 = w - 14, 58 + th + 18
    _fill_round(img, x1, y1, x2, y2, BG, 10, 0.85)
    cv2.rectangle(img, (x1, y1), (x2, y2), BAD, 2, cv2.LINE_AA)
    r = 6
    cv2.circle(img, (x1 + 14, (y1 + y2) // 2), r, BAD, -1, cv2.LINE_AA)
    cv2.circle(img, (x1 + 14, (y1 + y2) // 2), r + 2, tuple(int(c * pulse) for c in BAD), 1, cv2.LINE_AA)
    _text(img, label, (x1 + 26, y2 - 10), 0.55, TEXT, 2)


def draw_processing_strip(img: np.ndarray, now: float, busy: bool = True) -> None:
    """Subtle bottom-of-pair processing bar (non-blocking)."""
    h, w = img.shape[:2]
    y1 = h - 28
    _fill_round(img, 12, y1, w - 12, h - 8, BG, 8, 0.75)
    msg = "Processing event…" if busy else "Worker busy — wait"
    col = WARN if busy else MUTED
    _text(img, msg, (24, h - 14), 0.42, col, 1)
    # Simple moving tick
    span = max(40, w - 200)
    t = int((now * 180) % span)
    cv2.rectangle(img, (160 + t, y1 + 8), (160 + t + 36, h - 12), col, -1)


def draw_help_card(
    img: np.ndarray,
    checklist: list[tuple[str, bool]],
    aligned: bool,
) -> None:
    """Centered setup card — checklist first, then short how-to."""
    h, w = img.shape[:2]
    panel_w = min(560, max(400, int(w * 0.42)))
    panel_h = min(h - 40, 560)
    x0 = (w - panel_w) // 2
    y0 = max(20, (h - panel_h) // 2)

    # Dim the scene behind the card
    dim = img.copy()
    cv2.rectangle(dim, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(dim, 0.35, img, 0.65, 0, img)

    _fill_round(img, x0, y0, x0 + panel_w, y0 + panel_h, BG, 16, 0.94)
    cv2.rectangle(img, (x0, y0), (x0 + panel_w, y0 + panel_h), ACCENT, 2, cv2.LINE_AA)

    y = y0 + 36
    _text(img, "HAWKEYE", (x0 + 28, y), 0.85, TEXT, 2)
    y += 26
    _text(img, "Stereo goal line  ·  setup & controls", (x0 + 28, y), 0.42, MUTED, 1)
    y += 28
    cv2.line(img, (x0 + 28, y), (x0 + panel_w - 28, y), LINE, 1, cv2.LINE_AA)
    y += 28

    _text(img, "CHECKLIST", (x0 + 28, y), 0.48, ACCENT, 1)
    y += 24
    for label, ok in checklist:
        mark = "OK" if ok else "--"
        col = OK if ok else MUTED
        _text(img, f"  {mark}   {label}", (x0 + 24, y), 0.44, col, 1)
        y += 22

    y += 10
    cv2.line(img, (x0 + 28, y), (x0 + panel_w - 28, y), LINE, 1, cv2.LINE_AA)
    y += 26

    _text(img, "CALIBRATE  (guided)", (x0 + 28, y), 0.48, ACCENT, 1)
    y += 22
    for line in (
        "1. Follow glowing cam — 4 clicks (BOT→TOP)",
        "2. Enter Play — listens for motion",
        "3. Auto REC → GOAL/WIDE · Space = replay",
    ):
        _text(img, line, (x0 + 28, y), 0.40, TEXT, 1)
        y += 20

    y += 12
    _text(img, "KEYS", (x0 + 28, y), 0.48, ACCENT, 1)
    y += 22
    for line in (
        "H help   A align   I replay   B ball   E AE",
        "O rotate   R reset   D dbg   Q quit",
        "Replay scrub:  left/right arrows or A/D",
    ):
        _text(img, line, (x0 + 28, y), 0.40, MUTED, 1)
        y += 20

    y = y0 + panel_h - 36
    cta = "Enter  —  continue to Align" if not aligned else "Enter  —  go to Play"
    tw, th = _text_size(cta, 0.48, 1)
    cx = x0 + (panel_w - tw) // 2
    _fill_round(img, cx - 16, y - th - 8, cx + tw + 16, y + 8, BG_SOFT, 10, 0.98)
    cv2.rectangle(img, (cx - 16, y - th - 8), (cx + tw + 16, y + 8), PLAY if aligned else ACCENT, 1, cv2.LINE_AA)
    _text(img, cta, (cx, y), 0.48, PLAY if aligned else ACCENT, 1)


def compose_chrome(
    pair: np.ndarray,
    mode_name: str,
    fps: float,
    primary: str,
    keys: list[str],
    accent: tuple[int, int, int] | None,
    *,
    align_progress: tuple[int, int, bool, bool] | None = None,
    call_banner: tuple[str, str, tuple[int, int, int]] | None = None,
    help_checklist: list[tuple[str, bool]] | None = None,
    help_aligned: bool = False,
    subtitle: str = "",
    rec_frames: int | None = None,
    processing: bool = False,
    processing_busy: bool = True,
    now: float = 0.0,
) -> tuple[np.ndarray, int, int]:
    """
    Stack top bar + camera pair + bottom dock.
    Returns (frame, pair_y0, pair_h) for click mapping into the pair only.
    """
    ph, pw = pair.shape[:2]
    top_h = 56
    bot_h = 72
    out = np.zeros((top_h + ph + bot_h, pw, 3), dtype=pair.dtype)
    out[:top_h] = BG
    out[top_h:top_h + ph] = pair
    out[top_h + ph:] = BG

    draw_top_bar(out, mode_name, fps, subtitle=subtitle)

    region = out[top_h:top_h + ph]
    if align_progress is not None and mode_name == "ALIGN":
        draw_align_progress(region, *align_progress)

    if call_banner is not None and call_banner[1]:
        draw_call_banner(region, call_banner[0], call_banner[1], call_banner[2])

    if rec_frames is not None:
        draw_rec_chip(region, rec_frames, now)

    if processing:
        draw_processing_strip(region, now, busy=processing_busy)

    y1 = top_h + ph + 4
    _fill_round(out, 8, y1, pw - 8, top_h + ph + bot_h - 4, BG_SOFT, 12, 0.98)
    border = accent or LINE
    cv2.rectangle(out, (8, y1), (pw - 8, top_h + ph + bot_h - 4), border, 1, cv2.LINE_AA)
    _text(out, primary, (22, y1 + 26), 0.55, TEXT if accent is None else accent, 1)
    x = 22
    y = y1 + 52
    for chip in keys:
        tw, th = _text_size(chip, 0.38, 1)
        _fill_round(out, x, y - th - 4, x + tw + 14, y + 4, BG, 6, 0.95)
        cv2.rectangle(out, (x, y - th - 4), (x + tw + 14, y + 4), LINE, 1, cv2.LINE_AA)
        _text(out, chip, (x + 7, y), 0.38, MUTED, 1)
        x += tw + 22
        if x > pw - 80:
            break

    if help_checklist is not None:
        draw_help_card(out, help_checklist, help_aligned)

    return out, top_h, ph


def dock_for_mode(
    mode_name: str,
    *,
    aligned: bool,
    far_l: int,
    far_r: int,
    ball_status: str,
    ae_on: bool,
    replay_idx: int,
    replay_n: int,
    event: str,
    snap_l: bool = False,
    snap_r: bool = False,
    play_phase: str = "WATCH",
    rec_frames: int = 0,
    processing: bool = False,
) -> tuple[str, list[str], tuple[int, int, int] | None]:
    """Return (primary hint, key chips, accent)."""
    if mode_name == "HELP":
        return (
            "Welcome — review the checklist, then press Enter",
            ["Enter continue", "H close", "Q quit"],
            ACCENT,
        )
    if mode_name == "ALIGN":
        step = get_calib_step(far_l, far_r, snap_l, snap_r)
        if step.done or aligned:
            return (
                "Calibration locked — press Enter to Play",
                ["Enter play", "Z undo", "C restart", "H help"],
                PLAY,
            )
        return (
            f"Step {step.index + 1}/4  ·  {step.title}",
            ["Click glowing camera", "Z undo", "C restart", "H help"],
            ACCENT,
        )
    if mode_name == "RESULT":
        return (
            f"Call: {(event or '—').upper()}   ·   Space/I = replay",
            ["Space replay", "Enter watch", "A align", "H help"],
            GOAL if (event or "").lower() == "goal" else (WIDE if (event or "").lower() == "wide" else WARN),
        )
    if mode_name == "REPLAY":
        return (
            f"Replay  {replay_idx + 1}/{max(replay_n, 1)}   {(event or '—').upper()}",
            ["Space pause", "←/→ scrub", "Enter watch", "H help"],
            REPLAY,
        )
    # PLAY / event phases
    if processing:
        return (
            "Deciding GOAL / WIDE in background — still watching",
            ["A align", "E AE", "H help"],
            WARN,
        )
    if play_phase == "REC":
        return (
            f"Recording event  ·  {rec_frames} frames",
            ["auto-stop when ball leaves", "A align", "H help"],
            BAD,
        )
    if play_phase == "CHECK":
        return (
            "Motion seen — confirming ball…",
            ["A align", "E AE", "H help"],
            WARN,
        )
    ae = "AE on" if ae_on else "AE off"
    return (
        f"Listening for motion  ·  {ae}  ·  {ball_status}",
        ["A align", "E AE", "H help", "Q quit"],
        PLAY,
    )
