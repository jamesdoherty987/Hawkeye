"""
Polished Hawkeye UI — start screen + live chrome.

Clean dark surfaces, soft accent, clear hierarchy. Designed for a
laptop pitch session: readable at a glance, minimal clutter on the ball.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# ── Palette (BGR) ────────────────────────────────────────────────────────────
BG = (18, 18, 20)
BG_ELEV = (28, 28, 32)
BG_SOFT = (36, 36, 42)
LINE = (52, 54, 60)
LINE_SOFT = (42, 44, 50)
TEXT = (242, 242, 245)
MUTED = (150, 154, 162)
FAINT = (100, 104, 112)
ACCENT = (210, 170, 70)       # soft steel-blue — brand / setup
PLAY = (130, 210, 140)        # mint — live
REPLAY = (200, 160, 90)       # cool — replay
OK = (120, 200, 140)
WARN = (80, 170, 240)
BAD = (70, 70, 240)
GOAL = (90, 220, 130)
WIDE = (70, 70, 240)


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _fill_round(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    radius: int = 10,
    alpha: float = 0.92,
) -> None:
    """Alpha panel — blends only the ROI (full-frame copy was a major FPS hit)."""
    h, w = img.shape[:2]
    x1, y1 = _clamp(x1, 0, w - 1), _clamp(y1, 0, h - 1)
    x2, y2 = _clamp(x2, 0, w - 1), _clamp(y2, 0, h - 1)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2 + 1, x1:x2 + 1]
    overlay = roi.copy()
    rh, rw = overlay.shape[:2]
    r = max(1, min(radius, rw // 2, rh // 2))
    # Local coords inside ROI
    cv2.rectangle(overlay, (r, 0), (rw - 1 - r, rh - 1), color, -1)
    cv2.rectangle(overlay, (0, r), (rw - 1, rh - 1 - r), color, -1)
    for cx, cy in ((r, r), (rw - 1 - r, r), (r, rh - 1 - r), (rw - 1 - r, rh - 1 - r)):
        cv2.circle(overlay, (cx, cy), r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


# OpenCV Hershey fonts are ASCII-only — Unicode shows up as "???"
_ASCII_MAP = str.maketrans({
    "\u2014": "-",   # —
    "\u2013": "-",   # –
    "\u00b7": "-",   # ·
    "\u2022": "-",   # •
    "\u2026": "...", # …
    "\u2192": "->",  # →
    "\u2190": "<-",  # ←
    "\u2713": "OK",  # ✓
    "\u2717": "X",   # ✗
    "\u2605": "*",   # ★
    "\u25c6": "*",   # ◆
    "\u201c": '"',   # “
    "\u201d": '"',   # ”
    "\u2018": "'",   # ‘
    "\u2019": "'",   # ’
    "\u2248": "~",   # ≈
})


def _ascii(s: str) -> str:
    t = str(s).translate(_ASCII_MAP)
    return t.encode("ascii", "replace").decode("ascii")


def _text(
    img: np.ndarray,
    s: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
    thick: int = 1,
) -> None:
    cv2.putText(
        img, _ascii(s), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA,
    )


def _text_size(s: str, scale: float, thick: int = 1) -> tuple[int, int]:
    (tw, th), _ = cv2.getTextSize(
        _ascii(s), cv2.FONT_HERSHEY_SIMPLEX, scale, thick,
    )
    return tw, th


def paint_ball_det(
    img: np.ndarray,
    det,
    color: tuple[int, int, int] = (0, 255, 255),
) -> None:
    """Draw YOLO ball box + centre from (cx, cy, conf, xyxy)."""
    if det is None or img is None:
        return
    try:
        x1, y1, x2, y2 = map(int, det[3])
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.circle(img, (int(det[0]), int(det[1])), 5, color, -1)
        conf = float(det[2])
        _text(img, f"ball {conf:.2f}", (x1, max(18, y1 - 6)), 0.45, color, 1)
    except (TypeError, ValueError, IndexError):
        return


def _chip(
    img: np.ndarray,
    x: int,
    y: int,
    label: str,
    *,
    fg: tuple[int, int, int] = TEXT,
    border: tuple[int, int, int] = LINE,
    fill: tuple[int, int, int] = BG_SOFT,
    scale: float = 0.40,
) -> int:
    """Draw a compact status chip; returns right edge x."""
    tw, th = _text_size(label, scale, 1)
    pad_x, pad_y = 10, 6
    x2, y2 = x + tw + pad_x * 2, y + th + pad_y * 2
    _fill_round(img, x, y, x2, y2, fill, 8, 0.96)
    cv2.rectangle(img, (x, y), (x2, y2), border, 1, cv2.LINE_AA)
    _text(img, label, (x + pad_x, y + th + pad_y - 1), scale, fg, 1)
    return x2


def mode_color(mode_name: str) -> tuple[int, int, int]:
    return {
        "START": ACCENT,
        "HELP": ACCENT,
        "ALIGN": ACCENT,
        "PLAY": PLAY,
        "WATCH": PLAY,
        "CHECK": WARN,
        "REC": BAD,
        "RESULT": GOAL,
        "REPLAY": REPLAY,
    }.get(mode_name, TEXT)


# ── Start screen ─────────────────────────────────────────────────────────────

@dataclass
class StartInfo:
    source_l: str
    source_r: str
    model_name: str
    plane_ready: bool
    video_mode: bool
    ae_on: bool
    imgsz: int
    goal_txt: str = ""
    mode_label: str = ""   # overrides MODE row when set (e.g. "From Pi")
    hint: str = ""         # overrides bottom hint when set
    # Rig / geometry (shown so setup is obvious before Enter)
    baseline_m: float | None = None
    behind_m: float | None = None
    h_angle_deg: float | None = None
    v_angle_deg: float | None = None
    rotate_deg: int | None = None
    gaa_mode: bool = False


@dataclass
class AlignContext:
    """Numbers shown during Align so the operator trusts the geometry."""

    baseline_m: float
    behind_m: float
    h_left_deg: float
    h_right_deg: float
    v_angle_deg: float
    rotate_deg: int = 90
    goal_txt: str = ""
    gaa_mode: bool = False


@dataclass(frozen=True)
class CallCopy:
    """Plain-language decision text for operators (not engineers)."""

    title: str
    meaning: str
    next_step: str
    color: tuple[int, int, int]
    short: str = ""  # compact dock / chip label


def explain_call(
    banner: str | None,
    *,
    call_value: str | None = None,
    tech_note: str = "",
) -> CallCopy:
    """
    Turn GOAL / WIDE / NO 3D / … into a headline + what it means + what to do.

    Prefer the decide `banner` string; `call_value` is a fallback (e.g. event_call.value).
    """
    raw = (banner or call_value or "").strip().upper().replace("_", " ")
    note = (tech_note or "").strip()

    if raw in ("GOAL",):
        return CallCopy(
            title="GOAL",
            meaning="Ball crossed the goal plane between the posts.",
            next_step="Call stands. Press Enter to close, or I to watch again.",
            color=GOAL,
            short="GOAL",
        )
    if raw in ("WIDE",):
        return CallCopy(
            title="WIDE",
            meaning="Ball crossed the goal plane outside the posts.",
            next_step="Missed left or right of the uprights. Enter closes Call.",
            color=WIDE,
            short="WIDE",
        )
    if raw in ("ON POST", "POST"):
        return CallCopy(
            title="ON POST",
            meaning="Ball path skimmed a post at the goal plane.",
            next_step="Borderline hit. Enter closes Call, I replays.",
            color=ACCENT,
            short="ON POST",
        )
    if raw in ("TOO SHORT", "SHORT"):
        return CallCopy(
            title="TOO SHORT",
            meaning="The clip was too brief to make a fair call.",
            next_step="Wait for a longer shot, or arm detect again with D.",
            color=WARN,
            short="TOO SHORT",
        )
    if raw in ("NO 3D", "NO DEPTH", "NODEPTH"):
        return CallCopy(
            title="NO DEPTH",
            meaning=(
                "Ball was never locked in BOTH cameras at once, "
                "so depth could not be measured. This is not a stereo crash."
            ),
            next_step=(
                "Press A to re-line posts if yellow looks off. "
                "Check lighting and that the ball is visible left+right."
            ),
            color=WARN,
            short="NO DEPTH",
        )
    if raw in ("NO CROSS", "NO_CROSS", "NONE"):
        return CallCopy(
            title="NO CROSS",
            meaning=(
                "Ball was tracked in 3D but never crossed the goal plane "
                "(stayed short or stayed field-side)."
            ),
            next_step="Not a goal/wide. Enter closes Call, I replays the clip.",
            color=WARN,
            short="NO CROSS",
        )

    # Unknown / custom banner — still explain something useful
    title = raw or "NO CALL"
    meaning = note or "Hawkeye could not classify this clip."
    return CallCopy(
        title=title,
        meaning=meaning,
        next_step="Enter closes Call. Press A to re-Align if posts look off.",
        color=WARN,
        short=title[:16] or "NO CALL",
    )


def call_popup_lines(copy: CallCopy, *, eta_s: float | None = None) -> list[str]:
    """Extra lines under the decision title for draw_decision_popup."""
    lines = [copy.meaning, copy.next_step]
    if eta_s is not None and eta_s > 0:
        lines.append(f"Closes automatically in {eta_s:.1f}s")
    return lines


def draw_start_screen(
    width: int,
    height: int,
    info: StartInfo,
    now: float,
) -> np.ndarray:
    """Full-window start page: what to do next + rig numbers at a glance."""
    w = max(1100, int(width))
    h = max(720, int(height))
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = BG

    for y in range(h):
        t = y / max(h - 1, 1)
        tone = int(16 + 12 * (1.0 - abs(t - 0.28) * 1.2))
        img[y, :] = (tone, tone, min(tone + 5, 34))

    pulse = 0.55 + 0.45 * abs((now * 0.7) % 2.0 - 1.0)
    accent_soft = tuple(int(c * (0.30 + 0.22 * pulse)) for c in ACCENT)
    cv2.line(img, (0, int(h * 0.18)), (w, int(h * 0.06)), accent_soft, 2, cv2.LINE_AA)

    # Brand
    brand = "HAWKEYE"
    bw, _ = _text_size(brand, 1.55, 3)
    _text(img, brand, ((w - bw) // 2, int(h * 0.11)), 1.55, TEXT, 3)
    tag = "Goal-line stereo  -  Align posts, then watch for the ball"
    tw, _ = _text_size(tag, 0.48, 1)
    _text(img, tag, ((w - tw) // 2, int(h * 0.11) + 32), 0.48, MUTED, 1)

    # Two-column layout: checklist | rig numbers
    gap = 20
    col_w = min(460, (w - 80 - gap) // 2)
    left_x = (w - (col_w * 2 + gap)) // 2
    right_x = left_x + col_w + gap
    top_y = int(h * 0.18)

    # Left: what happens next
    mode_txt = info.mode_label or ("Offline video" if info.video_mode else "Live cameras")
    next_title = "READY TO WATCH" if info.plane_ready else "NEXT: LINE UP THE POSTS"
    next_body = (
        [
            "1. Enter = live dual camera view",
            "2. D = start watching for shots (detect)",
            "3. A = re-line posts if yellow looks off",
            "4. Q = quit",
        ]
        if info.plane_ready
        else [
            "1. Enter = live view, then mark the posts",
            "2. LEFT cam: far post BOTTOM, then TOP",
            "3. RIGHT cam: same far post BOTTOM, then TOP",
            "4. Enter locks  |  D later starts detect",
        ]
    )
    card_h = 52 + 28 + len(next_body) * 26 + 20
    _fill_round(img, left_x, top_y, left_x + col_w, top_y + card_h, BG_ELEV, 14, 0.94)
    cv2.rectangle(
        img, (left_x, top_y), (left_x + col_w, top_y + card_h),
        OK if info.plane_ready else ACCENT, 1, cv2.LINE_AA,
    )
    _text(img, "SESSION", (left_x + 20, top_y + 28), 0.38, FAINT, 1)
    _text(
        img, next_title, (left_x + 20, top_y + 54), 0.58,
        OK if info.plane_ready else ACCENT, 2,
    )
    y = top_y + 84
    for line in next_body:
        _text(img, line, (left_x + 20, y), 0.42, TEXT, 1)
        y += 26
    _text(img, f"Mode  {mode_txt}", (left_x + 20, top_y + card_h - 18), 0.36, MUTED, 1)

    # Right: rig / angles
    bas = info.baseline_m
    beh = info.behind_m
    ha = info.h_angle_deg
    va = info.v_angle_deg
    rot = info.rotate_deg
    rig_rows = [
        ("GOAL", info.goal_txt or ("GAA 6.5m" if info.gaa_mode else "Custom")),
        (
            "BASELINE",
            f"{bas:.2f} m lens-to-lens" if bas is not None else "from toml / CLI",
        ),
        (
            "BEHIND",
            f"{beh * 100:.0f} cm behind post face" if beh is not None else "-",
        ),
        (
            "H ANGLE",
            (
                f"L {ha:+.0f} deg   R {-abs(ha):+.0f} deg  (across goal)"
                if ha is not None else "-"
            ),
        ),
        (
            "V ANGLE",
            f"{va:.0f} deg up from horizontal" if va is not None else "-",
        ),
        (
            "ROTATE",
            f"{rot} deg sideways mount" if rot is not None else "-",
        ),
        ("PLANE", "Locked (plane.json)" if info.plane_ready else "Not set - Align needed"),
        ("MODEL", info.model_name),
        ("CAMS", f"L {info.source_l}   R {info.source_r}"),
    ]
    rig_h = 36 + len(rig_rows) * 26 + 16
    _fill_round(img, right_x, top_y, right_x + col_w, top_y + rig_h, BG_ELEV, 14, 0.94)
    cv2.rectangle(
        img, (right_x, top_y), (right_x + col_w, top_y + rig_h), LINE, 1, cv2.LINE_AA,
    )
    _text(img, "RIG  /  ANGLES", (right_x + 20, top_y + 28), 0.38, FAINT, 1)
    y = top_y + 54
    for label, value in rig_rows:
        _text(img, label, (right_x + 20, y), 0.36, FAINT, 1)
        _text(img, value, (right_x + 118, y), 0.40, TEXT, 1)
        y += 26

    # Call glossary — what the big words mean later
    glossary = [
        ("GOAL", "Ball crossed between the posts", GOAL),
        ("WIDE", "Crossed the plane outside posts", WIDE),
        ("NO DEPTH", "Ball not locked in both cams", WARN),
        ("NO CROSS", "Tracked, but never reached plane", WARN),
    ]
    g_y0 = max(top_y + card_h, top_y + rig_h) + 18
    g_h = 28 + 2 * 22 + 16
    col2 = left_x + col_w + gap
    _fill_round(img, left_x, g_y0, left_x + col_w * 2 + gap, g_y0 + g_h, BG_ELEV, 12, 0.96)
    cv2.rectangle(
        img, (left_x, g_y0), (left_x + col_w * 2 + gap, g_y0 + g_h), LINE_SOFT, 1, cv2.LINE_AA,
    )
    _text(img, "WHAT THE CALLS MEAN", (left_x + 20, g_y0 + 22), 0.38, FAINT, 1)
    pairs = [
        (left_x + 20, g_y0 + 48, glossary[0]),
        (left_x + 20, g_y0 + 70, glossary[1]),
        (col2 + 20, g_y0 + 48, glossary[2]),
        (col2 + 20, g_y0 + 70, glossary[3]),
    ]
    for x, yy, (lab, meaning, col) in pairs:
        _text(img, lab, (x, yy), 0.40, col, 1)
        _text(img, meaning, (x + 108, yy), 0.38, MUTED, 1)

    # CTA
    cta = "Press  Enter  to  Start" if info.plane_ready else "Press  Enter  -  then line up posts"
    cw, ch = _text_size(cta, 0.68, 2)
    btn_w, btn_h = cw + 56, ch + 28
    bx0 = (w - btn_w) // 2
    by0 = g_y0 + g_h + 22
    border = tuple(int(c * (0.65 + 0.35 * pulse)) for c in ACCENT)
    _fill_round(img, bx0, by0, bx0 + btn_w, by0 + btn_h, BG_SOFT, 14, 0.98)
    cv2.rectangle(img, (bx0, by0), (bx0 + btn_w, by0 + btn_h), border, 2, cv2.LINE_AA)
    _text(img, cta, (bx0 + 28, by0 + btn_h - 14), 0.68, TEXT, 2)

    if info.hint:
        hint = info.hint
    elif info.plane_ready:
        hint = "Enter = live view   |   D = detect shots   |   A = re-line posts   |   Q quit"
    else:
        hint = "Far post = across the goal mouth   |   bottom then top on each camera   |   Q quit"
    hw, _ = _text_size(hint, 0.40, 1)
    _text(img, hint, ((w - hw) // 2, by0 + btn_h + 28), 0.40, FAINT, 1)

    meta = f"imgsz {info.imgsz}   AE {'on' if info.ae_on else 'off'}"
    mw, _ = _text_size(meta, 0.34, 1)
    _text(img, meta, ((w - mw) // 2, h - 24), 0.34, FAINT, 1)
    return img


# ── Live chrome ──────────────────────────────────────────────────────────────

@dataclass
class HudInfo:
    """Telemetry shown on the main video screen."""

    mode_name: str
    fps: float
    source_l: str = ""
    source_r: str = ""
    phase: str = ""
    imgsz: int = 256
    ae_on: bool = False
    aligned: bool = False
    video_mode: bool = False
    frame_note: str = ""
    buffer_scale: float = 0.5
    extra_chips: list[str] = field(default_factory=list)


def draw_top_bar(img: np.ndarray, hud: HudInfo) -> int:
    """Brand + mode + FPS + telemetry strip. Returns content start y."""
    h, w = img.shape[:2]
    bar_h = 52
    _fill_round(img, 10, 10, w - 10, 10 + bar_h, BG, radius=14, alpha=0.90)
    cv2.rectangle(img, (10, 10), (w - 10, 10 + bar_h), LINE, 1, cv2.LINE_AA)

    _text(img, "HAWKEYE", (24, 44), 0.68, TEXT, 2)
    brand_w, _ = _text_size("HAWKEYE", 0.68, 2)

    col = mode_color(hud.mode_name)
    chip = hud.mode_name
    cx0 = 24 + brand_w + 16
    _chip(img, cx0, 20, chip, fg=col, border=col, fill=BG_ELEV, scale=0.46)

    # Mid telemetry chips
    x = cx0 + _text_size(chip, 0.46, 1)[0] + 40
    mid_chips: list[tuple[str, tuple[int, int, int]]] = []
    if hud.phase and hud.phase != hud.mode_name:
        mid_chips.append((hud.phase, mode_color(hud.phase)))
    mid_chips.append(
        ("POSTS OK" if hud.aligned else "LINE UP POSTS", OK if hud.aligned else WARN)
    )
    if hud.video_mode:
        mid_chips.append(("VIDEO", ACCENT))
    for label, fg in mid_chips:
        if x > w - 220:
            break
        x = _chip(img, x, 20, label, fg=fg, border=LINE, fill=BG_ELEV) + 8

    # Right: FPS + imgsz
    fps_s = f"{hud.fps:.0f} FPS"
    fw, _ = _text_size(fps_s, 0.50, 1)
    _text(img, fps_s, (w - 24 - fw, 44), 0.50, PLAY if hud.fps >= 20 else WARN, 1)
    meta = f"imgsz {hud.imgsz}"
    mw, _ = _text_size(meta, 0.36, 1)
    _text(img, meta, (w - 24 - fw - mw - 16, 44), 0.36, FAINT, 1)
    return bar_h + 18


def draw_info_rail(img: np.ndarray, hud: HudInfo) -> None:
    """Compact left info stack under the top bar — sources + system."""
    h, w = img.shape[:2]
    x0, y0 = 16, 72
    lines = [
        f"L  {hud.source_l or '—'}",
        f"R  {hud.source_r or '—'}",
        f"AE {'ON' if hud.ae_on else 'OFF'}   buf×{hud.buffer_scale:.2f}",
    ]
    if hud.frame_note:
        lines.append(hud.frame_note)
    lines.extend(hud.extra_chips)

    max_tw = 0
    for line in lines:
        tw, _ = _text_size(line, 0.38, 1)
        max_tw = max(max_tw, tw)
    box_w = min(max(180, max_tw + 28), w // 3)
    box_h = 16 + len(lines) * 20
    _fill_round(img, x0, y0, x0 + box_w, y0 + box_h, BG, 10, 0.78)
    cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), LINE_SOFT, 1, cv2.LINE_AA)
    y = y0 + 20
    for i, line in enumerate(lines):
        col = MUTED if i < 2 else FAINT
        if i == 2:
            col = MUTED
        _text(img, line, (x0 + 12, y), 0.38, col, 1)
        y += 20


def draw_bottom_dock(
    img: np.ndarray,
    primary: str,
    keys: list[str],
    accent: tuple[int, int, int] | None = None,
) -> int:
    h, w = img.shape[:2]
    dock_h = 64 if keys else 48
    y1 = h - dock_h - 8
    _fill_round(img, 8, y1, w - 8, h - 8, BG, 12, 0.90)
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

    index: int
    side: str
    point: str
    title: str
    detail: str
    done: bool


def get_calib_step(
    far_l: int,
    far_r: int,
    snap_l: bool,
    snap_r: bool,
) -> CalibStep:
    if far_l < 1:
        return CalibStep(
            0, "L", "BOTTOM",
            "Click the BOTTOM of the far post",
            "LEFT camera - far post is across the goal, not the near upright",
            False,
        )
    if far_l < 2:
        return CalibStep(
            1, "L", "TOP",
            "Click the TOP of that same post",
            "Still LEFT - highest point you can see on the same upright",
            False,
        )
    if far_r < 1:
        return CalibStep(
            2, "R", "BOTTOM",
            "Click the BOTTOM of the far post",
            "RIGHT camera - same physical post you marked on the left",
            False,
        )
    if far_r < 2:
        return CalibStep(
            3, "R", "TOP",
            "Click the TOP of that same post",
            "Last mark - yellow posts lock on both cameras",
            False,
        )
    if snap_l and snap_r:
        return CalibStep(
            4, "", "",
            "Posts locked on both cameras",
            "Drag to nudge if yellow is off - Enter when it looks right",
            True,
        )
    return CalibStep(
        3, "R", "TOP",
        "Finish the last mark",
        "Need TOP on the RIGHT camera",
        False,
    )


def draw_align_progress(
    img: np.ndarray,
    far_l: int,
    far_r: int,
    snap_l: bool,
    snap_r: bool,
    *,
    ctx: AlignContext | None = None,
    toast: str = "",
) -> None:
    """Full-width Align HUD (spans both cameras — avoids half-pane text cutoff)."""
    h, w = img.shape[:2]
    step = get_calib_step(far_l, far_r, snap_l, snap_r)
    labels = ["L bot", "L top", "R bot", "R top"]
    done_flags = [
        far_l >= 1,
        far_l >= 2 or snap_l,
        far_r >= 1,
        far_r >= 2 or snap_r,
    ]
    n = 4
    total_w = min(760, w - 32)
    x0 = (w - total_w) // 2
    y = 18
    gap = total_w // n
    box_h = 118 if not step.done else 96
    if ctx is not None:
        box_h += 18
    if toast:
        box_h += 18

    _fill_round(img, x0 - 14, y - 10, x0 + total_w + 14, y + box_h, BG, 14, 0.82)
    cv2.rectangle(
        img, (x0 - 14, y - 10), (x0 + total_w + 14, y + box_h),
        OK if step.done else ACCENT, 1, cv2.LINE_AA,
    )
    hdr = "ALIGN COMPLETE" if step.done else "ALIGN POSTS"
    hw, _ = _text_size(hdr, 0.42, 1)
    _text(img, hdr, (x0, y + 2), 0.42, OK if step.done else ACCENT, 1)
    if not step.done:
        sub = f"Step {step.index + 1} of 4"
        _text(img, sub, (x0 + hw + 14, y + 2), 0.38, MUTED, 1)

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
        fill = col if done else (BG_SOFT if current else LINE)
        cy = y + 28
        cv2.circle(img, (cx, cy), radius, fill, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), radius, col, 2, cv2.LINE_AA)
        if current:
            cv2.circle(img, (cx, cy), radius + 4, col, 1, cv2.LINE_AA)
        if done:
            cv2.line(img, (cx - 4, cy), (cx - 1, cy + 3), TEXT, 2, cv2.LINE_AA)
            cv2.line(img, (cx - 1, cy + 3), (cx + 5, cy - 4), TEXT, 2, cv2.LINE_AA)
        else:
            _text(img, str(i + 1), (cx - 4, cy + 5), 0.38, TEXT if current else MUTED, 1)
        if i < n - 1:
            x1 = cx + radius + 3
            x2 = x0 + (i + 1) * gap + gap // 2 - 11
            cv2.line(img, (x1, cy), (x2, cy), OK if done else LINE, 2, cv2.LINE_AA)
        tw, _ = _text_size(label, 0.34, 1)
        _text(img, label, (cx - tw // 2, cy + 22), 0.34, col, 1)

    # Full-width instruction — readable across both panes
    title = step.title if not step.done else "Posts locked - drag to fine-tune, then Enter"
    detail = step.detail if not step.done else (
        "Yellow posts should sit on your BOT-TOP marks"
    )
    ty = y + 62
    tw, th = _text_size(title, 0.58, 2)
    _text(img, title, ((w - tw) // 2, ty + th), 0.58, TEXT, 2)
    tw2, th2 = _text_size(detail, 0.40, 1)
    _text(img, detail, ((w - tw2) // 2, ty + th + th2 + 10), 0.40, MUTED, 1)
    y_extra = ty + th + th2 + 14
    if ctx is not None:
        rig = (
            f"{ctx.goal_txt or ('GAA' if ctx.gaa_mode else 'Goal')}  "
            f"base {ctx.baseline_m:.2f}m  behind {ctx.behind_m * 100:.0f}cm  "
            f"H {ctx.h_left_deg:+.0f}/{ctx.h_right_deg:+.0f}  V {ctx.v_angle_deg:.0f}"
        )
        tw3, th3 = _text_size(rig, 0.34, 1)
        _text(img, rig, ((w - tw3) // 2, y_extra + th3 + 4), 0.34, FAINT, 1)
        y_extra += th3 + 8
    if toast:
        tw4, th4 = _text_size(toast, 0.40, 1)
        _text(img, toast, ((w - tw4) // 2, y_extra + th4 + 4), 0.40, WARN, 1)


def _draw_post_guide(
    img: np.ndarray,
    point: str,
    pulse: float,
) -> None:
    """Simple upright silhouette so the operator knows where to click."""
    h, w = img.shape[:2]
    x = int(w * 0.82)
    y_top = int(h * 0.22)
    y_bot = int(h * 0.78)
    col = ACCENT
    cv2.line(img, (x, y_top), (x, y_bot), col, 3, cv2.LINE_AA)
    for yy, name, active in (
        (y_bot, "BOT", point == "BOTTOM"),
        (y_top, "TOP", point == "TOP"),
    ):
        r = int((14 if active else 9) + (4 * pulse if active else 0))
        fill = col if active else BG_SOFT
        cv2.circle(img, (x, yy), r, fill, -1, cv2.LINE_AA)
        cv2.circle(img, (x, yy), r, col, 2, cv2.LINE_AA)
        tw, _ = _text_size(name, 0.40, 1)
        _text(img, name, (x - tw // 2, yy - r - 8), 0.40, col if active else MUTED, 1)
    tip = "far post"
    tw, _ = _text_size(tip, 0.36, 1)
    _text(img, tip, (x - tw // 2, y_bot + 28), 0.36, MUTED, 1)


def draw_toast(img: np.ndarray, toast: str, now: float = 0.0) -> None:
    """Centered bottom toast — works on any single panel or full frame."""
    if not toast:
        return
    h, w = img.shape[:2]
    tw, th = _text_size(toast, 0.50, 1)
    x0 = (w - tw) // 2 - 14
    y0 = h - 56
    _fill_round(img, x0, y0, x0 + tw + 28, y0 + th + 18, BG, 10, 0.9)
    cv2.rectangle(img, (x0, y0), (x0 + tw + 28, y0 + th + 18), WARN, 1, cv2.LINE_AA)
    _text(img, toast, (x0 + 14, y0 + th + 8), 0.50, WARN, 1)


def draw_calib_coach(
    img_l: np.ndarray,
    img_r: np.ndarray,
    step: CalibStep,
    now: float,
    toast: str = "",
    ctx: AlignContext | None = None,
) -> None:
    """
    Per-camera Align cues only (dim / border / click target).
    Long instructions go on the full-width strip via draw_align_progress(..., ctx=).
    """
    _ = ctx  # rig numbers drawn full-width on the pair strip
    pulse = 0.55 + 0.45 * abs((now * 2.0) % 2.0 - 1.0)

    def _dim(img: np.ndarray, amount: float = 0.55) -> None:
        overlay = np.zeros_like(img)
        cv2.addWeighted(overlay, amount, img, 1.0 - amount, 0, img)

    def _active_border(img: np.ndarray, color: tuple[int, int, int]) -> None:
        hh, ww = img.shape[:2]
        cv2.rectangle(img, (2, 2), (ww - 3, hh - 3), color, 6, cv2.LINE_AA)
        cv2.rectangle(img, (9, 9), (ww - 10, hh - 10), color, 1, cv2.LINE_AA)

    def _idle_badge(img: np.ndarray, label: str) -> None:
        hh, ww = img.shape[:2]
        tw, th = _text_size(label, 0.48, 1)
        x0 = (ww - tw) // 2 - 12
        y0 = max(24, hh // 2 - 12)
        _fill_round(img, x0, y0, x0 + tw + 24, y0 + th + 14, BG, 10, 0.78)
        _text(img, label, (x0 + 12, y0 + th + 6), 0.48, FAINT, 1)

    def _click_target(img: np.ndarray) -> None:
        hh, ww = img.shape[:2]
        _draw_post_guide(img, step.point, pulse)
        if step.point == "BOTTOM":
            ty = int(hh * 0.70)
        elif step.point == "TOP":
            ty = int(hh * 0.30)
        else:
            return
        tx = ww // 2
        r = int(28 + 8 * pulse)
        cv2.circle(img, (tx, ty), r, ACCENT, 2, cv2.LINE_AA)
        cv2.drawMarker(img, (tx, ty), ACCENT, cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
        tip = f"Click {step.point.lower()}"
        tw, _ = _text_size(tip, 0.42, 1)
        _fill_round(
            img, tx - tw // 2 - 10, ty + r + 6, tx + tw // 2 + 10, ty + r + 28, BG, 8, 0.80,
        )
        _text(img, tip, (tx - tw // 2, ty + r + 22), 0.42, ACCENT, 1)

    def _side_chip(img: np.ndarray, label: str, color: tuple[int, int, int]) -> None:
        hh, ww = img.shape[:2]
        tw, th = _text_size(label, 0.46, 1)
        x0, y0 = 12, max(12, hh - th - 28)
        _fill_round(img, x0, y0, x0 + tw + 20, y0 + th + 14, BG, 8, 0.82)
        cv2.rectangle(
            img, (x0, y0), (x0 + tw + 20, y0 + th + 14), color, 1, cv2.LINE_AA,
        )
        _text(img, label, (x0 + 10, y0 + th + 6), 0.46, color, 1)

    if step.done:
        _active_border(img_l, OK)
        _active_border(img_r, OK)
        _side_chip(img_l, "LOCKED - drag or Enter", OK)
        _side_chip(img_r, "LOCKED - drag or Enter", OK)
    elif step.side == "L":
        _dim(img_r, 0.58)
        _idle_badge(img_r, "RIGHT waiting")
        _active_border(img_l, ACCENT)
        _click_target(img_l)
        _side_chip(img_l, "LEFT - click here", ACCENT)
    elif step.side == "R":
        _dim(img_l, 0.58)
        _idle_badge(img_l, "LEFT done")
        _active_border(img_r, ACCENT)
        _click_target(img_r)
        _side_chip(img_r, "RIGHT - click here", ACCENT)

    if toast:
        draw_toast(img_l, toast)
        draw_toast(img_r, toast)


def draw_call_banner(
    img: np.ndarray,
    call: str,
    banner: str,
    color: tuple[int, int, int],
    *,
    subtitle: str = "",
) -> None:
    if not banner:
        return
    h, w = img.shape[:2]
    copy = explain_call(banner, call_value=call)
    label = copy.short or banner.upper()
    sub = (subtitle or copy.meaning).strip()
    # Keep subtitle short for the thin banner
    if len(sub) > 64:
        sub = sub[:61] + "..."
    tw, th = _text_size(label, 1.0, 3)
    tw2, th2 = _text_size(sub, 0.40, 1) if sub else (0, 0)
    pw = max(tw, tw2) + 48
    ph = th + (th2 + 12 if sub else 0) + 28
    x0 = (w - pw) // 2
    y0 = 56
    _fill_round(img, x0, y0, x0 + pw, y0 + ph, BG, 14, 0.82)
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), color, 3, cv2.LINE_AA)
    _text(img, label, (x0 + (pw - tw) // 2, y0 + th + 14), 1.0, color, 3)
    if sub:
        _text(img, sub, (x0 + (pw - tw2) // 2, y0 + ph - 12), 0.40, MUTED, 1)


def draw_live_badge(
    img: np.ndarray,
    text: str,
    color: tuple[int, int, int] = PLAY,
    *,
    pulse: float = 1.0,
) -> None:
    """Top-left LIVE / status pill — readable over camera preview."""
    if not text:
        return
    tw, th = _text_size(text, 0.52, 1)
    x0, y0 = 14, 14
    _fill_round(img, x0, y0, x0 + tw + 36, y0 + th + 18, BG, 12, 0.82)
    cv2.rectangle(
        img, (x0, y0), (x0 + tw + 36, y0 + th + 18), color, 2, cv2.LINE_AA,
    )
    r = int(5 + 2 * pulse)
    cv2.circle(img, (x0 + 14, y0 + (th + 18) // 2), r, color, -1, cv2.LINE_AA)
    _text(img, text, (x0 + 28, y0 + th + 8), 0.52, TEXT, 1)


def draw_decision_popup(
    img: np.ndarray,
    banner: str,
    detail: str,
    color: tuple[int, int, int],
    now: float,
    *,
    footer: str = "Enter  dismiss   ·   I  replay again",
    lines: list[str] | None = None,
) -> None:
    """
    Large centered decision card over the pair (GOAL / WIDE / …).
    Dims the feed so the call is impossible to miss.
    Optional extra `lines` under the detail for progress/help text.
    """
    if not banner:
        return
    h, w = img.shape[:2]
    # Dim whole frame
    dim = np.zeros_like(img)
    cv2.addWeighted(dim, 0.45, img, 0.55, 0, img)

    pulse = 0.55 + 0.45 * abs((now * 1.6) % 2.0 - 1.0)
    title = banner.upper()
    detail = (detail or "").strip()
    extra = [ln.strip() for ln in (lines or []) if ln and ln.strip()]
    tw1, th1 = _text_size(title, 1.35, 3)
    tw2, th2 = _text_size(detail, 0.55, 1) if detail else (0, 0)
    extra_sizes = [_text_size(ln, 0.46, 1) for ln in extra]
    tw3, th3 = _text_size(footer, 0.42, 1)
    box_w = min(
        w - 40,
        max([tw1, tw2, tw3] + [t for t, _ in extra_sizes], default=tw1) + 72,
    )
    box_h = (
        th1
        + (th2 + 14 if detail else 0)
        + sum(eh + 10 for _, eh in extra_sizes)
        + th3
        + 64
    )
    x0 = (w - box_w) // 2
    y0 = max(40, (h - box_h) // 2 - 20)
    _fill_round(img, x0, y0, x0 + box_w, y0 + box_h, BG_ELEV, 18, 0.94)
    border = tuple(int(c * pulse + 40 * (1 - pulse)) for c in color)
    cv2.rectangle(
        img, (x0, y0), (x0 + box_w, y0 + box_h), border, 3, cv2.LINE_AA,
    )
    y = y0 + 28 + th1
    _text(img, title, (x0 + (box_w - tw1) // 2, y), 1.35, color, 3)
    if detail:
        y += th2 + 16
        _text(img, detail, (x0 + (box_w - tw2) // 2, y), 0.55, TEXT, 1)
    for ln, (tw, th) in zip(extra, extra_sizes):
        y += th + 10
        _text(img, ln, (x0 + (box_w - tw) // 2, y), 0.46, MUTED, 1)
    y = y0 + box_h - 18
    _text(img, footer, (x0 + (box_w - tw3) // 2, y), 0.42, MUTED, 1)


def draw_distance_chip(
    img: np.ndarray,
    xyz: tuple[float, float, float],
    pos_l: np.ndarray,
    pos_r: np.ndarray,
    *,
    side_label: str = "",
) -> None:
    """
    Replay-only distance readout. Pure draw — xyz already triangulated offline.
    Shows range to each camera + depth past the goal plane (Z).
    """
    h, w = img.shape[:2]
    x, y, z = xyz
    p = np.asarray(xyz, dtype=np.float64)
    d_l = float(np.linalg.norm(p - np.asarray(pos_l, dtype=np.float64)))
    d_r = float(np.linalg.norm(p - np.asarray(pos_r, dtype=np.float64)))
    if z > 0.02:
        z_txt = f"Z {z:+.2f}m field"
    elif z < -0.02:
        z_txt = f"Z {z:+.2f}m through"
    else:
        z_txt = f"Z {z:+.2f}m on plane"
    line1 = z_txt if not side_label else f"{z_txt}  ·  {side_label}"
    line2 = f"L {d_l:.2f}m   R {d_r:.2f}m   X {x:+.2f}  Y {y:+.2f}"

    s1, s2 = 0.48, 0.40
    tw1, th1 = _text_size(line1, s1, 1)
    tw2, th2 = _text_size(line2, s2, 1)
    box_w = max(tw1, tw2) + 28
    box_h = th1 + th2 + 28
    x0 = (w - box_w) // 2
    y0 = h - box_h - 16
    _fill_round(img, x0, y0, x0 + box_w, y0 + box_h, BG, 12, 0.88)
    cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), ACCENT, 1, cv2.LINE_AA)
    _text(img, line1, (x0 + 14, y0 + th1 + 10), s1, TEXT, 1)
    _text(img, line2, (x0 + 14, y0 + th1 + th2 + 18), s2, MUTED, 1)


def draw_rec_chip(img: np.ndarray, frames: int, now: float) -> None:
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
    cv2.circle(
        img, (x1 + 14, (y1 + y2) // 2), r + 2,
        tuple(int(c * pulse) for c in BAD), 1, cv2.LINE_AA,
    )
    _text(img, label, (x1 + 26, y2 - 10), 0.55, TEXT, 2)


def draw_processing_strip(img: np.ndarray, now: float, busy: bool = True) -> None:
    h, w = img.shape[:2]
    y1 = h - 28
    _fill_round(img, 12, y1, w - 12, h - 8, BG, 8, 0.75)
    msg = "Processing event…" if busy else "Worker busy — wait"
    col = WARN if busy else MUTED
    _text(img, msg, (24, h - 14), 0.42, col, 1)
    span = max(40, w - 200)
    t = int((now * 180) % span)
    cv2.rectangle(img, (160 + t, y1 + 8), (160 + t + 36, h - 12), col, -1)


def draw_help_card(
    img: np.ndarray,
    checklist: list[tuple[str, bool]],
    aligned: bool,
) -> None:
    h, w = img.shape[:2]
    panel_w = min(560, max(400, int(w * 0.42)))
    panel_h = min(h - 40, 560)
    x0 = (w - panel_w) // 2
    y0 = max(20, (h - panel_h) // 2)

    dim = img.copy()
    cv2.rectangle(dim, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(dim, 0.40, img, 0.60, 0, img)

    _fill_round(img, x0, y0, x0 + panel_w, y0 + panel_h, BG, 16, 0.96)
    cv2.rectangle(img, (x0, y0), (x0 + panel_w, y0 + panel_h), ACCENT, 2, cv2.LINE_AA)

    y = y0 + 36
    _text(img, "HAWKEYE", (x0 + 28, y), 0.85, TEXT, 2)
    y += 26
    _text(img, "Controls & checklist", (x0 + 28, y), 0.42, MUTED, 1)
    y += 28
    cv2.line(img, (x0 + 28, y), (x0 + panel_w - 28, y), LINE, 1, cv2.LINE_AA)
    y += 28

    _text(img, "STATUS", (x0 + 28, y), 0.48, ACCENT, 1)
    y += 24
    for label, ok in checklist:
        mark = "OK" if ok else "--"
        col = OK if ok else MUTED
        _text(img, f"  {mark}   {label}", (x0 + 24, y), 0.44, col, 1)
        y += 22

    y += 10
    cv2.line(img, (x0 + 28, y), (x0 + panel_w - 28, y), LINE, 1, cv2.LINE_AA)
    y += 26

    _text(img, "FLOW", (x0 + 28, y), 0.48, ACCENT, 1)
    y += 22
    for line in (
        "Align  →  Watch  →  Check  →  Rec  →  Decide",
        "GOAL / WIDE / ON POST  ·  both cams must see ball",
        "Space pauses replay  ·  A re-align  ·  G plane",
    ):
        _text(img, line, (x0 + 28, y), 0.40, TEXT, 1)
        y += 20

    y += 12
    _text(img, "KEYS", (x0 + 28, y), 0.48, ACCENT, 1)
    y += 22
    for line in (
        "Enter start/play   A align   I replay   E AE",
        "O rotate   R reset   H help   Q quit",
        "Replay scrub:  ←/→  or  A/D",
    ):
        _text(img, line, (x0 + 28, y), 0.40, MUTED, 1)
        y += 20

    y = y0 + panel_h - 36
    cta = "Enter  —  close help" if aligned else "Enter  —  go to Align"
    tw, th = _text_size(cta, 0.48, 1)
    cx = x0 + (panel_w - tw) // 2
    _fill_round(img, cx - 16, y - th - 8, cx + tw + 16, y + 8, BG_SOFT, 10, 0.98)
    cv2.rectangle(
        img, (cx - 16, y - th - 8), (cx + tw + 16, y + 8),
        PLAY if aligned else ACCENT, 1, cv2.LINE_AA,
    )
    _text(img, cta, (cx, y), 0.48, PLAY if aligned else ACCENT, 1)


def compose_chrome(
    pair: np.ndarray,
    hud: HudInfo,
    primary: str,
    keys: list[str],
    accent: tuple[int, int, int] | None,
    *,
    align_progress: tuple[int, int, bool, bool] | None = None,
    align_ctx: AlignContext | None = None,
    align_toast: str = "",
    call_banner: tuple[str, str, tuple[int, int, int]] | None = None,
    help_checklist: list[tuple[str, bool]] | None = None,
    help_aligned: bool = False,
    rec_frames: int | None = None,
    processing: bool = False,
    processing_busy: bool = True,
    now: float = 0.0,
    distance_xyz: tuple[float, float, float] | None = None,
    distance_pos_l: np.ndarray | None = None,
    distance_pos_r: np.ndarray | None = None,
    distance_side: str = "",
) -> tuple[np.ndarray, int, int]:
    """
    Stack top bar + camera pair + bottom dock.
    Returns (frame, pair_y0, pair_h) for click mapping into the pair only.
    """
    ph, pw = pair.shape[:2]
    top_h = 64
    bot_h = 76
    out = np.zeros((top_h + ph + bot_h, pw, 3), dtype=pair.dtype)
    out[:top_h] = BG
    out[top_h:top_h + ph] = pair
    out[top_h + ph:] = BG

    draw_top_bar(out, hud)

    region = out[top_h:top_h + ph]
    # Info rail only when aligning / result — skip in WATCH to save FPS
    if hud.mode_name in ("ALIGN", "RESULT", "REPLAY", "CHECK", "REC"):
        draw_info_rail(region, hud)

    if align_progress is not None and hud.mode_name == "ALIGN":
        draw_align_progress(
            region, *align_progress, ctx=align_ctx, toast=align_toast,
        )

    if call_banner is not None and call_banner[1]:
        draw_call_banner(region, call_banner[0], call_banner[1], call_banner[2])

    if rec_frames is not None:
        draw_rec_chip(region, rec_frames, now)

    if (
        distance_xyz is not None
        and distance_pos_l is not None
        and distance_pos_r is not None
    ):
        draw_distance_chip(
            region, distance_xyz, distance_pos_l, distance_pos_r,
            side_label=distance_side,
        )

    if processing:
        draw_processing_strip(region, now, busy=processing_busy)

    y1 = top_h + ph + 6
    _fill_round(out, 8, y1, pw - 8, top_h + ph + bot_h - 6, BG_SOFT, 12, 0.98)
    border = accent or LINE
    cv2.rectangle(out, (8, y1), (pw - 8, top_h + ph + bot_h - 6), border, 1, cv2.LINE_AA)
    _text(out, primary, (22, y1 + 28), 0.55, TEXT if accent is None else accent, 1)
    x = 22
    y = y1 + 54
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
    result_eta: str = "",
) -> tuple[str, list[str], tuple[int, int, int] | None]:
    if mode_name == "START":
        return (
            "Ready when you are",
            ["Enter start", "H help", "Q quit"],
            ACCENT,
        )
    if mode_name == "HELP":
        return (
            "Help — press Enter or H to close",
            ["Enter close", "H close", "Q quit"],
            ACCENT,
        )
    if mode_name == "ALIGN":
        step = get_calib_step(far_l, far_r, snap_l, snap_r)
        if step.done or aligned:
            return (
                "Posts locked - drag to nudge, Enter when the yellow posts look right",
                ["Drag nudge", "Z undo", "Enter done", "H help"],
                PLAY,
            )
        return (
            f"{step.title}  -  {step.detail}",
            ["Click mark", "Z undo", "C restart", "H help"],
            ACCENT,
        )
    if mode_name == "RESULT":
        copy = explain_call(event)
        eta = f" in {result_eta}" if result_eta else ""
        return (
            f"{copy.short}  -  {copy.meaning}  -  back to live{eta}",
            ["Enter now", "I replay", "A re-line posts", "H help"],
            copy.color,
        )
    if mode_name == "REPLAY":
        copy = explain_call(event)
        return (
            f"Replay {replay_idx + 1}/{max(replay_n, 1)}  -  {copy.short}  -  {copy.meaning}",
            ["Space pause", "Enter close", "H help"],
            REPLAY,
        )
    if processing:
        return (
            "Working out the call in the background - live view keeps running",
            ["A re-line posts", "E AE", "H help"],
            WARN,
        )
    if play_phase == "REC":
        return (
            f"Recording this shot  -  {rec_frames} frames",
            ["stops when ball leaves", "A re-line", "H help"],
            BAD,
        )
    if play_phase == "CHECK":
        return (
            "Motion seen - checking if it is the ball...",
            ["A re-line posts", "E AE", "H help"],
            WARN,
        )
    ae = "auto-exposure on" if ae_on else "auto-exposure off"
    return (
        f"Watching for motion  -  {ae}  -  {ball_status}",
        ["A re-line posts", "E AE", "H help", "Q quit"],
        PLAY,
    )
