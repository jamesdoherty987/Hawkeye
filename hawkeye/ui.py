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


def paint_triangulation_trail(
    img: np.ndarray,
    frame_uvs: list | None,
    frame_i: int,
    *,
    crossing_uv: tuple[float, float] | None = None,
    color: tuple[int, int, int] = (0, 220, 255),
    crossing_color: tuple[int, int, int] = (0, 255, 80),
) -> None:
    """
    Draw precomputed stereo 3D path projected into this camera.

    Cheap: polylines + a few circles from decide-time UVs (no triangulation here).
    `crossing_uv` is the Z=0 plane hit (GOAL / POST / WIDE) — always marked.
    """
    if img is None:
        return
    pts: list[tuple[int, int]] = []
    if frame_uvs:
        end = min(int(frame_i) + 1, len(frame_uvs))
        for uv in frame_uvs[:end]:
            if uv is None:
                continue
            try:
                pts.append((int(round(uv[0])), int(round(uv[1]))))
            except (TypeError, ValueError, IndexError):
                continue
    if len(pts) >= 2:
        arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [arr], False, color, 2, cv2.LINE_AA)
    for p in pts[-8:]:
        cv2.circle(img, p, 3, color, -1, cv2.LINE_AA)
    if crossing_uv is not None:
        try:
            cx, cy = int(round(crossing_uv[0])), int(round(crossing_uv[1]))
            cv2.drawMarker(
                img, (cx, cy), crossing_color,
                markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2,
                line_type=cv2.LINE_AA,
            )
            cv2.circle(img, (cx, cy), 8, crossing_color, 2, cv2.LINE_AA)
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
            meaning="Ball centre crossed the goal plane between the posts.",
            next_step="Call stands. Press Enter to close, or I to watch again.",
            color=GOAL,
            short="GOAL",
        )
    if raw in ("WIDE",):
        return CallCopy(
            title="WIDE",
            meaning="Ball centre crossed the goal plane outside the posts.",
            next_step="Missed left or right of the uprights. Enter closes Call.",
            color=WIDE,
            short="WIDE",
        )
    if raw in ("ON POST", "POST"):
        return CallCopy(
            title="ON POST",
            meaning="Ball centre hit an upright at the goal plane.",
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
    if info.plane_ready:
        next_body = [
            "1. Enter = live dual camera view",
            "2. D = start watching for shots (detect)",
            "3. A = re-line posts if yellow looks off",
            "4. Q = quit",
        ]
    else:
        next_body = [
            "1. Enter = live view, then mark both posts",
            "2. LEFT: far BOTTOM then TOP, then near BOTTOM then TOP",
            "3. RIGHT: far BOTTOM then TOP, then near BOTTOM then TOP",
            "4. Yellow plane locks - Enter when it looks right",
        ]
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
    """Brand + mode + FPS strip. Returns content start y."""
    h, w = img.shape[:2]
    bar_h = 32
    _fill_round(img, 4, 4, w - 4, 4 + bar_h, BG, radius=8, alpha=0.88)
    cv2.rectangle(img, (4, 4), (w - 4, 4 + bar_h), LINE, 1, cv2.LINE_AA)

    _text(img, "HAWKEYE", (14, 26), 0.42, TEXT, 1)
    brand_w, _ = _text_size("HAWKEYE", 0.42, 1)

    col = mode_color(hud.mode_name)
    chip = hud.mode_name
    cx0 = 14 + brand_w + 10
    _chip(img, cx0, 8, chip, fg=col, border=col, fill=BG_ELEV, scale=0.34)

    # Mid telemetry chips (keep few — cameras need the space)
    x = cx0 + _text_size(chip, 0.34, 1)[0] + 28
    mid_chips: list[tuple[str, tuple[int, int, int]]] = []
    if hud.phase and hud.phase != hud.mode_name:
        mid_chips.append((hud.phase, mode_color(hud.phase)))
    mid_chips.append(
        ("POSTS OK" if hud.aligned else "LINE UP", OK if hud.aligned else WARN)
    )
    for label, fg in mid_chips:
        if x > w - 160:
            break
        x = _chip(img, x, 8, label, fg=fg, border=LINE, fill=BG_ELEV, scale=0.32) + 6

    # Right: FPS
    fps_s = f"{hud.fps:.0f} fps"
    fw, _ = _text_size(fps_s, 0.36, 1)
    _text(img, fps_s, (w - 14 - fw, 26), 0.36, PLAY if hud.fps >= 20 else WARN, 1)
    return bar_h + 8


def draw_info_rail(img: np.ndarray, hud: HudInfo) -> None:
    """Tiny left source stack — skipped during ALIGN to keep cameras large."""
    if hud.mode_name == "ALIGN":
        return
    h, w = img.shape[:2]
    x0, y0 = 8, 44
    lines = [
        f"L {hud.source_l or '-'}",
        f"R {hud.source_r or '-'}",
    ]
    if hud.extra_chips:
        lines.append(str(hud.extra_chips[0])[:28])

    max_tw = 0
    for line in lines:
        tw, _ = _text_size(line, 0.30, 1)
        max_tw = max(max_tw, tw)
    box_w = min(max(100, max_tw + 16), w // 4)
    box_h = 10 + len(lines) * 14
    _fill_round(img, x0, y0, x0 + box_w, y0 + box_h, BG, 6, 0.72)
    y = y0 + 12
    for line in lines:
        _text(img, line, (x0 + 8, y), 0.30, FAINT, 1)
        y += 14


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
    post: str = "far"  # "far" | "near" | ""


def get_calib_step(
    far_l: int,
    far_r: int,
    snap_l: bool,
    snap_r: bool,
    near_l: int = 0,
    near_r: int = 0,
    plane_ready: bool | None = None,
) -> CalibStep:
    """
    Both-post Align wizard (8 clicks) then READY.

    Per camera, then the other camera:
      1–2  LEFT  far  BOTTOM → TOP
      3–4  LEFT  near BOTTOM → TOP
      5–6  RIGHT far  BOTTOM → TOP
      7–8  RIGHT near BOTTOM → TOP

    plane_ready: when set, overrides snap_l/snap_r for the done state.
    """
    ready = (
        bool(plane_ready)
        if plane_ready is not None
        else bool(snap_l and snap_r and far_l >= 2 and far_r >= 2 and near_l >= 2 and near_r >= 2)
    )
    # —— LEFT camera: far then near ——
    if far_l < 1:
        return CalibStep(
            0, "L", "BOTTOM",
            "LEFT · 1/4 — FAR post BOTTOM",
            "Across the mouth — lower on the screen",
            False, "far",
        )
    if far_l < 2:
        return CalibStep(
            1, "L", "TOP",
            "LEFT · 2/4 — FAR post TOP",
            "Same far upright — higher on the screen",
            False, "far",
        )
    if near_l < 1:
        return CalibStep(
            2, "L", "BOTTOM",
            "LEFT · 3/4 — NEAR post (bar end)",
            "Tiny mark at the TOP of the frame — often almost a dot on the near upright",
            False, "near",
        )
    if near_l < 2:
        return CalibStep(
            3, "L", "TOP",
            "LEFT · 4/4 — NEAR post (sky end)",
            "Second point on that tiny near upright (may be only a few pixels away)",
            False, "near",
        )
    # —— RIGHT camera: far then near ——
    if far_r < 1:
        return CalibStep(
            4, "R", "BOTTOM",
            "RIGHT · 1/4 — FAR post BOTTOM",
            "Same far post as on the left — lower on the screen",
            False, "far",
        )
    if far_r < 2:
        return CalibStep(
            5, "R", "TOP",
            "RIGHT · 2/4 — FAR post TOP",
            "Same far upright — higher on the screen",
            False, "far",
        )
    if near_r < 1:
        return CalibStep(
            6, "R", "BOTTOM",
            "RIGHT · 3/4 — NEAR post (bar end)",
            "Tiny mark at the TOP of the frame — often almost a dot on the near upright",
            False, "near",
        )
    if near_r < 2:
        return CalibStep(
            7, "R", "TOP",
            "RIGHT · 4/4 — NEAR post (sky end)",
            "Last mark on that tiny near upright — then the plane locks",
            False, "near",
        )
    # All eight clicks present
    if ready:
        return CalibStep(
            8, "", "",
            "Looks good? Press Enter to finish",
            "Plane locked from your posts · drag to nudge · Enter continues",
            True, "",
        )
    return CalibStep(
        8, "", "",
        "Lock failed — fix marks, then retry",
        "Far and near must be two different posts · Z undoes · C restarts · Enter retries",
        False, "",
    )


def draw_align_progress(
    img: np.ndarray,
    far_l: int,
    far_r: int,
    snap_l: bool,
    snap_r: bool,
    *,
    near_l: int = 0,
    near_r: int = 0,
    plane_ready: bool | None = None,
    ctx: AlignContext | None = None,
    toast: str = "",
) -> None:
    """Compact full-width Align strip — keeps most of the pair visible."""
    h, w = img.shape[:2]
    step = get_calib_step(
        far_l, far_r, snap_l, snap_r,
        near_l=near_l, near_r=near_r, plane_ready=plane_ready,
    )
    # Order matches wizard: L far×2, L near×2, R far×2, R near×2
    done_flags = [
        far_l >= 1,
        far_l >= 2,
        near_l >= 1,
        near_l >= 2,
        far_r >= 1,
        far_r >= 2,
        near_r >= 1,
        near_r >= 2 or bool(step.done),
    ]
    # Thin top strip: step dots + one instruction line (+ optional toast)
    box_h = 44 if not toast else 58
    margin = 8
    x0, y0 = margin, margin
    x1, y1 = w - margin, margin + box_h
    _fill_round(img, x0, y0, x1, y1, BG, 8, 0.78)
    cv2.rectangle(
        img, (x0, y0), (x1, y1), OK if step.done else ACCENT, 1, cv2.LINE_AA,
    )

    # Eight small step dots (far×4 then near×4)
    n = 8
    dx = 14
    cy = y0 + 16
    for i in range(n):
        cx = x0 + 14 + i * dx
        done = done_flags[i]
        current = (i == step.index) and not step.done
        col = OK if done else (ACCENT if current else MUTED)
        r = 5 if current else 3
        cv2.circle(img, (cx, cy), r, col if done else (BG_SOFT if current else LINE), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, col, 1, cv2.LINE_AA)

    title = step.title if not step.done else "Looks good? Press Enter to finish"
    detail = toast or step.detail
    tx = x0 + 16 + n * dx + 10
    _text(img, title, (tx, y0 + 18), 0.40, TEXT, 1)
    if detail:
        # Clip long detail so it never overflows the strip
        max_w = max(40, x1 - tx - 12)
        shown = detail
        while shown and _text_size(shown, 0.32, 1)[0] > max_w:
            shown = shown[:-1]
        if shown != detail and len(shown) > 3:
            shown = shown[:-3] + "..."
        _text(img, shown, (tx, y0 + 36), 0.32, WARN if toast else MUTED, 1)
    _ = ctx  # rig numbers live in the bottom dock to keep cameras large


def _draw_post_guide(
    img: np.ndarray,
    point: str,
    pulse: float,
    *,
    post: str = "far",
) -> None:
    """Small upright silhouette so the operator knows where to click.

    Far post sits mid/lower in frame (bottom→up). Near post sits at the top
    of frame (bar end lower on screen, sky end at the top edge).
    """
    h, w = img.shape[:2]
    if post == "near":
        x = int(w * 0.12)
        y_top = int(h * 0.08)   # sky end — top of image
        y_bot = int(h * 0.42)   # toward bar — lower on the near upright
        labels = ("BAR", "SKY")
    else:
        x = int(w * 0.88)
        y_top = int(h * 0.28)
        y_bot = int(h * 0.72)
        labels = ("BOT", "TOP")
    col = ACCENT
    cv2.line(img, (x, y_top), (x, y_bot), col, 2, cv2.LINE_AA)
    for yy, name, active in (
        (y_bot, labels[0], point == "BOTTOM"),
        (y_top, labels[1], point == "TOP"),
    ):
        r = int((8 if active else 5) + (2 * pulse if active else 0))
        fill = col if active else BG_SOFT
        cv2.circle(img, (x, yy), r, fill, -1, cv2.LINE_AA)
        cv2.circle(img, (x, yy), r, col, 1, cv2.LINE_AA)
        tw, _ = _text_size(name, 0.28, 1)
        _text(img, name, (x - tw // 2, yy - r - 4), 0.28, col if active else MUTED, 1)


def draw_toast(img: np.ndarray, toast: str, now: float = 0.0) -> None:
    """Centered bottom toast — works on any single panel or full frame."""
    if not toast:
        return
    h, w = img.shape[:2]
    shown = toast
    while shown and _text_size(shown, 0.36, 1)[0] > w - 40:
        shown = shown[:-1]
    if shown != toast and len(shown) > 3:
        shown = shown[:-3] + "..."
    tw, th = _text_size(shown, 0.36, 1)
    x0 = (w - tw) // 2 - 10
    y0 = h - 36
    _fill_round(img, x0, y0, x0 + tw + 20, y0 + th + 12, BG, 6, 0.88)
    cv2.rectangle(img, (x0, y0), (x0 + tw + 20, y0 + th + 12), WARN, 1, cv2.LINE_AA)
    _text(img, shown, (x0 + 10, y0 + th + 6), 0.36, WARN, 1)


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
        cv2.rectangle(img, (1, 1), (ww - 2, hh - 2), color, 3, cv2.LINE_AA)

    def _idle_badge(img: np.ndarray, label: str) -> None:
        hh, ww = img.shape[:2]
        tw, th = _text_size(label, 0.34, 1)
        x0 = (ww - tw) // 2 - 8
        y0 = max(16, hh // 2 - 8)
        _fill_round(img, x0, y0, x0 + tw + 16, y0 + th + 10, BG, 6, 0.72)
        _text(img, label, (x0 + 8, y0 + th + 4), 0.34, FAINT, 1)

    def _click_target(img: np.ndarray) -> None:
        hh, ww = img.shape[:2]
        post = step.post or "far"
        _draw_post_guide(img, step.point, pulse, post=post)
        if post == "near":
            # Near upright lives in the top of the frame
            tx = int(ww * 0.18)
            if step.point == "BOTTOM":
                ty = int(hh * 0.38)  # toward bar
                tip = "bar end"
            elif step.point == "TOP":
                ty = int(hh * 0.10)  # toward sky
                tip = "sky end"
            else:
                return
        else:
            tx = int(ww * 0.82)
            if step.point == "BOTTOM":
                ty = int(hh * 0.72)
                tip = "bottom"
            elif step.point == "TOP":
                ty = int(hh * 0.30)
                tip = "top"
            else:
                return
        r = int(18 + 5 * pulse)
        cv2.circle(img, (tx, ty), r, ACCENT, 2, cv2.LINE_AA)
        cv2.drawMarker(img, (tx, ty), ACCENT, cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
        tw, _ = _text_size(tip, 0.32, 1)
        _fill_round(
            img, tx - tw // 2 - 6, ty + r + 4, tx + tw // 2 + 6, ty + r + 18, BG, 5, 0.75,
        )
        _text(img, tip, (tx - tw // 2, ty + r + 14), 0.32, ACCENT, 1)

    def _side_chip(img: np.ndarray, label: str, color: tuple[int, int, int]) -> None:
        hh, ww = img.shape[:2]
        tw, th = _text_size(label, 0.32, 1)
        x0, y0 = 8, max(8, hh - th - 16)
        _fill_round(img, x0, y0, x0 + tw + 12, y0 + th + 8, BG, 5, 0.78)
        cv2.rectangle(
            img, (x0, y0), (x0 + tw + 12, y0 + th + 8), color, 1, cv2.LINE_AA,
        )
        _text(img, label, (x0 + 6, y0 + th + 4), 0.32, color, 1)

    post_tag = (step.post or "far").upper()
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
        _side_chip(img_l, f"LEFT · {post_tag} — click here", ACCENT)
    elif step.side == "R":
        _dim(img_l, 0.58)
        _idle_badge(img_l, "LEFT done")
        _active_border(img_r, ACCENT)
        _click_target(img_r)
        _side_chip(img_r, f"RIGHT · {post_tag} — click here", ACCENT)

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
    if len(sub) > 52:
        sub = sub[:49] + "..."
    tw, th = _text_size(label, 0.70, 2)
    tw2, th2 = _text_size(sub, 0.32, 1) if sub else (0, 0)
    pw = min(w - 24, max(tw, tw2) + 28)
    ph = th + (th2 + 8 if sub else 0) + 16
    x0 = (w - pw) // 2
    y0 = 48
    _fill_round(img, x0, y0, x0 + pw, y0 + ph, BG, 8, 0.80)
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), color, 2, cv2.LINE_AA)
    _text(img, label, (x0 + (pw - tw) // 2, y0 + th + 8), 0.70, color, 2)
    if sub:
        _text(img, sub, (x0 + (pw - tw2) // 2, y0 + ph - 8), 0.32, MUTED, 1)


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
    # Keep badge short so it doesn't cover the feed
    shown = text
    while shown and _text_size(shown, 0.36, 1)[0] > img.shape[1] - 40:
        shown = shown[:-1]
    if shown != text and len(shown) > 3:
        shown = shown[:-3] + "..."
    tw, th = _text_size(shown, 0.36, 1)
    x0, y0 = 8, 8
    _fill_round(img, x0, y0, x0 + tw + 24, y0 + th + 12, BG, 8, 0.78)
    cv2.rectangle(
        img, (x0, y0), (x0 + tw + 24, y0 + th + 12), color, 1, cv2.LINE_AA,
    )
    r = int(3 + 1.5 * pulse)
    cv2.circle(img, (x0 + 10, y0 + (th + 12) // 2), r, color, -1, cv2.LINE_AA)
    _text(img, shown, (x0 + 18, y0 + th + 6), 0.36, TEXT, 1)


def draw_queue_badge(
    img: np.ndarray,
    waiting: int,
    *,
    pulse: float = 1.0,
) -> None:
    """Top-right queue chip when clips are waiting behind the current one."""
    n = int(waiting)
    if n <= 0 or img is None or img.size == 0:
        return
    if n == 1:
        text = "1 MORE IN QUEUE"
    else:
        text = f"QUEUE · {n} WAITING"
    tw, th = _text_size(text, 0.42, 1)
    h, w = img.shape[:2]
    pad_x, pad_y = 16, 12
    box_w, box_h = tw + pad_x * 2, th + pad_y * 2
    x0 = max(8, w - box_w - 10)
    y0 = 10
    _fill_round(img, x0, y0, x0 + box_w, y0 + box_h, BG_ELEV, 8, 0.92)
    border = tuple(int(c * pulse + 60 * (1 - pulse)) for c in WARN)
    cv2.rectangle(
        img, (x0, y0), (x0 + box_w, y0 + box_h), border, 2, cv2.LINE_AA,
    )
    # Soft fill pulse so the queue never looks like a static mute chip
    glow = tuple(int(c * (0.35 + 0.25 * pulse)) for c in WARN)
    cv2.rectangle(
        img, (x0 + 2, y0 + 2), (x0 + box_w - 2, y0 + box_h - 2), glow, 1, cv2.LINE_AA,
    )
    _text(img, text, (x0 + pad_x, y0 + pad_y + th - 2), 0.42, WARN, 1)


def draw_decision_popup(
    img: np.ndarray,
    banner: str,
    detail: str,
    color: tuple[int, int, int],
    now: float,
    *,
    footer: str = "Enter dismiss  |  I replay",
    lines: list[str] | None = None,
    queue_waiting: int = 0,
) -> None:
    """
    Compact centered decision card over the pair (GOAL / WIDE / …).
    Dims the feed; keeps text small so it fits on Pi/laptop windows.
    Prefer draw_replay_chrome for instant replay so the plane stays visible.
    """
    if not banner:
        return
    h, w = img.shape[:2]
    dim = np.zeros_like(img)
    cv2.addWeighted(dim, 0.40, img, 0.60, 0, img)

    pulse = 0.55 + 0.45 * abs((now * 1.6) % 2.0 - 1.0)
    title = banner.upper()
    detail = (detail or "").strip()
    # Cap detail / extra lines so the card stays modest
    if len(detail) > 72:
        detail = detail[:69] + "..."
    extra = [ln.strip() for ln in (lines or []) if ln and ln.strip()][:3]
    extra = [(ln[:70] + "...") if len(ln) > 70 else ln for ln in extra]
    tw1, th1 = _text_size(title, 0.85, 2)
    tw2, th2 = _text_size(detail, 0.38, 1) if detail else (0, 0)
    extra_sizes = [_text_size(ln, 0.34, 1) for ln in extra]
    tw3, th3 = _text_size(footer, 0.30, 1)
    box_w = min(
        w - 32,
        max([tw1, tw2, tw3] + [t for t, _ in extra_sizes], default=tw1) + 40,
    )
    box_h = (
        th1
        + (th2 + 10 if detail else 0)
        + sum(eh + 6 for _, eh in extra_sizes)
        + th3
        + 36
    )
    x0 = (w - box_w) // 2
    y0 = max(24, (h - box_h) // 2 - 12)
    _fill_round(img, x0, y0, x0 + box_w, y0 + box_h, BG_ELEV, 12, 0.92)
    border = tuple(int(c * pulse + 40 * (1 - pulse)) for c in color)
    cv2.rectangle(
        img, (x0, y0), (x0 + box_w, y0 + box_h), border, 2, cv2.LINE_AA,
    )
    y = y0 + 18 + th1
    _text(img, title, (x0 + (box_w - tw1) // 2, y), 0.85, color, 2)
    if detail:
        y += th2 + 10
        _text(img, detail, (x0 + (box_w - tw2) // 2, y), 0.38, TEXT, 1)
    for ln, (tw, th) in zip(extra, extra_sizes):
        y += th + 6
        _text(img, ln, (x0 + (box_w - tw) // 2, y), 0.34, MUTED, 1)
    y = y0 + box_h - 12
    _text(img, footer, (x0 + (box_w - tw3) // 2, y), 0.30, MUTED, 1)
    # Queue chip — keep visible even when the card is the focus
    qn = max(0, int(queue_waiting))
    if qn > 0:
        draw_queue_badge(img, qn, pulse=pulse)


def draw_replay_chrome(
    img: np.ndarray,
    title: str,
    detail: str,
    color: tuple[int, int, int],
    *,
    frame_i: int,
    frame_n: int,
    playing: bool,
    slow: bool,
    now: float = 0.0,
    queue_waiting: int = 0,
) -> None:
    """
    Instant-replay HUD that keeps the goal plane visible.

    Top: call result. Bottom: transport (play/pause/slow/restart/close).
    No full-frame dim and no centered card over the posts.
    """
    if img is None or img.size == 0:
        return
    h, w = img.shape[:2]
    title = (title or "REPLAY").upper()
    detail = (detail or "").strip()
    if len(detail) > 64:
        detail = detail[:61] + "..."
    qn = max(0, int(queue_waiting))

    # —— Top call strip ——
    top_h = 44 if not detail else 58
    _fill_round(img, 8, 8, w - 8, 8 + top_h, BG_ELEV, 10, 0.88)
    cv2.rectangle(img, (8, 8), (w - 8, 8 + top_h), color, 2, cv2.LINE_AA)
    tw, th = _text_size(title, 0.70, 2)
    _text(img, title, (20, 8 + 12 + th), 0.70, color, 2)
    if detail:
        _text(img, detail, (20, 8 + top_h - 10), 0.34, TEXT, 1)
    if qn > 0:
        qtxt = f"+{qn} in queue" if qn > 1 else "+1 waiting"
        qtw, qth = _text_size(qtxt, 0.36, 1)
        qx0 = w - 20 - qtw - 16
        qy0 = 14
        _fill_round(img, qx0, qy0, qx0 + qtw + 16, qy0 + qth + 10, BG, 6, 0.9)
        cv2.rectangle(
            img, (qx0, qy0), (qx0 + qtw + 16, qy0 + qth + 10), WARN, 1, cv2.LINE_AA,
        )
        _text(img, qtxt, (qx0 + 8, qy0 + qth + 4), 0.36, WARN, 1)

    # —— Progress bar ——
    n = max(1, int(frame_n))
    i = max(0, min(int(frame_i), n - 1))
    bar_y0 = h - 52
    bar_x0, bar_x1 = 16, w - 16
    _fill_round(img, bar_x0, bar_y0, bar_x1, bar_y0 + 6, BG, 3, 0.85)
    frac = (i + 1) / n
    fill_x = int(bar_x0 + (bar_x1 - bar_x0) * frac)
    if fill_x > bar_x0:
        _fill_round(img, bar_x0, bar_y0, fill_x, bar_y0 + 6, color, 3, 0.95)

    # —— Bottom transport ——
    state = "PLAY" if playing else "PAUSE"
    spd = "SLOW" if slow else "1x"
    next_bit = (
        f"   Enter → next ({qn} waiting)" if qn > 0 else "   Enter close"
    )
    transport = (
        f"{state} · {spd} · {i + 1}/{n}   "
        f"Space pause   S slow   R restart   K save{next_bit}"
    )
    tw, th = _text_size(transport, 0.36, 1)
    while transport and tw > w - 40:
        transport = transport[:-1]
        tw, th = _text_size(transport, 0.36, 1)
    bot_h = th + 18
    _fill_round(img, 8, h - bot_h - 8, w - 8, h - 8, BG_ELEV, 10, 0.90)
    _text(img, transport, (20, h - 14), 0.36, TEXT, 1)

    # Soft pulse on the call border while playing
    if playing and now > 0:
        pulse = 0.55 + 0.45 * abs((now * 1.6) % 2.0 - 1.0)
        border = tuple(int(c * pulse + 40 * (1 - pulse)) for c in color)
        cv2.rectangle(img, (8, 8), (w - 8, 8 + top_h), border, 2, cv2.LINE_AA)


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
    # Slim chrome → cameras fill most of the window
    top_h = 40
    bot_h = 52
    out = np.zeros((top_h + ph + bot_h, pw, 3), dtype=pair.dtype)
    out[:top_h] = BG
    out[top_h:top_h + ph] = pair
    out[top_h + ph:] = BG

    draw_top_bar(out, hud)

    region = out[top_h:top_h + ph]
    # Tiny source rail only for result/replay (never during Align — keep cams big)
    if hud.mode_name in ("RESULT", "REPLAY", "CHECK", "REC"):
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

    y1 = top_h + ph + 4
    _fill_round(out, 4, y1, pw - 4, top_h + ph + bot_h - 4, BG_SOFT, 8, 0.96)
    border = accent or LINE
    cv2.rectangle(out, (4, y1), (pw - 4, top_h + ph + bot_h - 4), border, 1, cv2.LINE_AA)
    # Clip primary so it never overflows the dock
    primary_s = primary
    while primary_s and _text_size(primary_s, 0.38, 1)[0] > pw - 40:
        primary_s = primary_s[:-1]
    if primary_s != primary and len(primary_s) > 3:
        primary_s = primary_s[:-3] + "..."
    _text(out, primary_s, (14, y1 + 18), 0.38, TEXT if accent is None else accent, 1)
    x = 14
    y = y1 + 38
    for chip in keys:
        tw, th = _text_size(chip, 0.30, 1)
        _fill_round(out, x, y - th - 2, x + tw + 10, y + 2, BG, 4, 0.95)
        cv2.rectangle(out, (x, y - th - 2), (x + tw + 10, y + 2), LINE, 1, cv2.LINE_AA)
        _text(out, chip, (x + 5, y), 0.30, MUTED, 1)
        x += tw + 14
        if x > pw - 60:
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
    near_l: int = 0,
    near_r: int = 0,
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
        step = get_calib_step(
            far_l, far_r, snap_l, snap_r,
            near_l=near_l, near_r=near_r, plane_ready=aligned,
        )
        if step.done or aligned:
            return (
                "Plane locked from your posts — press Enter when yellow looks right",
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
