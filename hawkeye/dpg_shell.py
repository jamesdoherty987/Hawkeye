"""
Hawkeye operator UI — Dear PyGui shell (crisp text + sharp cameras).

Cameras are letterboxed into fixed textures with a hard max upscale so
small Pi JPEGs stay readable instead of turning into mush.
Chrome (status / keys / Align / Call) is real DPG text, not OpenCV fonts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

try:
    import dearpygui.dearpygui as dpg
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Dear PyGui is required for the Hawkeye UI.  pip install dearpygui"
    ) from exc


# Display slot per camera (portrait-friendly). Content is letterboxed; never
# upscaled more than MAX_SCALE so 240px previews don't become a blurry mess.
# Per-camera display slot. Content is letterboxed; MAX_SCALE caps upscaling.
CAM_W = 520
CAM_H = 520
CALL_W = 960
CALL_H = 420
MAX_SCALE = 1.75

# Theme (0-1 floats for DPG theme colors)
COL_BG = (0.07, 0.07, 0.08, 1.0)
COL_PANEL = (0.11, 0.11, 0.13, 1.0)
COL_SOFT = (0.15, 0.15, 0.17, 1.0)
COL_TEXT = (0.95, 0.95, 0.96, 1.0)
COL_MUTED = (0.58, 0.59, 0.63, 1.0)
COL_ACCENT = (0.27, 0.67, 0.82, 1.0)
COL_OK = (0.47, 0.78, 0.55, 1.0)
COL_WARN = (0.94, 0.67, 0.31, 1.0)
COL_BAD = (0.94, 0.35, 0.35, 1.0)


@dataclass
class MouseEvent:
    side: str
    x: int
    y: int
    kind: str
    dragging: bool = False


@dataclass
class ShellState:
    primary: str = ""
    keys: list[str] = field(default_factory=list)
    mode: str = "LIVE"
    phase: str = ""
    aligned: bool = False
    fps: float = 0.0
    toast: str = ""
    align_title: str = ""
    align_detail: str = ""
    call_title: str = ""
    call_detail: str = ""
    call_visible: bool = False
    call_color: tuple[int, int, int] = (80, 170, 240)
    detect_on: bool = False
    goal_txt: str = ""
    extra: str = ""


def _bgr_to_texture(
    img: np.ndarray | None,
    tw: int,
    th: int,
    *,
    max_scale: float = MAX_SCALE,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Letterbox BGR into a fixed RGBA float texture.

    Upscale is capped at max_scale so tiny sources stay sharp-ish; leftover
    space is dark letterbox (not stretched mush).
    """
    meta = {"x0": 0.0, "y0": 0.0, "nw": float(tw), "nh": float(th), "sw": 1.0, "sh": 1.0}
    canvas = np.zeros((th, tw, 4), dtype=np.float32)
    canvas[..., :3] = 0.07
    canvas[..., 3] = 1.0
    if img is None or img.size == 0:
        return canvas, meta
    h, w = img.shape[:2]
    if h < 1 or w < 1:
        return canvas, meta
    scale = min(tw / w, th / h, max_scale)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 0.999 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    x0 = (tw - nw) // 2
    y0 = (th - nh) // 2
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    canvas[y0 : y0 + nh, x0 : x0 + nw, :3] = rgb
    canvas[y0 : y0 + nh, x0 : x0 + nw, 3] = 1.0
    meta.update(x0=float(x0), y0=float(y0), nw=float(nw), nh=float(nh), sw=float(w), sh=float(h))
    return canvas, meta


def _call_title_color(title: str) -> tuple[float, float, float, float]:
    t = (title or "").upper()
    if "GOAL" in t:
        return COL_OK
    if "WIDE" in t:
        return COL_BAD
    if "CHECK" in t or "NO DEPTH" in t or "NO CROSS" in t or "SHORT" in t or "POST" in t:
        return COL_WARN
    return COL_ACCENT


def _bgr_tuple_to_dpg(color: tuple[int, int, int]) -> tuple[float, float, float, float]:
    b, g, r = color
    return (r / 255.0, g / 255.0, b / 255.0, 1.0)


class HawkeyeShell:
    """Dear PyGui dual-cam shell used by live / from-pi."""

    def __init__(
        self,
        width: int = 1440,
        height: int = 900,
        *,
        title: str = "Hawkeye",
        cam_w: int = CAM_W,
        cam_h: int = CAM_H,
        call_w: int = CALL_W,
        call_h: int = CALL_H,
    ) -> None:
        self.viewport_w = int(width)
        self.viewport_h = int(height)
        self.title = title
        self.cam_w = int(cam_w)
        self.cam_h = int(cam_h)
        self.call_w = int(call_w)
        self.call_h = int(call_h)

        self._keys: list[int] = []
        self._mouse: list[MouseEvent] = []
        self._drag_side: str | None = None
        self._drag_last: tuple[int, int] | None = None
        self._down_pos: tuple[int, int] | None = None
        self._dragged = False

        self._tex_meta: dict[str, dict[str, float]] = {
            "L": {}, "R": {}, "CALL": {},
        }
        self._built = False
        self._page = "start"
        self._start_info: dict[str, Any] = {}
        self.state = ShellState()
        self._on_start: Callable[[], None] | None = None
        self._quit = False
        self._mod_keys = {
            int(x)
            for x in (
                getattr(dpg, "mvKey_LControl", None),
                getattr(dpg, "mvKey_RControl", None),
                getattr(dpg, "mvKey_LShift", None),
                getattr(dpg, "mvKey_RShift", None),
                getattr(dpg, "mvKey_LAlt", None),
                getattr(dpg, "mvKey_RAlt", None),
                getattr(dpg, "mvKey_Control", None),
                getattr(dpg, "mvKey_Shift", None),
                getattr(dpg, "mvKey_Alt", None),
            )
            if x is not None
        }

    # ── lifecycle ────────────────────────────────────────────────────────────

    def build(self, *, start_info: dict[str, Any] | None = None) -> None:
        if self._built:
            return
        self._start_info = dict(start_info or {})
        dpg.create_context()
        self._apply_theme()
        self._init_textures()
        self._build_ui()
        dpg.create_viewport(
            title=self.title,
            width=self.viewport_w,
            height=self.viewport_h,
            min_width=900,
            min_height=600,
        )
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("root", True)
        self._built = True
        self.show_start()

    def shutdown(self) -> None:
        if not self._built:
            return
        try:
            dpg.destroy_context()
        except Exception:
            pass
        self._built = False

    @property
    def running(self) -> bool:
        return self._built and (not self._quit) and dpg.is_dearpygui_running()

    def request_quit(self) -> None:
        self._quit = True

    def render(self) -> None:
        if self._built and dpg.is_dearpygui_running():
            self._poll_drag()
            dpg.render_dearpygui_frame()

    # ── pages ────────────────────────────────────────────────────────────────

    def show_start(self) -> None:
        self._page = "start"
        if dpg.does_item_exist("page_start"):
            dpg.show_item("page_start")
        if dpg.does_item_exist("page_main"):
            dpg.hide_item("page_main")

    def show_main(self) -> None:
        self._page = "main"
        if dpg.does_item_exist("page_start"):
            dpg.hide_item("page_start")
        if dpg.does_item_exist("page_main"):
            dpg.show_item("page_main")

    def set_on_start(self, cb: Callable[[], None]) -> None:
        self._on_start = cb

    # ── cameras / call ───────────────────────────────────────────────────────

    def set_cameras(
        self,
        left: np.ndarray | None,
        right: np.ndarray | None,
    ) -> None:
        if left is not None and left.size:
            buf, meta = _bgr_to_texture(left, self.cam_w, self.cam_h)
            self._tex_meta["L"] = meta
            if dpg.does_item_exist("tex_L"):
                dpg.set_value("tex_L", buf.ravel())
        if right is not None and right.size:
            buf, meta = _bgr_to_texture(right, self.cam_w, self.cam_h)
            self._tex_meta["R"] = meta
            if dpg.does_item_exist("tex_R"):
                dpg.set_value("tex_R", buf.ravel())

    def set_call_frame(self, frame: np.ndarray | None) -> None:
        if frame is None or frame.size == 0:
            return
        buf, meta = _bgr_to_texture(frame, self.call_w, self.call_h, max_scale=2.5)
        self._tex_meta["CALL"] = meta
        if dpg.does_item_exist("tex_CALL"):
            dpg.set_value("tex_CALL", buf.ravel())

    def show_call(
        self,
        title: str,
        detail: str = "",
        *,
        color: tuple[int, int, int] | None = None,
    ) -> None:
        self.state.call_visible = True
        self.state.call_title = title
        self.state.call_detail = detail
        if color is not None:
            self.state.call_color = color
        if dpg.does_item_exist("call_title"):
            dpg.set_value("call_title", title)
            dpg.configure_item(
                "call_title",
                color=_call_title_color(title)
                if color is None
                else _bgr_tuple_to_dpg(color),
            )
        if dpg.does_item_exist("call_detail"):
            dpg.set_value("call_detail", detail)
        if dpg.does_item_exist("call_win"):
            if not dpg.is_item_shown("call_win"):
                try:
                    vw = dpg.get_viewport_client_width()
                    vh = dpg.get_viewport_client_height()
                    dpg.set_item_pos(
                        "call_win",
                        (max(40, (vw - self.call_w) // 2), max(60, (vh - self.call_h) // 3)),
                    )
                except Exception:
                    pass
            dpg.show_item("call_win")

    def hide_call(self) -> None:
        self.state.call_visible = False
        if dpg.does_item_exist("call_win"):
            dpg.hide_item("call_win")

    # ── HUD ──────────────────────────────────────────────────────────────────

    def set_state(
        self,
        *,
        primary: str | None = None,
        keys: list[str] | None = None,
        mode: str | None = None,
        phase: str | None = None,
        aligned: bool | None = None,
        fps: float | None = None,
        toast: str | None = None,
        align_title: str | None = None,
        align_detail: str | None = None,
        detect_on: bool | None = None,
        goal_txt: str | None = None,
        extra: str | None = None,
    ) -> None:
        s = self.state
        if primary is not None:
            s.primary = primary
        if keys is not None:
            s.keys = list(keys)
        if mode is not None:
            s.mode = mode
        if phase is not None:
            s.phase = phase
        if aligned is not None:
            s.aligned = aligned
        if fps is not None:
            s.fps = fps
        if toast is not None:
            s.toast = toast
        if align_title is not None:
            s.align_title = align_title
        if align_detail is not None:
            s.align_detail = align_detail
        if detect_on is not None:
            s.detect_on = detect_on
        if goal_txt is not None:
            s.goal_txt = goal_txt
        if extra is not None:
            s.extra = extra
        self._sync_hud()

    def _sync_hud(self) -> None:
        s = self.state
        if not dpg.does_item_exist("hud_mode"):
            return
        dpg.set_value("hud_mode", s.mode or "LIVE")
        phase = s.phase or ("POSTS OK" if s.aligned else "LINE UP")
        dpg.set_value("hud_phase", phase)
        dpg.set_value("hud_detect", "WATCHING SHOTS" if s.detect_on else "VIEW ONLY")
        dpg.set_value("hud_posts", "POSTS OK" if s.aligned else "NEED ALIGN")
        dpg.set_value("hud_fps", f"{s.fps:.0f} fps")
        if s.goal_txt:
            dpg.set_value("hud_goal", s.goal_txt)
        status = s.toast if s.toast else s.primary
        dpg.set_value("hud_primary", status or "")
        dpg.set_value("hud_keys", "    ".join(s.keys) if s.keys else "")

        aligning = bool(s.align_title) or (s.mode or "").upper() == "ALIGN"
        if dpg.does_item_exist("align_strip"):
            if aligning:
                dpg.show_item("align_strip")
                dpg.set_value("align_title", s.align_title or "ALIGN")
                dpg.set_value("align_detail", s.align_detail or "")
            else:
                dpg.hide_item("align_strip")

        # Soft color cues
        det_col = COL_OK if s.detect_on else COL_MUTED
        posts_col = COL_OK if s.aligned else COL_WARN
        try:
            dpg.configure_item("hud_detect", color=det_col)
            dpg.configure_item("hud_posts", color=posts_col)
            dpg.configure_item(
                "hud_primary",
                color=COL_WARN if s.toast else COL_TEXT,
            )
        except Exception:
            pass

    # ── input ────────────────────────────────────────────────────────────────

    def poll_key(self) -> int:
        if self._keys:
            return key_to_ord(self._keys.pop(0))
        return 255

    def poll_mouse(self) -> list[MouseEvent]:
        evs = list(self._mouse)
        self._mouse.clear()
        return evs

    def viewport_size(self) -> tuple[int, int]:
        try:
            w = dpg.get_viewport_client_width()
            h = dpg.get_viewport_client_height()
            if w > 16 and h > 16:
                return int(w), int(h)
        except Exception:
            pass
        return self.viewport_w, self.viewport_h

    # ── build ────────────────────────────────────────────────────────────────

    def _init_textures(self) -> None:
        empty_l = np.zeros((self.cam_h, self.cam_w, 4), dtype=np.float32)
        empty_l[..., :3] = 0.07
        empty_l[..., 3] = 1.0
        empty_r = empty_l.copy()
        empty_c = np.zeros((self.call_h, self.call_w, 4), dtype=np.float32)
        empty_c[..., :3] = 0.07
        empty_c[..., 3] = 1.0
        with dpg.texture_registry(tag="tex_reg"):
            dpg.add_raw_texture(
                self.cam_w, self.cam_h, empty_l.ravel(),
                format=dpg.mvFormat_Float_rgba, tag="tex_L",
            )
            dpg.add_raw_texture(
                self.cam_w, self.cam_h, empty_r.ravel(),
                format=dpg.mvFormat_Float_rgba, tag="tex_R",
            )
            dpg.add_raw_texture(
                self.call_w, self.call_h, empty_c.ravel(),
                format=dpg.mvFormat_Float_rgba, tag="tex_CALL",
            )

    def _apply_theme(self) -> None:
        with dpg.theme() as theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_WindowBg, COL_BG)
                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, COL_PANEL)
                dpg.add_theme_color(dpg.mvThemeCol_PopupBg, COL_PANEL)
                dpg.add_theme_color(dpg.mvThemeCol_Border, (0.22, 0.23, 0.26, 1.0))
                dpg.add_theme_color(dpg.mvThemeCol_Text, COL_TEXT)
                dpg.add_theme_color(dpg.mvThemeCol_Button, COL_SOFT)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0.22, 0.24, 0.28, 1.0))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, COL_ACCENT)
                dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 10)
                dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 10)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 6)
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 16, 14)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 10, 8)
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 12, 7)
        dpg.bind_theme(theme)

        with dpg.theme(tag="theme_cta"):
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_color(dpg.mvThemeCol_Button, COL_ACCENT)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0.40, 0.75, 0.90, 1.0))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, COL_OK)
                dpg.add_theme_color(dpg.mvThemeCol_Text, (0.05, 0.06, 0.07, 1.0))

    def _build_ui(self) -> None:
        info = self._start_info
        ready = bool(info.get("plane_ready"))

        with dpg.window(tag="root", label="Hawkeye", no_title_bar=True, no_move=True):
            # ── START ─────────────────────────────────────────────────────
            with dpg.group(tag="page_start"):
                dpg.add_spacer(height=10)
                dpg.add_text("HAWKEYE")
                dpg.add_text(
                    "Goal-line stereo — line up the posts, then watch for the ball",
                    color=(150, 154, 162),
                )
                dpg.add_spacer(height=14)

                with dpg.group(horizontal=True):
                    with dpg.child_window(width=440, height=300, border=True):
                        dpg.add_text("SESSION", color=(100, 104, 112))
                        dpg.add_text(
                            "READY TO WATCH" if ready else "NEXT: LINE UP THE POSTS",
                            color=(120, 200, 140) if ready else (70, 170, 210),
                        )
                        dpg.add_spacer(height=8)
                        if ready:
                            steps = [
                                "1. Enter / Start = live dual cameras",
                                "2. D = watch for shots",
                                "3. A = re-line posts if yellow is off",
                                "4. Q = quit",
                            ]
                        else:
                            steps = [
                                "1. Start, then mark posts on live view",
                                "2. LEFT: far post BOTTOM, then TOP",
                                "3. RIGHT: same post BOTTOM, then TOP",
                                "4. Enter locks  |  D later watches shots",
                            ]
                        for line in steps:
                            dpg.add_text(line)
                        dpg.add_spacer(height=10)
                        dpg.add_text(
                            f"Mode  {info.get('mode_label', 'From Pi')}",
                            color=(150, 154, 162),
                        )

                    dpg.add_spacer(width=16)
                    with dpg.child_window(width=440, height=300, border=True):
                        dpg.add_text("RIG", color=(100, 104, 112))
                        rows = [
                            ("GOAL", str(info.get("goal_txt") or "-")),
                            (
                                "BASELINE",
                                f"{info['baseline_m']:.2f} m"
                                if info.get("baseline_m") is not None else "-",
                            ),
                            (
                                "BEHIND",
                                f"{info['behind_m'] * 100:.0f} cm"
                                if info.get("behind_m") is not None else "-",
                            ),
                            (
                                "H ANGLE",
                                f"{info['h_angle_deg']:+.0f} deg"
                                if info.get("h_angle_deg") is not None else "-",
                            ),
                            (
                                "V ANGLE",
                                f"{info['v_angle_deg']:.0f} deg up"
                                if info.get("v_angle_deg") is not None else "-",
                            ),
                            ("PLANE", "Locked" if ready else "Not set"),
                            ("MODEL", str(info.get("model_name") or "-")),
                        ]
                        for lab, val in rows:
                            with dpg.group(horizontal=True):
                                dpg.add_text(f"{lab:10}", color=(100, 104, 112))
                                dpg.add_text(val)

                dpg.add_spacer(height=12)
                with dpg.child_window(width=896, height=88, border=True):
                    dpg.add_text("CALLS", color=(100, 104, 112))
                    with dpg.group(horizontal=True):
                        with dpg.group():
                            dpg.add_text("GOAL     Ball crossed between the posts", color=(120, 200, 140))
                            dpg.add_text("WIDE     Crossed the plane outside posts", color=(240, 90, 90))
                        dpg.add_spacer(width=36)
                        with dpg.group():
                            dpg.add_text("NO DEPTH Ball not locked in both cams", color=(240, 170, 80))
                            dpg.add_text("NO CROSS Tracked, never reached plane", color=(240, 170, 80))

                dpg.add_spacer(height=16)
                btn = dpg.add_button(
                    label="  Start  ",
                    width=200,
                    height=42,
                    callback=self._cb_start,
                )
                dpg.bind_item_theme(btn, "theme_cta")
                dpg.add_text(
                    info.get("hint") or "Enter = start    Q = quit",
                    color=(100, 104, 112),
                )

            # ── MAIN ──────────────────────────────────────────────────────
            with dpg.group(tag="page_main", show=False):
                with dpg.group(horizontal=True):
                    dpg.add_text("HAWKEYE")
                    dpg.add_spacer(width=14)
                    dpg.add_text("LIVE", tag="hud_mode", color=(70, 170, 210))
                    dpg.add_spacer(width=10)
                    dpg.add_text("VIEW ONLY", tag="hud_phase", color=(150, 154, 162))
                    dpg.add_spacer(width=10)
                    dpg.add_text("VIEW ONLY", tag="hud_detect", color=(150, 154, 162))
                    dpg.add_spacer(width=10)
                    dpg.add_text("NEED ALIGN", tag="hud_posts", color=(240, 170, 80))
                    dpg.add_spacer(width=16)
                    dpg.add_text("0 fps", tag="hud_fps", color=(130, 210, 140))
                    dpg.add_spacer(width=12)
                    dpg.add_text("", tag="hud_goal", color=(100, 104, 112))

                with dpg.child_window(tag="align_strip", width=-1, height=56, border=True, show=False):
                    dpg.add_text("", tag="align_title", color=(70, 170, 210))
                    dpg.add_text("", tag="align_detail", color=(150, 154, 162))

                with dpg.group(horizontal=True):
                    with dpg.child_window(width=self.cam_w + 16, height=self.cam_h + 34, border=True):
                        dpg.add_text("LEFT", color=(100, 104, 112))
                        dpg.add_image("tex_L", tag="img_L", width=self.cam_w, height=self.cam_h)
                    with dpg.child_window(width=self.cam_w + 16, height=self.cam_h + 34, border=True):
                        dpg.add_text("RIGHT", color=(100, 104, 112))
                        dpg.add_image("tex_R", tag="img_R", width=self.cam_w, height=self.cam_h)

                dpg.add_spacer(height=4)
                dpg.add_text("Ready", tag="hud_primary")
                dpg.add_text("", tag="hud_keys", color=(150, 154, 162))

                with dpg.group(horizontal=True):
                    dpg.add_button(label="D  Watch", width=110, callback=lambda: self._push_key(ord("d")))
                    dpg.add_button(label="A  Re-line", width=110, callback=lambda: self._push_key(ord("a")))
                    dpg.add_button(label="I  Replay", width=100, callback=lambda: self._push_key(ord("i")))
                    dpg.add_button(label="Enter", width=80, callback=lambda: self._push_key(13))
                    dpg.add_button(label="Q  Quit", width=90, callback=self._cb_quit)

        with dpg.window(
            tag="call_win",
            label="Call",
            show=False,
            width=self.call_w + 36,
            height=self.call_h + 130,
            no_collapse=True,
            on_close=self._cb_call_closed,
        ):
            dpg.add_text("CALL", tag="call_title", color=(240, 170, 80))
            dpg.add_text("", tag="call_detail", color=(150, 154, 162))
            dpg.add_image("tex_CALL", tag="img_CALL", width=self.call_w, height=self.call_h)
            with dpg.group(horizontal=True):
                dpg.add_button(label="Close", width=110, callback=lambda: self._push_key(13))
                dpg.add_button(label="Replay", width=110, callback=lambda: self._push_key(ord("i")))

        with dpg.handler_registry():
            dpg.add_key_press_handler(callback=self._on_key)

    # ── callbacks / mouse ────────────────────────────────────────────────────

    def _push_key(self, code: int) -> None:
        self._keys.append(int(code))

    def _cb_start(self) -> None:
        self._push_key(13)
        if self._on_start:
            self._on_start()

    def _cb_quit(self) -> None:
        self._push_key(ord("q"))
        self.request_quit()

    def _cb_call_closed(self) -> None:
        if self.state.call_visible:
            self.state.call_visible = False
            self._push_key(13)

    def _on_key(self, sender, app_data) -> None:  # noqa: ARG002
        try:
            code = int(app_data)
        except (TypeError, ValueError):
            return
        if code in self._mod_keys:
            return
        self._keys.append(code)

    def _poll_drag(self) -> None:
        if self._page != "main":
            return
        if self.state.call_visible:
            try:
                if dpg.is_item_hovered("call_win") or dpg.is_item_focused("call_win"):
                    return
            except Exception:
                pass
        down = dpg.is_mouse_button_down(dpg.mvMouseButton_Left)
        if not down:
            if self._drag_side is not None:
                xy = self._drag_last or self._down_pos
                if xy is not None:
                    self._mouse.append(
                        MouseEvent(
                            side=self._drag_side, x=xy[0], y=xy[1],
                            kind="up", dragging=self._dragged,
                        )
                    )
            self._drag_side = None
            self._drag_last = None
            self._down_pos = None
            self._dragged = False
            return

        side = None
        xy = None
        for s in ("L", "R"):
            hit = self._mouse_to_frame(s)
            if hit is not None:
                side, xy = s, hit
                break
        if side is None or xy is None:
            return
        if self._drag_side is None:
            self._drag_side = side
            self._down_pos = xy
            self._drag_last = xy
            self._dragged = False
            self._mouse.append(MouseEvent(side=side, x=xy[0], y=xy[1], kind="down"))
            return
        if self._drag_last is not None:
            if abs(xy[0] - self._drag_last[0]) + abs(xy[1] - self._drag_last[1]) >= 2:
                self._dragged = True
                self._mouse.append(
                    MouseEvent(side=side, x=xy[0], y=xy[1], kind="drag", dragging=True)
                )
        self._drag_last = xy

    def _mouse_to_frame(self, side: str) -> tuple[int, int] | None:
        tag = f"img_{side}"
        if not dpg.does_item_exist(tag):
            return None
        try:
            min_x, min_y = dpg.get_item_rect_min(tag)
            max_x, max_y = dpg.get_item_rect_max(tag)
            mx, my = dpg.get_mouse_pos(local=False)
        except Exception:
            return None
        if not (min_x <= mx <= max_x and min_y <= my <= max_y):
            return None
        iw = max(1.0, max_x - min_x)
        ih = max(1.0, max_y - min_y)
        u = (mx - min_x) / iw
        v = (my - min_y) / ih
        tex_w = self.cam_w if side != "CALL" else self.call_w
        tex_h = self.cam_h if side != "CALL" else self.call_h
        tx, ty = u * tex_w, v * tex_h
        meta = self._tex_meta.get(side) or {}
        x0, y0 = meta.get("x0", 0.0), meta.get("y0", 0.0)
        nw, nh = meta.get("nw", tex_w), meta.get("nh", tex_h)
        sw, sh = meta.get("sw", tex_w), meta.get("sh", tex_h)
        if not (x0 <= tx < x0 + nw and y0 <= ty < y0 + nh):
            return None
        fx = int((tx - x0) * sw / max(nw, 1))
        fy = int((ty - y0) * sh / max(nh, 1))
        fx = max(0, min(int(sw) - 1, fx))
        fy = max(0, min(int(sh) - 1, fy))
        return fx, fy


def _build_key_map() -> dict[int, int]:
    m: dict[int, int] = {
        int(dpg.mvKey_Return): 13,
        int(dpg.mvKey_Escape): 27,
        int(dpg.mvKey_Back): 8,
        int(dpg.mvKey_Spacebar): ord(" "),
        int(dpg.mvKey_Left): 81,
        int(dpg.mvKey_Right): 83,
        int(dpg.mvKey_Up): 82,
        int(dpg.mvKey_Down): 84,
        int(dpg.mvKey_Minus): ord("-"),
        int(dpg.mvKey_Plus): ord("="),
        int(dpg.mvKey_Comma): ord(","),
        int(dpg.mvKey_Period): ord("."),
        int(dpg.mvKey_Open_Brace): ord("["),
        int(dpg.mvKey_Close_Brace): ord("]"),
        int(dpg.mvKey_Slash): ord("/"),
        int(dpg.mvKey_Backslash): ord("\\"),
    }
    for ch in "abcdefghijklmnopqrstuvwxyz":
        m[int(getattr(dpg, f"mvKey_{ch.upper()}"))] = ord(ch)
    for digit in range(10):
        m[int(getattr(dpg, f"mvKey_{digit}"))] = ord(str(digit))
    return m


_KEY_MAP = _build_key_map()


def key_to_ord(code: int) -> int:
    if 32 <= code < 127:
        return code
    return _KEY_MAP.get(code, code)
