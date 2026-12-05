"""
Dear PyGui shell for Hawkeye — clean dual-cam UI with Align clicks + Call panel.

Replaces OpenCV highgui for laptop operator apps (live / from-pi).
Camera overlays (posts, boxes) still draw on numpy frames; chrome is DPG widgets.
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
        "Dear PyGui is required for the Hawkeye UI. "
        "Install with:  pip install dearpygui"
    ) from exc


# ── Theme (dark, calm, no purple glow) ───────────────────────────────────────
COL_BG = (18 / 255, 18 / 255, 20 / 255, 1.0)
COL_PANEL = (28 / 255, 28 / 255, 32 / 255, 1.0)
COL_SOFT = (36 / 255, 36 / 255, 42 / 255, 1.0)
COL_TEXT = (0.95, 0.95, 0.96, 1.0)
COL_MUTED = (0.59, 0.60, 0.64, 1.0)
COL_FAINT = (0.39, 0.41, 0.44, 1.0)
COL_ACCENT = (70 / 255, 170 / 255, 210 / 255, 1.0)  # BGR accent → RGB-ish steel
COL_OK = (0.47, 0.78, 0.55, 1.0)
COL_WARN = (0.94, 0.67, 0.31, 1.0)
COL_BAD = (0.94, 0.35, 0.35, 1.0)
COL_PLAY = (0.51, 0.82, 0.55, 1.0)


def _bgr_to_rgba_float(img: np.ndarray, tw: int, th: int) -> np.ndarray:
    """Letterbox a BGR uint8 frame into a fixed RGBA float32 buffer (row-major)."""
    if img is None or img.size == 0:
        return np.zeros((th, tw, 4), dtype=np.float32)
    h, w = img.shape[:2]
    if h < 1 or w < 1:
        return np.zeros((th, tw, 4), dtype=np.float32)
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    canvas[:] = (18, 18, 20)
    x0 = (tw - nw) // 2
    y0 = (th - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    a = np.ones((th, tw, 1), dtype=np.float32)
    return np.concatenate([rgb, a], axis=2)


@dataclass
class MouseEvent:
    side: str  # "L" | "R" | "CALL"
    x: int  # pixel in source frame space
    y: int
    kind: str  # "down" | "up" | "drag"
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
    detect_on: bool = False
    goal_txt: str = ""
    extra: str = ""


class HawkeyeShell:
    """
    Single-viewport Dear PyGui app.

    Typical loop:
        shell = HawkeyeShell(1400, 900)
        shell.build()
        while shell.running:
            shell.set_cameras(left_bgr, right_bgr)
            shell.set_state(...)
            key = shell.poll_key()
            for ev in shell.poll_mouse():
                ...
            shell.render()
        shell.shutdown()
    """

    def __init__(
        self,
        width: int = 1440,
        height: int = 900,
        *,
        title: str = "Hawkeye",
        cam_w: int = 640,
        cam_h: int = 480,
        call_w: int = 960,
        call_h: int = 360,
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

        self._src_wh: dict[str, tuple[int, int]] = {
            "L": (cam_w, cam_h),
            "R": (cam_w, cam_h),
            "CALL": (call_w, call_h),
        }
        self._tex_buf: dict[str, np.ndarray] = {}
        self._built = False
        self._page = "start"  # start | main
        self.state = ShellState()
        self._on_start: Callable[[], None] | None = None
        self._quit = False
        self._suppress_call_close = False

    # ── lifecycle ────────────────────────────────────────────────────────────

    def build(self, *, start_info: dict[str, Any] | None = None) -> None:
        if self._built:
            return
        dpg.create_context()
        self._apply_theme()
        self._init_textures()
        self._build_ui(start_info or {})
        dpg.create_viewport(
            title=self.title,
            width=self.viewport_w,
            height=self.viewport_h,
            min_width=960,
            min_height=640,
        )
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("hawkeye_root", True)
        self._built = True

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
        return (
            self._built
            and (not self._quit)
            and dpg.is_dearpygui_running()
        )

    def request_quit(self) -> None:
        self._quit = True

    def render(self) -> None:
        if self._built and dpg.is_dearpygui_running():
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
            self._src_wh["L"] = (left.shape[1], left.shape[0])
            buf = _bgr_to_rgba_float(left, self.cam_w, self.cam_h)
            self._tex_buf["L"] = buf
            if dpg.does_item_exist("tex_L"):
                dpg.set_value("tex_L", buf.ravel())
        if right is not None and right.size:
            self._src_wh["R"] = (right.shape[1], right.shape[0])
            buf = _bgr_to_rgba_float(right, self.cam_w, self.cam_h)
            self._tex_buf["R"] = buf
            if dpg.does_item_exist("tex_R"):
                dpg.set_value("tex_R", buf.ravel())

    def set_call_frame(self, frame: np.ndarray | None) -> None:
        if frame is None or frame.size == 0:
            return
        self._src_wh["CALL"] = (frame.shape[1], frame.shape[0])
        buf = _bgr_to_rgba_float(frame, self.call_w, self.call_h)
        self._tex_buf["CALL"] = buf
        if dpg.does_item_exist("tex_CALL"):
            dpg.set_value("tex_CALL", buf.ravel())

    def show_call(self, title: str, detail: str = "") -> None:
        self.state.call_visible = True
        self.state.call_title = title
        self.state.call_detail = detail
        if dpg.does_item_exist("call_title"):
            dpg.set_value("call_title", title)
        if dpg.does_item_exist("call_detail"):
            dpg.set_value("call_detail", detail)
        if dpg.does_item_exist("call_panel"):
            # Center over the main viewport once when opening
            if not dpg.is_item_shown("call_panel"):
                try:
                    vw = dpg.get_viewport_client_width()
                    vh = dpg.get_viewport_client_height()
                    ww = self.call_w + 40
                    wh = self.call_h + 120
                    dpg.set_item_pos(
                        "call_panel",
                        (max(20, (vw - ww) // 2), max(40, (vh - wh) // 2)),
                    )
                except Exception:
                    pass
            dpg.show_item("call_panel")
            try:
                dpg.focus_item("call_panel")
            except Exception:
                pass

    def hide_call(self) -> None:
        self.state.call_visible = False
        if dpg.does_item_exist("call_panel"):
            # hide_item can fire on_close in some DPG builds — don't treat as Enter
            self._suppress_call_close = True
            try:
                dpg.hide_item("call_panel")
            finally:
                self._suppress_call_close = False

    # ── HUD state ────────────────────────────────────────────────────────────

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
        self._sync_widgets()

    def _sync_widgets(self) -> None:
        s = self.state
        if dpg.does_item_exist("hud_mode"):
            dpg.set_value("hud_mode", s.mode)
        if dpg.does_item_exist("hud_phase"):
            dpg.set_value("hud_phase", s.phase or ("POSTS OK" if s.aligned else "LINE UP"))
        if dpg.does_item_exist("hud_fps"):
            dpg.set_value("hud_fps", f"{s.fps:.0f} fps")
        if dpg.does_item_exist("hud_detect"):
            dpg.set_value(
                "hud_detect",
                "WATCHING SHOTS" if s.detect_on else "VIEW ONLY",
            )
        if dpg.does_item_exist("hud_goal") and s.goal_txt:
            dpg.set_value("hud_goal", s.goal_txt)
        if dpg.does_item_exist("hud_primary"):
            dpg.set_value("hud_primary", s.primary)
        if dpg.does_item_exist("hud_keys"):
            dpg.set_value("hud_keys", "   ".join(s.keys))
        if dpg.does_item_exist("hud_toast"):
            dpg.set_value("hud_toast", s.toast)
            if s.toast:
                dpg.show_item("hud_toast")
            else:
                dpg.hide_item("hud_toast")
        if dpg.does_item_exist("align_strip"):
            if s.align_title or s.mode.upper() == "ALIGN":
                dpg.show_item("align_strip")
                if dpg.does_item_exist("align_title"):
                    dpg.set_value("align_title", s.align_title)
                if dpg.does_item_exist("align_detail"):
                    dpg.set_value("align_detail", s.align_detail)
            else:
                dpg.hide_item("align_strip")
        if dpg.does_item_exist("hud_extra") and s.extra is not None:
            dpg.set_value("hud_extra", s.extra)

    # ── input ────────────────────────────────────────────────────────────────

    def poll_key(self) -> int:
        """Pop one keycode (ord-style) or 255 if none."""
        if self._keys:
            return key_to_ord(self._keys.pop(0))
        return 255

    def poll_mouse(self) -> list[MouseEvent]:
        """Clicks plus optional drag events while LMB held over a camera."""
        self._poll_drag()
        evs = list(self._mouse)
        self._mouse.clear()
        return evs

    def _poll_drag(self) -> None:
        """Track LMB on L/R cameras → down / drag / up (click if no drag)."""
        down = dpg.is_mouse_button_down(dpg.mvMouseButton_Left)
        if not down:
            if self._drag_side is not None:
                xy = self._drag_last or self._down_pos
                if xy is not None:
                    self._mouse.append(
                        MouseEvent(
                            side=self._drag_side,
                            x=xy[0],
                            y=xy[1],
                            kind="up",
                            dragging=self._dragged,
                        )
                    )
            self._drag_side = None
            self._drag_last = None
            self._down_pos = None
            self._dragged = False
            return
        # Don't steal clicks from the floating Call window or start page
        if self._page != "main":
            return
        if self.state.call_visible and dpg.does_item_exist("call_panel"):
            try:
                if dpg.is_item_hovered("call_panel") or dpg.is_item_focused("call_panel"):
                    return
            except Exception:
                pass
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
            self._mouse.append(
                MouseEvent(side=side, x=xy[0], y=xy[1], kind="down", dragging=False)
            )
            return
        if self._drag_last is not None:
            if abs(xy[0] - self._drag_last[0]) + abs(xy[1] - self._drag_last[1]) >= 2:
                self._dragged = True
                self._mouse.append(
                    MouseEvent(side=side, x=xy[0], y=xy[1], kind="drag", dragging=True)
                )
        self._drag_last = xy

    def viewport_size(self) -> tuple[int, int]:
        try:
            w = dpg.get_viewport_client_width()
            h = dpg.get_viewport_client_height()
            if w > 16 and h > 16:
                return int(w), int(h)
        except Exception:
            pass
        return self.viewport_w, self.viewport_h

    # ── internals ────────────────────────────────────────────────────────────

    def _init_textures(self) -> None:
        empty_l = np.zeros((self.cam_h, self.cam_w, 4), dtype=np.float32)
        empty_r = empty_l.copy()
        empty_c = np.zeros((self.call_h, self.call_w, 4), dtype=np.float32)
        empty_l[..., :3] = 0.07
        empty_l[..., 3] = 1.0
        empty_r[:] = empty_l
        empty_c[..., :3] = 0.07
        empty_c[..., 3] = 1.0
        self._tex_buf = {"L": empty_l, "R": empty_r, "CALL": empty_c}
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
                dpg.add_theme_color(dpg.mvThemeCol_Border, (0.20, 0.21, 0.24, 1.0))
                dpg.add_theme_color(dpg.mvThemeCol_Text, COL_TEXT)
                dpg.add_theme_color(dpg.mvThemeCol_Button, COL_SOFT)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0.22, 0.24, 0.28, 1.0))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, COL_ACCENT)
                dpg.add_theme_color(dpg.mvThemeCol_FrameBg, COL_SOFT)
                dpg.add_theme_color(dpg.mvThemeCol_Header, COL_SOFT)
                dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered, (0.22, 0.24, 0.28, 1.0))
                dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 8)
                dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 8)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 6)
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 14, 12)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 10, 8)
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 10, 6)
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 6)
        dpg.bind_theme(theme)

        with dpg.theme(tag="theme_cta"):
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_color(dpg.mvThemeCol_Button, COL_ACCENT)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0.35, 0.72, 0.90, 1.0))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, COL_OK)
                dpg.add_theme_color(dpg.mvThemeCol_Text, (0.05, 0.06, 0.07, 1.0))

    def _build_ui(self, info: dict[str, Any]) -> None:
        with dpg.window(tag="hawkeye_root", label="Hawkeye", no_title_bar=True, no_move=True):
            # ── START PAGE ────────────────────────────────────────────────
            with dpg.child_window(tag="page_start", width=-1, height=-1, border=False):
                dpg.add_spacer(height=18)
                dpg.add_text("HAWKEYE", tag="start_brand")
                dpg.add_text(
                    "Goal-line stereo  -  line up posts, then watch for the ball",
                    color=(150, 154, 162),
                )
                dpg.add_spacer(height=16)

                with dpg.group(horizontal=True):
                    with dpg.child_window(width=420, height=280, border=True):
                        dpg.add_text("SESSION", color=(100, 104, 112))
                        ready = bool(info.get("plane_ready"))
                        dpg.add_text(
                            "READY TO WATCH" if ready else "NEXT: LINE UP THE POSTS",
                            color=(120, 200, 140) if ready else (70, 170, 210),
                        )
                        dpg.add_spacer(height=6)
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
                        dpg.add_spacer(height=8)
                        dpg.add_text(
                            f"Mode  {info.get('mode_label', 'From Pi')}",
                            color=(150, 154, 162),
                        )

                    dpg.add_spacer(width=16)
                    with dpg.child_window(width=420, height=280, border=True):
                        dpg.add_text("RIG / ANGLES", color=(100, 104, 112))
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
                            (
                                "PLANE",
                                "Locked" if info.get("plane_ready") else "Not set",
                            ),
                            ("MODEL", str(info.get("model_name") or "-")),
                        ]
                        for lab, val in rows:
                            with dpg.group(horizontal=True):
                                dpg.add_text(f"{lab:10}", color=(100, 104, 112))
                                dpg.add_text(val)

                dpg.add_spacer(height=14)
                with dpg.child_window(width=856, height=90, border=True):
                    dpg.add_text("WHAT THE CALLS MEAN", color=(100, 104, 112))
                    with dpg.group(horizontal=True):
                        with dpg.group():
                            dpg.add_text("GOAL     Ball crossed between the posts", color=(120, 200, 140))
                            dpg.add_text("WIDE     Crossed the plane outside posts", color=(240, 90, 90))
                        dpg.add_spacer(width=40)
                        with dpg.group():
                            dpg.add_text("NO DEPTH Ball not locked in both cams", color=(240, 170, 80))
                            dpg.add_text("NO CROSS Tracked, never reached plane", color=(240, 170, 80))

                dpg.add_spacer(height=18)
                btn = dpg.add_button(
                    label="  Start  ",
                    width=200,
                    height=42,
                    callback=self._cb_start,
                )
                dpg.bind_item_theme(btn, "theme_cta")
                dpg.add_text(
                    info.get("hint")
                    or "Enter = start   |   Q = quit",
                    color=(100, 104, 112),
                )

            # ── MAIN PAGE ─────────────────────────────────────────────────
            with dpg.child_window(tag="page_main", width=-1, height=-1, border=False, show=False):
                # Top bar
                with dpg.group(horizontal=True):
                    dpg.add_text("HAWKEYE", color=(242, 242, 245))
                    dpg.add_spacer(width=12)
                    dpg.add_text("LIVE", tag="hud_mode", color=(70, 170, 210))
                    dpg.add_spacer(width=10)
                    dpg.add_text("VIEW ONLY", tag="hud_phase", color=(150, 154, 162))
                    dpg.add_spacer(width=10)
                    dpg.add_text("VIEW ONLY", tag="hud_detect", color=(150, 154, 162))
                    dpg.add_spacer(width=10)
                    dpg.add_text("", tag="hud_goal", color=(100, 104, 112))
                    dpg.add_spacer(width=20)
                    dpg.add_text("0 fps", tag="hud_fps", color=(130, 210, 140))
                    dpg.add_spacer(width=12)
                    dpg.add_text("", tag="hud_extra", color=(100, 104, 112))

                dpg.add_spacer(height=4)
                # Align strip (hidden unless Align)
                with dpg.child_window(tag="align_strip", height=52, border=True, show=False):
                    dpg.add_text("", tag="align_title", color=(70, 170, 210))
                    dpg.add_text("", tag="align_detail", color=(150, 154, 162))

                # Dual cameras — large
                with dpg.group(horizontal=True, tag="cam_row"):
                    with dpg.child_window(tag="cam_L_wrap", width=self.cam_w + 16, height=self.cam_h + 36, border=True):
                        dpg.add_text("LEFT", color=(100, 104, 112))
                        dpg.add_image("tex_L", tag="img_L")
                    with dpg.child_window(tag="cam_R_wrap", width=self.cam_w + 16, height=self.cam_h + 36, border=True):
                        dpg.add_text("RIGHT", color=(100, 104, 112))
                        dpg.add_image("tex_R", tag="img_R")

                dpg.add_spacer(height=6)
                dpg.add_text("", tag="hud_toast", color=(240, 170, 80), show=False)
                dpg.add_text("Ready", tag="hud_primary", color=(242, 242, 245))
                dpg.add_text("", tag="hud_keys", color=(150, 154, 162))

                # Action row
                with dpg.group(horizontal=True):
                    dpg.add_button(label="D  Watch shots", width=130, callback=lambda: self._push_key(ord("d")))
                    dpg.add_button(label="A  Re-line", width=110, callback=lambda: self._push_key(ord("a")))
                    dpg.add_button(label="I  Replay", width=100, callback=lambda: self._push_key(ord("i")))
                    dpg.add_button(label="Enter", width=80, callback=lambda: self._push_key(13))
                    dpg.add_button(label="Q  Quit", width=90, callback=self._cb_quit)

        # Floating Call window — keeps dual cams full-size when a call pops
        with dpg.window(
            tag="call_panel",
            label="Call",
            show=False,
            width=self.call_w + 40,
            height=self.call_h + 120,
            no_collapse=True,
            on_close=self._cb_call_closed,
        ):
            dpg.add_text("CALL", tag="call_title", color=(240, 170, 80))
            dpg.add_text("", tag="call_detail", color=(150, 154, 162))
            dpg.add_image("tex_CALL", tag="img_CALL")
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Close Call",
                    width=120,
                    callback=lambda: self._push_key(13),
                )
                dpg.add_button(
                    label="Replay",
                    width=100,
                    callback=lambda: self._push_key(ord("i")),
                )

        with dpg.handler_registry():
            dpg.add_key_press_handler(callback=self._on_key)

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
        """X on Call window → same as Enter (close call / back to watch)."""
        if self._suppress_call_close:
            return
        self.state.call_visible = False
        self._push_key(13)

    def _on_key(self, sender, app_data) -> None:  # noqa: ARG002
        try:
            code = int(app_data)
        except (TypeError, ValueError):
            return
        if code in (dpg.mvKey_Control, dpg.mvKey_Shift, dpg.mvKey_Alt):
            return
        self._keys.append(code)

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
        iw = max(1.0, max_x - min_x)
        ih = max(1.0, max_y - min_y)
        if not (min_x <= mx <= max_x and min_y <= my <= max_y):
            return None
        # Position inside letterboxed texture
        u = (mx - min_x) / iw
        v = (my - min_y) / ih
        tex_w = self.cam_w if side != "CALL" else self.call_w
        tex_h = self.cam_h if side != "CALL" else self.call_h
        tx, ty = u * tex_w, v * tex_h
        src_w, src_h = self._src_wh.get(side, (tex_w, tex_h))
        # Invert letterbox
        scale = min(tex_w / max(src_w, 1), tex_h / max(src_h, 1))
        nw, nh = src_w * scale, src_h * scale
        x0 = (tex_w - nw) / 2.0
        y0 = (tex_h - nh) / 2.0
        if not (x0 <= tx < x0 + nw and y0 <= ty < y0 + nh):
            return None
        fx = int((tx - x0) / scale)
        fy = int((ty - y0) / scale)
        fx = max(0, min(src_w - 1, fx))
        fy = max(0, min(src_h - 1, fy))
        return fx, fy


def _build_key_map() -> dict[int, int]:
    """Dear PyGui 2 mvKey_* → ord()-style codes the apps already use."""
    m: dict[int, int] = {
        int(dpg.mvKey_Return): 13,
        int(dpg.mvKey_Escape): 27,
        int(dpg.mvKey_Back): 8,
        int(dpg.mvKey_Spacebar): ord(" "),
        int(dpg.mvKey_Left): 81,   # OpenCV-compatible left
        int(dpg.mvKey_Right): 83,  # OpenCV-compatible right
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
    """Normalize Dear PyGui key codes (or raw ord values from buttons)."""
    if 32 <= code < 127:
        return code
    return _KEY_MAP.get(code, code)
