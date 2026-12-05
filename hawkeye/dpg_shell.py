"""
Hawkeye operator UI — simple OpenCV dual-cam shell.

Layout:
  [ top chips ]
  [ align strip  — Align only ]
  [ LEFT cam | RIGHT cam ]   ← upscaled for readability
  [ status + keys ]

Optional second window: Hawkeye Call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

from hawkeye import ui
from hawkeye.app_common import WINDOW, open_main_window, window_client_size


CALL_WINDOW = "Hawkeye Call"
GAP = 6
LABEL_H = 22


@dataclass
class MouseEvent:
    side: str  # "L" | "R"
    x: int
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
    call_color: tuple[int, int, int] = ui.WARN
    detect_on: bool = False
    goal_txt: str = ""
    extra: str = ""


def _blank(w: int, h: int, label: str = "") -> np.ndarray:
    img = np.zeros((max(1, h), max(1, w), 3), dtype=np.uint8)
    img[:] = ui.BG
    if label:
        tw, _ = ui._text_size(label, 0.6, 1)
        ui._text(img, label, ((w - tw) // 2, h // 2), 0.6, ui.MUTED, 1)
    return img


def _scale_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h < 1 or w < 1 or target_h < 1:
        return _blank(320, max(1, target_h))
    if h == target_h:
        return img
    nw = max(1, int(round(w * (target_h / float(h)))))
    interp = cv2.INTER_AREA if target_h < h else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, target_h), interpolation=interp)


def _call_title_color(title: str) -> tuple[int, int, int]:
    t = (title or "").upper()
    if "GOAL" in t:
        return ui.GOAL
    if "WIDE" in t:
        return ui.WIDE
    if "POST" in t:
        return ui.WARN
    if "NO DEPTH" in t or "NO 3D" in t or "NO CROSS" in t or "SHORT" in t:
        return ui.WARN
    if "CHECK" in t:
        return ui.WARN
    return ui.ACCENT


class HawkeyeShell:
    """
    Minimal dual-camera UI.

        shell = HawkeyeShell(1400, 900)
        shell.build(start_info={...})
        while shell.running:
            shell.set_cameras(l, r)
            shell.set_state(...)
            shell.render()
            key = shell.poll_key()
            for ev in shell.poll_mouse():
                ...
        shell.shutdown()
    """

    def __init__(
        self,
        width: int = 1440,
        height: int = 900,
        *,
        title: str = WINDOW,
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

        self._left: np.ndarray | None = None
        self._right: np.ndarray | None = None
        self._call_frame: np.ndarray | None = None
        self._display: np.ndarray | None = None
        self._layout: dict[str, float | int] | None = None

        self._built = False
        self._page = "start"
        self._start_info: dict[str, Any] = {}
        self.state = ShellState()
        self._on_start: Callable[[], None] | None = None
        self._quit = False
        self._call_open = False
        self._sized_main = False

    # ── lifecycle ────────────────────────────────────────────────────────────

    def build(self, *, start_info: dict[str, Any] | None = None) -> None:
        if self._built:
            return
        self._start_info = dict(start_info or {})
        open_main_window(self.viewport_w, self.viewport_h, name=self.title)
        cv2.setMouseCallback(self.title, self._on_mouse)
        self._built = True

    def shutdown(self) -> None:
        if not self._built:
            return
        for name in (self.title, CALL_WINDOW):
            try:
                cv2.destroyWindow(name)
            except cv2.error:
                pass
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except cv2.error:
            pass
        self._built = False
        self._call_open = False

    @property
    def running(self) -> bool:
        if not self._built or self._quit:
            return False
        try:
            prop = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE)
            if prop < 1:
                return False
        except cv2.error:
            return False
        return True

    def request_quit(self) -> None:
        self._quit = True

    def render(self) -> None:
        if not self._built:
            return
        if self._page == "start":
            frame = self._draw_start()
            self._layout = None
        else:
            frame = self._draw_main()
            if not self._sized_main:
                try:
                    cv2.resizeWindow(
                        self.title,
                        min(self.viewport_w, max(960, frame.shape[1] + 40)),
                        min(self.viewport_h, max(640, frame.shape[0] + 60)),
                    )
                except cv2.error:
                    pass
                self._sized_main = True

        self._display = frame
        cv2.imshow(self.title, frame)
        if self.state.call_visible and self._call_frame is not None:
            self._paint_call()

        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            self._keys.append(int(key))

    # ── pages ────────────────────────────────────────────────────────────────

    def show_start(self) -> None:
        self._page = "start"

    def show_main(self) -> None:
        self._page = "main"

    def set_on_start(self, cb: Callable[[], None]) -> None:
        self._on_start = cb

    # ── cameras / call ───────────────────────────────────────────────────────

    def set_cameras(
        self,
        left: np.ndarray | None,
        right: np.ndarray | None,
    ) -> None:
        self._left = left
        self._right = right

    def set_call_frame(self, frame: np.ndarray | None) -> None:
        self._call_frame = frame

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
        self.state.call_color = color or _call_title_color(title)
        if not self._call_open:
            cv2.namedWindow(CALL_WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(CALL_WINDOW, self.call_w, self.call_h + 90)
            try:
                cv2.moveWindow(CALL_WINDOW, 120, 80)
                cv2.setWindowProperty(CALL_WINDOW, cv2.WND_PROP_TOPMOST, 1)
            except cv2.error:
                pass
            self._call_open = True

    def hide_call(self) -> None:
        self.state.call_visible = False
        if self._call_open:
            try:
                cv2.destroyWindow(CALL_WINDOW)
            except cv2.error:
                pass
            self._call_open = False
            self._call_frame = None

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

    # ── input ────────────────────────────────────────────────────────────────

    def poll_key(self) -> int:
        if self._keys:
            return int(self._keys.pop(0))
        return 255

    def poll_mouse(self) -> list[MouseEvent]:
        evs = list(self._mouse)
        self._mouse.clear()
        return evs

    def viewport_size(self) -> tuple[int, int]:
        size = window_client_size(self.title)
        if size is not None:
            return size
        return self.viewport_w, self.viewport_h

    # ── draw ─────────────────────────────────────────────────────────────────

    def _draw_start(self) -> np.ndarray:
        info = self._start_info
        w, h = self.viewport_size()
        start = ui.StartInfo(
            source_l="",
            source_r="",
            model_name=str(info.get("model_name") or "-"),
            plane_ready=bool(info.get("plane_ready")),
            video_mode=False,
            ae_on=False,
            imgsz=640,
            goal_txt=str(info.get("goal_txt") or ""),
            mode_label=str(info.get("mode_label") or ""),
            hint=str(info.get("hint") or "Enter = start   |   Q = quit"),
            baseline_m=info.get("baseline_m"),
            behind_m=info.get("behind_m"),
            h_angle_deg=info.get("h_angle_deg"),
            v_angle_deg=info.get("v_angle_deg"),
            rotate_deg=info.get("rotate_deg"),
        )
        return ui.draw_start_screen(w, h, start, now=time.time())

    def _prep_cam(self, img: np.ndarray | None, label: str) -> tuple[np.ndarray, int, int]:
        """Fit a camera frame into cam_w x cam_h (upscale small Pi JPEGs)."""
        if img is None or img.size == 0:
            blank = _blank(self.cam_w, self.cam_h, label)
            return blank, blank.shape[1], blank.shape[0]
        src_h, src_w = img.shape[:2]
        # Fit inside cam_w x cam_h (upscales small Pi JPEGs, downscales big cams)
        scale = min(self.cam_w / max(src_w, 1), self.cam_h / max(src_h, 1))
        dw = max(1, int(round(src_w * scale)))
        dh = max(1, int(round(src_h * scale)))
        if dw == src_w and dh == src_h:
            return img, src_w, src_h
        interp = cv2.INTER_AREA if scale < 0.999 else cv2.INTER_LINEAR
        return cv2.resize(img, (dw, dh), interpolation=interp), src_w, src_h

    def _draw_main(self) -> np.ndarray:
        s = self.state
        left_d, src_w_l, src_h_l = self._prep_cam(self._left, "LEFT")
        right_d, src_w_r, src_h_r = self._prep_cam(self._right, "RIGHT")

        # Match panel heights
        th = max(left_d.shape[0], right_d.shape[0])
        left_d = _scale_to_height(left_d, th)
        right_d = _scale_to_height(right_d, th)

        # Cam panels with small labels
        panel_h = LABEL_H + th
        left_panel = np.zeros((panel_h, left_d.shape[1], 3), dtype=np.uint8)
        right_panel = np.zeros((panel_h, right_d.shape[1], 3), dtype=np.uint8)
        left_panel[:] = ui.BG_ELEV
        right_panel[:] = ui.BG_ELEV
        ui._text(left_panel, "LEFT", (10, 16), 0.40, ui.FAINT, 1)
        ui._text(right_panel, "RIGHT", (10, 16), 0.40, ui.FAINT, 1)
        left_panel[LABEL_H:] = left_d
        right_panel[LABEL_H:] = right_d

        pair_w = left_panel.shape[1] + GAP + right_panel.shape[1]
        pair_h = panel_h
        pair = np.zeros((pair_h, pair_w, 3), dtype=np.uint8)
        pair[:] = ui.BG
        pair[:, : left_panel.shape[1]] = left_panel
        pair[:, left_panel.shape[1] + GAP :] = right_panel
        split_x = left_panel.shape[1]

        top_h = 40
        aligning = bool(s.align_title) or s.mode.upper() == "ALIGN"
        align_h = 50 if aligning else 0
        bot_h = 56
        out_h = top_h + align_h + pair_h + bot_h
        out = np.zeros((out_h, pair_w, 3), dtype=np.uint8)
        out[:] = ui.BG

        # ── Top bar (chips) ───────────────────────────────────────────────
        bar = out[:top_h]
        bar[:] = ui.BG_ELEV
        cv2.line(out, (0, top_h - 1), (pair_w - 1, top_h - 1), ui.LINE, 1)

        ui._text(bar, "HAWKEYE", (12, 26), 0.48, ui.TEXT, 1)
        brand_w, _ = ui._text_size("HAWKEYE", 0.48, 1)
        x = 12 + brand_w + 14

        mode_name = s.mode.upper() if s.mode else "LIVE"
        mode_col = ui.mode_color(mode_name if mode_name != "LIVE" else "PLAY")
        x = ui._chip(bar, x, 8, mode_name, fg=mode_col, border=mode_col, scale=0.34) + 8

        phase = s.phase or ("POSTS OK" if s.aligned else "LINE UP")
        if phase and phase.upper() != mode_name:
            phase_col = ui.mode_color(phase)
            if phase.upper() in ("VIEW ONLY", "LINE UP"):
                phase_col = ui.WARN
            if phase.upper() in ("WATCHING", "POSTS OK"):
                phase_col = ui.PLAY
            if phase.upper() in ("CHECKING", "CALL"):
                phase_col = ui.WARN
            x = ui._chip(bar, x, 8, phase, fg=phase_col, border=ui.LINE, scale=0.32) + 8

        detect = "WATCHING SHOTS" if s.detect_on else "VIEW ONLY"
        det_col = ui.PLAY if s.detect_on else ui.MUTED
        x = ui._chip(bar, x, 8, detect, fg=det_col, border=ui.LINE, scale=0.32) + 8

        if s.aligned:
            x = ui._chip(bar, x, 8, "POSTS OK", fg=ui.OK, border=ui.OK, scale=0.32) + 8
        else:
            x = ui._chip(bar, x, 8, "NEED ALIGN", fg=ui.WARN, border=ui.WARN, scale=0.32) + 8

        fps_s = f"{s.fps:.0f} fps"
        fw, _ = ui._text_size(fps_s, 0.40, 1)
        fps_col = ui.PLAY if s.fps >= 12 else ui.WARN
        ui._text(bar, fps_s, (pair_w - 14 - fw, 26), 0.40, fps_col, 1)

        if s.goal_txt and x < pair_w - fw - 160:
            short_goal = s.goal_txt[:28]
            ui._text(bar, short_goal, (x + 4, 26), 0.34, ui.FAINT, 1)

        y = top_h

        # ── Align strip ───────────────────────────────────────────────────
        if align_h:
            strip = out[y : y + align_h]
            strip[:] = ui.BG_SOFT
            cv2.rectangle(out, (0, y), (pair_w - 1, y + align_h - 1), ui.ACCENT, 1)
            title = s.align_title or "ALIGN"
            detail = s.align_detail or ""
            ui._text(strip, title, (14, 20), 0.50, ui.ACCENT, 1)
            if detail:
                ui._text(strip, detail, (14, 40), 0.38, ui.MUTED, 1)
            # Step dots: L-bot, L-top, R-bot, R-top
            steps_done = 0
            if "locked" in title.lower() or "drag" in title.lower():
                steps_done = 4
            elif title.startswith("R:") and "TOP" in title.upper():
                steps_done = 3
            elif title.startswith("R:"):
                steps_done = 2
            elif title.startswith("L:") and "TOP" in title.upper():
                steps_done = 1
            else:
                steps_done = 0
            for i in range(4):
                cx = pair_w - 14 - (4 - i) * 16
                col = ui.OK if i < steps_done else ui.LINE
                cv2.circle(strip, (cx, 24), 5, col, -1, cv2.LINE_AA)
            y += align_h

        pair_y0 = y
        out[pair_y0 : pair_y0 + pair_h] = pair

        # ── Bottom dock ───────────────────────────────────────────────────
        dock = out[pair_y0 + pair_h :]
        dock[:] = ui.BG_ELEV
        cv2.line(
            out,
            (0, pair_y0 + pair_h),
            (pair_w - 1, pair_y0 + pair_h),
            ui.LINE,
            1,
        )

        if s.toast:
            ui._text(dock, s.toast, (14, 22), 0.48, ui.WARN, 1)
        else:
            primary = s.primary or "Ready"
            # Clip long primary to dock width
            while primary and ui._text_size(primary, 0.46, 1)[0] > pair_w - 28:
                primary = primary[:-1]
            if primary != (s.primary or "") and len(primary) > 3:
                primary = primary[:-3] + "..."
            ui._text(dock, primary, (14, 22), 0.46, ui.TEXT, 1)

        keys = s.keys or ["D watch", "A align", "Q quit"]
        kx = 14
        for chip in keys[:6]:
            kx = ui._chip(
                dock, kx, 30, chip,
                fg=ui.MUTED, border=ui.LINE, fill=ui.BG, scale=0.30,
            ) + 8
            if kx > pair_w - 40:
                break

        # Click map: camera pixels under the labeled panels
        self._layout = {
            "pair_y0": pair_y0 + LABEL_H,  # clicks only on image, not label
            "pair_h": th,
            "split_x": split_x,
            "src_w": pair_w,
            "src_h": out_h,
            "img_w": src_w_l,
            "img_h": src_h_l,
            "img_w_r": src_w_r,
            "img_h_r": src_h_r,
            "left_w": left_d.shape[1],
            "gap": GAP,
            "disp_h": out_h,
            "disp_w": pair_w,
        }
        return out

    def _paint_call(self) -> None:
        frame = self._call_frame
        if frame is None:
            return
        title = self.state.call_title or "CALL"
        detail = self.state.call_detail or ""
        color = self.state.call_color or ui.WARN

        # Fit call frame into a readable width
        h, w = frame.shape[:2]
        target_w = max(self.call_w, 640)
        if w > target_w * 1.4 or w < target_w * 0.6:
            scale = target_w / max(w, 1)
            frame = cv2.resize(
                frame,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
            )
            h, w = frame.shape[:2]

        head = 64
        canvas = np.zeros((h + head, w, 3), dtype=np.uint8)
        canvas[:] = ui.BG
        canvas[:head] = ui.BG_ELEV
        cv2.rectangle(canvas, (0, 0), (w - 1, head - 1), color, 2)
        ui._text(canvas, title, (16, 28), 0.70, color, 2)
        if detail:
            ui._text(canvas, detail, (16, 52), 0.42, ui.MUTED, 1)
        tip = "Enter closes   ·   I replay"
        tw, _ = ui._text_size(tip, 0.34, 1)
        ui._text(canvas, tip, (w - 16 - tw, 52), 0.34, ui.FAINT, 1)
        canvas[head:] = frame
        try:
            cv2.imshow(CALL_WINDOW, canvas)
        except cv2.error:
            self._call_open = False
            self.state.call_visible = False

    # ── mouse ────────────────────────────────────────────────────────────────

    def _on_mouse(self, event: int, x: int, y: int, flags: int, _param: Any) -> None:
        if self._page != "main" or self._layout is None or self._display is None:
            return
        mapped = self._map_click(x, y)
        if mapped is None:
            if event == cv2.EVENT_LBUTTONUP and self._drag_side is not None:
                xy = self._drag_last or self._down_pos
                if xy is not None:
                    self._mouse.append(
                        MouseEvent(
                            side=self._drag_side,
                            x=xy[0], y=xy[1],
                            kind="up", dragging=self._dragged,
                        )
                    )
                self._clear_drag()
            return

        side, fx, fy = mapped
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drag_side = side
            self._down_pos = (fx, fy)
            self._drag_last = (fx, fy)
            self._dragged = False
            self._mouse.append(MouseEvent(side=side, x=fx, y=fy, kind="down"))
        elif event == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_LBUTTON):
            if self._drag_side is None:
                self._drag_side = side
                self._down_pos = (fx, fy)
            if self._drag_last is not None:
                if abs(fx - self._drag_last[0]) + abs(fy - self._drag_last[1]) >= 2:
                    self._dragged = True
                    self._mouse.append(
                        MouseEvent(side=side, x=fx, y=fy, kind="drag", dragging=True)
                    )
            self._drag_last = (fx, fy)
        elif event == cv2.EVENT_LBUTTONUP:
            if self._drag_side is not None:
                self._mouse.append(
                    MouseEvent(
                        side=self._drag_side,
                        x=fx, y=fy,
                        kind="up", dragging=self._dragged,
                    )
                )
            self._clear_drag()

    def _clear_drag(self) -> None:
        self._drag_side = None
        self._drag_last = None
        self._down_pos = None
        self._dragged = False

    def _map_click(self, mx: int, my: int) -> tuple[str, int, int] | None:
        """Map window-pixel click → (side, source_frame_x, source_frame_y)."""
        layout = self._layout
        display = self._display
        if layout is None or display is None:
            return None
        dh = int(layout.get("disp_h", display.shape[0]))
        dw = int(layout.get("disp_w", display.shape[1]))
        win = window_client_size(self.title)
        if win is not None and win[0] > 8 and win[1] > 8:
            sx = mx * dw / win[0]
            sy = my * dh / win[1]
        else:
            sx, sy = float(mx), float(my)

        pair_y0 = float(layout["pair_y0"])
        pair_h = float(layout["pair_h"])
        split_x = float(layout["split_x"])
        gap = float(layout.get("gap", GAP))
        left_w = float(layout.get("left_w", split_x))

        if not (pair_y0 <= sy < pair_y0 + pair_h):
            return None
        sy_pair = sy - pair_y0

        if sx < left_w:
            fx = int(sx * int(layout["img_w"]) / max(left_w, 1))
            fy = int(sy_pair * int(layout["img_h"]) / max(pair_h, 1))
            fx = max(0, min(int(layout["img_w"]) - 1, fx))
            fy = max(0, min(int(layout["img_h"]) - 1, fy))
            return "L", fx, fy
        if sx >= left_w + gap:
            lx = sx - left_w - gap
            rw = dw - left_w - gap
            fx = int(lx * int(layout["img_w_r"]) / max(rw, 1))
            fy = int(sy_pair * int(layout["img_h_r"]) / max(pair_h, 1))
            fx = max(0, min(int(layout["img_w_r"]) - 1, fx))
            fy = max(0, min(int(layout["img_h_r"]) - 1, fy))
            return "R", fx, fy
        return None
