"""
Hawkeye operator UI — PySide6 (Qt).

Simple dual-cam shell: Start → live L/R → Align clicks → Call window.
OpenCV draws overlays on frames; Qt displays them and handles input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QImage, QKeyEvent, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)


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
    align_ready: bool = False
    align_side: str = ""  # "L" | "R" | ""
    align_step: int = 0
    call_title: str = ""
    call_detail: str = ""
    call_visible: bool = False
    detect_on: bool = False
    motion_on: bool = False
    recording: bool = False
    goal_txt: str = ""
    extra: str = ""


STYLESHEET = """
QMainWindow, QWidget {
    background-color: #141418;
    color: #f0f0f4;
    font-size: 15px;
}
QLabel#brand {
    font-size: 40px;
    font-weight: 700;
    color: #f2f2f5;
    letter-spacing: 1px;
}
QLabel#subtitle { font-size: 16px; color: #9a9ea6; }
QLabel#section { font-size: 11px; color: #6a6e76; font-weight: 700; }
QLabel#headline { font-size: 18px; font-weight: 600; }
QLabel#body { font-size: 15px; color: #e6e6ea; }
QLabel#muted { font-size: 14px; color: #9a9ea6; }
QFrame#card {
    background-color: #1c1c22;
    border: 1px solid #2e3038;
    border-radius: 12px;
}
QFrame#header, QFrame#footer, QFrame#alignStrip {
    background-color: #1a1a20;
    border: 1px solid #2a2c34;
    border-radius: 10px;
}
QFrame#alignStripReady {
    background-color: #18241c;
    border: 1px solid #3d7a4e;
    border-radius: 10px;
}
QLabel#camTitle {
    font-size: 12px;
    color: #6a6e76;
    font-weight: 700;
}
QLabel#camTitleActive {
    font-size: 12px;
    color: #4aa3c8;
    font-weight: 700;
}
QLabel#status { font-size: 17px; color: #f0f0f4; }
QPushButton {
    background-color: #282830;
    color: #f0f0f4;
    border: 1px solid #3a3a44;
    border-radius: 8px;
    padding: 10px 16px;
    font-size: 14px;
    font-weight: 600;
}
QPushButton:hover { background-color: #32323c; }
QPushButton:pressed { background-color: #4aa3c8; color: #0c0c0e; }
QPushButton:disabled {
    color: #5a5e66;
    background-color: #1e1e24;
    border: 1px solid #2a2c34;
}
QPushButton#cta {
    background-color: #4aa3c8;
    color: #0c0c0e;
    border: none;
    font-size: 16px;
    padding: 12px 28px;
}
QPushButton#cta:hover { background-color: #5bb4d8; }
QPushButton#ctaDone {
    background-color: #78c88c;
    color: #0c0c0e;
    border: none;
    font-size: 16px;
    padding: 12px 24px;
}
QPushButton#ctaDone:hover { background-color: #8ad69c; }
QWidget#callWin { background-color: #141418; }
QLabel#callTitle { font-size: 26px; font-weight: 700; }
QLabel#callDetail { font-size: 15px; color: #9a9ea6; }
"""


def _bgr_to_pixmap(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _chip_style(fg: str) -> str:
    return (
        f"color: {fg}; background-color: #24242c; border-radius: 6px; "
        f"padding: 5px 11px; font-size: 13px; font-weight: 700;"
    )


class CamView(QLabel):
    """Video panel: letterboxed frame + mouse → source coords."""

    mouse_event = Signal(str, int, int, str, bool)

    def __init__(self, side: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.side = side
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(360, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(
            "background-color: #0e0e12; border: 1px solid #2a2c34; border-radius: 10px;"
        )
        self.setMouseTracking(True)
        self._src_w = 1
        self._src_h = 1
        self._last_bgr: np.ndarray | None = None
        self._drag = False
        self._down = False
        self._last: tuple[int, int] | None = None
        self._empty = QLabel("Waiting for camera…", self)
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty.setStyleSheet("color: #6a6e76; font-size: 15px; border: none; background: transparent;")
        self._empty.setGeometry(0, 0, self.width(), self.height())

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._empty.setGeometry(0, 0, self.width(), self.height())
        if self._last_bgr is not None:
            self._paint(self._last_bgr)

    def set_frame(self, bgr: np.ndarray | None) -> None:
        if bgr is None or bgr.size == 0:
            self._last_bgr = None
            self.clear()
            self._empty.show()
            return
        self._empty.hide()
        self._last_bgr = bgr
        self._src_h, self._src_w = bgr.shape[:2]
        self._paint(bgr)

    def _paint(self, bgr: np.ndarray) -> None:
        pm = _bgr_to_pixmap(bgr)
        # Fast scale for live video; still looks clean at typical sizes
        scaled = pm.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.setPixmap(scaled)

    def _map(self, pos) -> tuple[int, int] | None:
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return None
        lw, lh = self.width(), self.height()
        pw, ph = pm.width(), pm.height()
        x0 = (lw - pw) // 2
        y0 = (lh - ph) // 2
        x, y = int(pos.x()), int(pos.y())
        if not (x0 <= x < x0 + pw and y0 <= y < y0 + ph):
            return None
        fx = int((x - x0) * self._src_w / max(pw, 1))
        fy = int((y - y0) * self._src_h / max(ph, 1))
        return (
            max(0, min(self._src_w - 1, fx)),
            max(0, min(self._src_h - 1, fy)),
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        mapped = self._map(event.position())
        if mapped is None:
            return
        self._down = True
        self._drag = False
        self._last = mapped
        self.mouse_event.emit(self.side, mapped[0], mapped[1], "down", False)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._down:
            return
        mapped = self._map(event.position())
        if mapped is None or self._last is None:
            return
        if abs(mapped[0] - self._last[0]) + abs(mapped[1] - self._last[1]) >= 2:
            self._drag = True
            self.mouse_event.emit(self.side, mapped[0], mapped[1], "drag", True)
        self._last = mapped

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self._down:
            return
        mapped = self._map(event.position()) or self._last
        self._down = False
        if mapped is not None:
            self.mouse_event.emit(self.side, mapped[0], mapped[1], "up", self._drag)
        self._drag = False
        self._last = None


class CallWindow(QWidget):
    """Decision window; keys forward to the main shell so Enter / I still work."""

    key_pressed = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("callWin")
        self.setWindowTitle("Hawkeye Call")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.Window)
        self.resize(1000, 560)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._last_bgr: np.ndarray | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        self.title = QLabel("CALL")
        self.title.setObjectName("callTitle")
        self.detail = QLabel("")
        self.detail.setObjectName("callDetail")
        self.detail.setWordWrap(True)

        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setMinimumHeight(320)
        self.image.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image.setStyleSheet(
            "background-color: #0e0e12; border: 1px solid #2a2c34; border-radius: 10px;"
        )

        row = QHBoxLayout()
        self.btn_play = QPushButton("Play / Pause  (Space)")
        self.btn_slow = QPushButton("Slow-mo  (S)")
        self.btn_restart = QPushButton("Restart  (R)")
        self.btn_save = QPushButton("Save recording  (K)")
        self.btn_skip = QPushButton("Skip  (Esc)")
        self.btn_close = QPushButton("Close  (Enter)")
        self.btn_replay = QPushButton("Replay  (I)")
        for b in (
            self.btn_play, self.btn_slow, self.btn_restart, self.btn_save,
            self.btn_skip, self.btn_close, self.btn_replay,
        ):
            # Space must not activate focused buttons — it is play/pause
            b.setAutoDefault(False)
            b.setDefault(False)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(b)
        row.addStretch(1)
        self.btn_skip.hide()

        layout.addWidget(self.title)
        layout.addWidget(self.detail)
        layout.addWidget(self.image, 1)
        layout.addLayout(row)

        self.btn_play.clicked.connect(lambda: self.key_pressed.emit(ord(" ")))
        self.btn_slow.clicked.connect(lambda: self.key_pressed.emit(ord("s")))
        self.btn_restart.clicked.connect(lambda: self.key_pressed.emit(ord("r")))
        self.btn_save.clicked.connect(lambda: self.key_pressed.emit(ord("k")))
        self.btn_skip.clicked.connect(self._request_skip)
        self.btn_close.clicked.connect(self._request_close)
        self.btn_replay.clicked.connect(lambda: self.key_pressed.emit(ord("i")))
        self._checking = False

    def _request_close(self) -> None:
        """Enter / Close button — always forward to the app loop."""
        self.key_pressed.emit(13)

    def _request_skip(self) -> None:
        """Skip analyzing / dismiss CHECKING SHOT without waiting."""
        self.key_pressed.emit(27)

    def set_replay_transport_visible(self, visible: bool) -> None:
        """Show play/slow/restart/save only during instant replay."""
        for b in (self.btn_play, self.btn_slow, self.btn_restart, self.btn_save):
            b.setVisible(bool(visible))
        # Already in replay — Restart rewinds; Replay (I) is for the call card only
        if not self._checking:
            self.btn_replay.setVisible(not bool(visible))

    def set_checking_mode(self, checking: bool) -> None:
        """CHECKING SHOT: Skip only — hide Close/Replay until a call exists."""
        self._checking = bool(checking)
        self.btn_skip.setVisible(self._checking)
        if self._checking:
            self.btn_close.hide()
            self.btn_replay.hide()
            self.set_replay_transport_visible(False)
            self.btn_skip.setText("Skip  (Esc)")
        else:
            self.btn_close.show()
            # Replay shown only when not already in transport (set by show_call)
            self.btn_replay.show()

    def set_queue_next(self, waiting: int) -> None:
        """Close becomes Next when more clips are queued."""
        n = max(0, int(waiting))
        if self._checking:
            if n > 0:
                self.btn_skip.setText(f"Skip  (Esc)  ·  {n} waiting")
                self.setWindowTitle(f"Hawkeye Call  ·  checking  ·  {n} more waiting")
            else:
                self.btn_skip.setText("Skip  (Esc)")
                self.setWindowTitle("Hawkeye Call  ·  checking")
            return
        if n > 0:
            self.btn_close.setText(f"Next  (Enter)  ·  {n} waiting")
            self.setWindowTitle(f"Hawkeye Call  ·  {n} more waiting")
        else:
            self.btn_close.setText("Close  (Enter)")
            self.setWindowTitle("Hawkeye Call")

    def closeEvent(self, event) -> None:  # noqa: N802
        # Window X: skip while checking, else close replay/result in-app
        # (otherwise the next frame's show_call() pops Call open again).
        if self.isVisible():
            if self._checking:
                self._request_skip()
            else:
                self.key_pressed.emit(13)
        event.accept()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._last_bgr is not None:
            self.set_frame(self._last_bgr)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        text = event.text()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._request_close()
        elif key == Qt.Key.Key_Escape:
            self.key_pressed.emit(27)
        elif key == Qt.Key.Key_Space:
            self.key_pressed.emit(ord(" "))
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_A):
            self.key_pressed.emit(81)  # step back (matches OpenCV left)
        elif key in (Qt.Key.Key_Right, Qt.Key.Key_D):
            self.key_pressed.emit(83)  # step forward
        elif text and len(text) == 1 and text.isprintable():
            self.key_pressed.emit(ord(text.lower()))
        else:
            super().keyPressEvent(event)

    def show_call(self, title: str, detail: str, color: str | None = None) -> None:
        # Skip redundant Qt text/style updates during replay (was every frame)
        if self.title.text() != title:
            self.title.setText(title)
        if self.detail.text() != (detail or ""):
            self.detail.setText(detail or "")
        if color:
            css = f"color: {color}; font-size: 26px; font-weight: 700;"
            if self.title.styleSheet() != css:
                self.title.setStyleSheet(css)
        first_show = not self.isVisible()
        if first_show:
            if not color:
                self.title.setStyleSheet(
                    "font-size: 26px; font-weight: 700; color: #f0aa50;"
                )
            self.show()
            self.raise_()
            self.activateWindow()
            self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
        # Do not activate/focus every frame — that steals clicks from Close.

    def set_frame(self, bgr: np.ndarray | None) -> None:
        if bgr is None or bgr.size == 0:
            return
        self._last_bgr = bgr
        pm = _bgr_to_pixmap(bgr)
        target = self.image.size()
        if target.width() < 40 or target.height() < 40:
            target = pm.size()
        # Fast scale — SmoothTransformation every replay frame dropped us to ~3 fps
        self.image.setPixmap(
            pm.scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        )


class MainWindow(QMainWindow):
    def __init__(self, start_info: dict[str, Any], width: int, height: int) -> None:
        super().__init__()
        self.setWindowTitle("Hawkeye")
        self.resize(width, height)
        self.setMinimumSize(1000, 700)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._keys: list[int] = []
        self._mouse: list[MouseEvent] = []
        self._quit = False
        self.page = "start"

        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.stack = QStackedWidget()
        root_layout.addWidget(self.stack)

        self.page_start = self._build_start(start_info)
        self.page_main = self._build_main()
        self.stack.addWidget(self.page_start)
        self.stack.addWidget(self.page_main)

        self.call = CallWindow()
        self.call.key_pressed.connect(self._push_key)

    def _build_start(self, info: dict[str, Any]) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(48, 40, 48, 40)
        layout.setSpacing(14)

        brand = QLabel("HAWKEYE")
        brand.setObjectName("brand")
        sub = QLabel("Line up the posts, then watch for the ball")
        sub.setObjectName("subtitle")
        layout.addWidget(brand)
        layout.addWidget(sub)
        layout.addSpacing(10)

        ready = bool(info.get("plane_ready"))
        cards = QHBoxLayout()
        cards.setSpacing(16)

        session = QFrame()
        session.setObjectName("card")
        s_lay = QVBoxLayout(session)
        s_lay.setContentsMargins(22, 20, 22, 20)
        s_lay.setSpacing(8)
        s_title = QLabel("SESSION")
        s_title.setObjectName("section")
        s_head = QLabel("Ready to watch" if ready else "Next: line up the posts")
        s_head.setObjectName("headline")
        s_head.setStyleSheet(
            f"color: {'#78c88c' if ready else '#4aa3c8'}; font-size: 18px; font-weight: 600;"
        )
        s_lay.addWidget(s_title)
        s_lay.addWidget(s_head)
        steps = (
            [
                "1. Start — live dual cameras",
                "2. D — watch for shots",
                "3. A — re-line posts if needed",
                "4. Q — quit",
            ]
            if ready
            else [
                "1. Start — live view, then mark both posts",
                "2. LEFT: far BOTTOM→TOP, then near BOTTOM→TOP",
                "3. RIGHT: far BOTTOM→TOP, then near BOTTOM→TOP",
                "4. Plane locks from your marks — Enter when yellow looks right",
            ]
        )
        for line in steps:
            lab = QLabel(line)
            lab.setObjectName("body")
            s_lay.addWidget(lab)
        s_lay.addStretch(1)
        mode = QLabel(f"Mode  {info.get('mode_label', 'From Pi')}")
        mode.setObjectName("muted")
        s_lay.addWidget(mode)
        cards.addWidget(session, 1)

        rig = QFrame()
        rig.setObjectName("card")
        r_lay = QVBoxLayout(rig)
        r_lay.setContentsMargins(22, 20, 22, 20)
        r_lay.setSpacing(6)
        r_title = QLabel("RIG")
        r_title.setObjectName("section")
        r_lay.addWidget(r_title)
        rows = [
            ("Goal", str(info.get("goal_txt") or "—")),
            (
                "Baseline",
                f"{info['baseline_m']:.2f} m" if info.get("baseline_m") is not None else "—",
            ),
            (
                "Behind",
                f"{info['behind_m'] * 100:.0f} cm" if info.get("behind_m") is not None else "—",
            ),
            (
                "H angle",
                f"{info['h_angle_deg']:+.0f}°" if info.get("h_angle_deg") is not None else "—",
            ),
            (
                "V angle",
                f"{info['v_angle_deg']:.0f}° up" if info.get("v_angle_deg") is not None else "—",
            ),
            ("Plane", "Locked" if ready else "Not set"),
            ("Model", str(info.get("model_name") or "—")),
        ]
        grid = QGridLayout()
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(8)
        for i, (lab, val) in enumerate(rows):
            a = QLabel(lab)
            a.setObjectName("muted")
            b = QLabel(val)
            b.setObjectName("body")
            grid.addWidget(a, i, 0)
            grid.addWidget(b, i, 1)
        r_lay.addLayout(grid)
        r_lay.addStretch(1)
        cards.addWidget(rig, 1)
        layout.addLayout(cards)

        calls = QFrame()
        calls.setObjectName("card")
        c_lay = QVBoxLayout(calls)
        c_lay.setContentsMargins(22, 18, 22, 18)
        c_title = QLabel("WHAT CALLS MEAN")
        c_title.setObjectName("section")
        c_lay.addWidget(c_title)
        row = QHBoxLayout()
        left = QVBoxLayout()
        for text, color in (
            ("GOAL — ball crossed between the posts", "#78c88c"),
            ("WIDE — crossed outside the posts", "#f05a5a"),
        ):
            lab = QLabel(text)
            lab.setStyleSheet(f"color: {color}; font-size: 14px;")
            left.addWidget(lab)
        right = QVBoxLayout()
        for text in (
            "NO DEPTH — not locked in both cams",
            "NO CROSS — tracked, never reached plane",
        ):
            lab = QLabel(text)
            lab.setStyleSheet("color: #f0aa50; font-size: 14px;")
            right.addWidget(lab)
        row.addLayout(left, 1)
        row.addLayout(right, 1)
        c_lay.addLayout(row)
        layout.addWidget(calls)

        layout.addSpacing(6)
        self.btn_start = QPushButton("Start")
        self.btn_start.setObjectName("cta")
        self.btn_start.setFixedWidth(170)
        self.btn_start.clicked.connect(self._start_clicked)
        layout.addWidget(self.btn_start, alignment=Qt.AlignmentFlag.AlignLeft)

        hint = QLabel(str(info.get("hint") or "Enter = start     Q = quit"))
        hint.setObjectName("muted")
        layout.addWidget(hint)
        layout.addStretch(1)
        return page

    def _build_main(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(10)

        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(54)
        h = QHBoxLayout(header)
        h.setContentsMargins(14, 8, 14, 8)
        h.setSpacing(10)
        brand = QLabel("HAWKEYE")
        brand.setStyleSheet("font-size: 17px; font-weight: 700;")
        self.hud_mode = QLabel("LIVE")
        self.hud_mode.setStyleSheet(_chip_style("#4aa3c8"))
        self.hud_phase = QLabel("VIEW ONLY")
        self.hud_phase.setStyleSheet(_chip_style("#9a9ea6"))
        self.hud_posts = QLabel("NEED ALIGN")
        self.hud_posts.setStyleSheet(_chip_style("#f0aa50"))
        self.hud_motion = QLabel("MOTION")
        self.hud_motion.setStyleSheet(_chip_style("#f05a5a"))
        self.hud_motion.hide()
        self.hud_fps = QLabel("0 fps")
        self.hud_fps.setStyleSheet("color: #82d28c; font-weight: 700; font-size: 14px;")
        self.hud_goal = QLabel("")
        self.hud_goal.setObjectName("muted")
        for w in (brand, self.hud_mode, self.hud_phase, self.hud_posts, self.hud_motion):
            h.addWidget(w)
        h.addStretch(1)
        h.addWidget(self.hud_goal)
        h.addSpacing(10)
        h.addWidget(self.hud_fps)
        layout.addWidget(header)

        self.align_strip = QFrame()
        self.align_strip.setObjectName("alignStrip")
        self.align_strip.setMinimumHeight(72)
        a = QHBoxLayout(self.align_strip)
        a.setContentsMargins(16, 12, 16, 12)
        a.setSpacing(14)
        copy_col = QVBoxLayout()
        copy_col.setSpacing(4)
        self.align_steps = QLabel("")
        self.align_steps.setStyleSheet(
            "color: #6a6e76; font-size: 12px; font-weight: 700; letter-spacing: 1px;"
        )
        self.align_title = QLabel("")
        self.align_title.setStyleSheet("color: #4aa3c8; font-size: 17px; font-weight: 700;")
        self.align_detail = QLabel("")
        self.align_detail.setObjectName("muted")
        self.align_detail.setWordWrap(True)
        copy_col.addWidget(self.align_steps)
        copy_col.addWidget(self.align_title)
        copy_col.addWidget(self.align_detail)
        a.addLayout(copy_col, 1)
        self.btn_align_enter = QPushButton("Enter  —  Done")
        self.btn_align_enter.setObjectName("ctaDone")
        self.btn_align_enter.setMinimumHeight(48)
        self.btn_align_enter.setMinimumWidth(168)
        self.btn_align_enter.clicked.connect(lambda: self._push_key(13))
        self.btn_align_enter.hide()
        a.addWidget(self.btn_align_enter, 0, Qt.AlignmentFlag.AlignVCenter)
        self.align_strip.hide()
        layout.addWidget(self.align_strip)

        cams = QHBoxLayout()
        cams.setSpacing(12)
        left_col = QVBoxLayout()
        left_col.setSpacing(4)
        self.cam_l_title = QLabel("LEFT")
        self.cam_l_title.setObjectName("camTitle")
        self.cam_l = CamView("L")
        left_col.addWidget(self.cam_l_title)
        left_col.addWidget(self.cam_l, 1)

        right_col = QVBoxLayout()
        right_col.setSpacing(4)
        self.cam_r_title = QLabel("RIGHT")
        self.cam_r_title.setObjectName("camTitle")
        self.cam_r = CamView("R")
        right_col.addWidget(self.cam_r_title)
        right_col.addWidget(self.cam_r, 1)

        cams.addLayout(left_col, 1)
        cams.addLayout(right_col, 1)
        layout.addLayout(cams, 1)

        self.cam_l.mouse_event.connect(self._on_cam_mouse)
        self.cam_r.mouse_event.connect(self._on_cam_mouse)

        footer = QFrame()
        footer.setObjectName("footer")
        footer.setFixedHeight(96)
        f = QVBoxLayout(footer)
        f.setContentsMargins(16, 12, 16, 12)
        f.setSpacing(10)
        self.hud_primary = QLabel("Ready")
        self.hud_primary.setObjectName("status")
        self.hud_primary.setWordWrap(True)
        f.addWidget(self.hud_primary)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.btn_d = QPushButton("D  Watch")
        self.btn_a = QPushButton("A  Re-line")
        self.btn_rot_l = QPushButton("L ⟳")
        self.btn_rot_r = QPushButton("R ⟳")
        self.btn_rot_l.setToolTip("Cycle left-camera rotate / flip")
        self.btn_rot_r.setToolTip("Cycle right-camera rotate / flip")
        self.btn_i = QPushButton("I  Replay")
        self.btn_enter = QPushButton("Enter")
        self.btn_q = QPushButton("Q  Quit")
        # Synthetic key codes (avoid clashing with Align [ ] H-angle in live)
        self.KEY_ROT_L = 1001
        self.KEY_ROT_R = 1002
        self.btn_d.clicked.connect(lambda: self._push_key(ord("d")))
        self.btn_a.clicked.connect(lambda: self._push_key(ord("a")))
        self.btn_rot_l.clicked.connect(lambda: self._push_key(self.KEY_ROT_L))
        self.btn_rot_r.clicked.connect(lambda: self._push_key(self.KEY_ROT_R))
        self.btn_i.clicked.connect(lambda: self._push_key(ord("i")))
        self.btn_enter.clicked.connect(lambda: self._push_key(13))
        self.btn_q.clicked.connect(self._quit_clicked)
        for b in (
            self.btn_d, self.btn_a, self.btn_rot_l, self.btn_rot_r,
            self.btn_i, self.btn_enter, self.btn_q,
        ):
            btns.addWidget(b)
        btns.addStretch(1)
        f.addLayout(btns)
        layout.addWidget(footer)
        return page

    def _start_clicked(self) -> None:
        self._push_key(13)
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def _push_key(self, code: int) -> None:
        self._keys.append(int(code))

    def _quit_clicked(self) -> None:
        self._push_key(ord("q"))
        self._quit = True
        self.close()

    def _on_cam_mouse(self, side: str, x: int, y: int, kind: str, dragging: bool) -> None:
        self._mouse.append(MouseEvent(side=side, x=x, y=y, kind=kind, dragging=dragging))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        text = event.text()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._push_key(13)
        elif key == Qt.Key.Key_Escape:
            self._push_key(27)
        elif key == Qt.Key.Key_Backspace:
            self._push_key(8)
        elif key == Qt.Key.Key_Space:
            self._push_key(ord(" "))
        elif text and len(text) == 1 and text.isprintable():
            self._push_key(ord(text.lower()))
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._quit = True
        self.call.close()
        super().closeEvent(event)


class HawkeyeShell:
    """
    Qt dual-cam shell for live / from-pi.

        shell = HawkeyeShell(1440, 900)
        shell.build(start_info={...})
        while shell.running:
            shell.set_cameras(l, r)
            shell.set_state(...)
            shell.render()
            key = shell.poll_key()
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
        call_h: int = 400,
    ) -> None:
        self.viewport_w = int(width)
        self.viewport_h = int(height)
        self.title = title
        self.cam_w = int(cam_w)
        self.cam_h = int(cam_h)
        self.call_w = int(call_w)
        self.call_h = int(call_h)

        self.app: QApplication | None = None
        self.win: MainWindow | None = None
        self.state = ShellState()
        self._built = False
        self._on_start: Callable[[], None] | None = None
        self._page = "start"

    def build(self, *, start_info: dict[str, Any] | None = None) -> None:
        if self._built:
            return
        self.app = QApplication.instance() or QApplication([])
        self.app.setStyle("Fusion")
        self.app.setStyleSheet(STYLESHEET)
        self.app.setFont(QFont("Segoe UI", 11))

        self.win = MainWindow(start_info or {}, self.viewport_w, self.viewport_h)
        self.win.setWindowTitle(self.title)
        self.win.show()
        self.win.raise_()
        self.win.activateWindow()
        self.win.setFocus(Qt.FocusReason.OtherFocusReason)
        self._built = True
        self.show_start()

    def shutdown(self) -> None:
        if self.win is not None:
            self.win.call.close()
            self.win.close()
            self.win = None
        self._built = False

    @property
    def running(self) -> bool:
        if not self._built or self.win is None:
            return False
        if self.win._quit:
            return False
        return self.win.isVisible()

    def request_quit(self) -> None:
        if self.win is not None:
            self.win._quit = True
            self.win.close()

    def render(self) -> None:
        if self.app is not None:
            self.app.processEvents()

    def show_start(self) -> None:
        self._page = "start"
        if self.win is not None:
            self.win.page = "start"
            self.win.stack.setCurrentIndex(0)
            self.win.setFocus(Qt.FocusReason.OtherFocusReason)

    def show_main(self) -> None:
        self._page = "main"
        if self.win is not None:
            self.win.page = "main"
            self.win.stack.setCurrentIndex(1)
            self.win.setFocus(Qt.FocusReason.OtherFocusReason)

    def set_on_start(self, cb: Callable[[], None]) -> None:
        self._on_start = cb

    def set_cameras(self, left: np.ndarray | None, right: np.ndarray | None) -> None:
        if self.win is None:
            return
        self.win.cam_l.set_frame(left)
        self.win.cam_r.set_frame(right)

    def set_call_frame(self, frame: np.ndarray | None) -> None:
        if self.win is not None:
            self.win.call.set_frame(frame)

    def show_call(
        self,
        title: str,
        detail: str = "",
        *,
        color: tuple[int, int, int] | None = None,
        replay: bool = False,
        queue_waiting: int = 0,
        checking: bool = False,
    ) -> None:
        self.state.call_visible = True
        self.state.call_title = title
        self.state.call_detail = detail
        if self.win is None:
            return
        css = None
        if color is not None:
            b, g, r = color
            css = f"#{r:02x}{g:02x}{b:02x}"
        else:
            t = title.upper()
            if "GOAL" in t:
                css = "#78c88c"
            elif "WIDE" in t:
                css = "#f05a5a"
            elif any(k in t for k in ("NO DEPTH", "NO CROSS", "SHORT", "POST", "CHECK")):
                css = "#f0aa50"
        qn = max(0, int(queue_waiting))
        shown_detail = detail or ""
        if checking:
            tip = "Skip if you don't want to wait"
            if qn > 0:
                tip = f"{tip}  ·  {qn} more waiting"
            shown_detail = f"{shown_detail}  ·  {tip}" if shown_detail else tip
        elif qn > 0:
            qbit = (
                f"{qn} more clip{'s' if qn != 1 else ''} waiting — Enter for next"
            )
            shown_detail = f"{shown_detail}  ·  {qbit}" if shown_detail else qbit
        self.win.call.show_call(title, shown_detail, css)
        self.win.call.set_checking_mode(bool(checking))
        if not checking:
            self.win.call.set_replay_transport_visible(bool(replay))
        self.win.call.set_queue_next(qn)
        self._sync()

    def hide_call(self) -> None:
        self.state.call_visible = False
        if self.win is not None:
            self.win.call.set_checking_mode(False)
            self.win.call.set_replay_transport_visible(False)
            self.win.call.hide()
            self.win.raise_()
            self.win.activateWindow()
            self.win.setFocus(Qt.FocusReason.OtherFocusReason)
            self._sync()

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
        align_ready: bool | None = None,
        align_side: str | None = None,
        align_step: int | None = None,
        detect_on: bool | None = None,
        motion_on: bool | None = None,
        recording: bool | None = None,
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
        if align_ready is not None:
            s.align_ready = align_ready
        if align_side is not None:
            s.align_side = align_side
        if align_step is not None:
            s.align_step = int(align_step)
        if detect_on is not None:
            s.detect_on = detect_on
        if motion_on is not None:
            s.motion_on = motion_on
        if recording is not None:
            s.recording = recording
        if goal_txt is not None:
            s.goal_txt = goal_txt
        if extra is not None:
            s.extra = extra
        self._sync()

    def _sync(self) -> None:
        if self.win is None:
            return
        w = self.win
        s = self.state

        mode = (s.mode or "LIVE").upper()
        phase = (s.phase or "").upper()
        w.hud_mode.setText(mode)
        w.hud_mode.setStyleSheet(
            _chip_style("#f0aa50") if mode == "ALIGN" else _chip_style("#4aa3c8")
        )

        # Align / check / call beat "watching" so the chip matches what to do now
        aligning = bool(s.align_title) or mode == "ALIGN" or phase in ("LINE UP", "ALIGN")
        ready = bool(s.align_ready) and aligning
        if aligning:
            phase_txt, phase_fg = ("READY", "#78c88c") if ready else ("LINE UP", "#f0aa50")
        elif phase in ("CHECKING", "CALL", "RESULT", "REPLAY"):
            phase_txt, phase_fg = phase, "#f0aa50"
        elif s.detect_on:
            phase_txt, phase_fg = "WATCHING", "#82d28c"
        else:
            phase_txt, phase_fg = "VIEW ONLY", "#9a9ea6"
        w.hud_phase.setText(phase_txt)
        w.hud_phase.setStyleSheet(_chip_style(phase_fg))

        w.hud_posts.setText("POSTS OK" if s.aligned else "NEED ALIGN")
        w.hud_posts.setStyleSheet(
            _chip_style("#78c88c") if s.aligned else _chip_style("#f0aa50")
        )
        if s.recording:
            w.hud_motion.setText("REC")
            w.hud_motion.setStyleSheet(_chip_style("#f05a5a"))
            w.hud_motion.show()
        elif s.motion_on:
            w.hud_motion.setText("MOTION")
            w.hud_motion.setStyleSheet(_chip_style("#f0aa50"))
            w.hud_motion.show()
        else:
            w.hud_motion.hide()
        w.hud_fps.setText(f"{s.fps:.0f} fps")
        w.hud_goal.setText(s.goal_txt or "")

        status = s.toast if s.toast else (s.primary or "Ready")
        if ready and not s.toast:
            status = "Plane locked from your posts — press Enter when yellow looks right"
        elif s.recording and not s.toast and not aligning:
            status = "Recording motion clip…"
        elif s.motion_on and not s.toast and not aligning:
            status = "Motion seen — watching…"
        w.hud_primary.setText(status)
        w.hud_primary.setStyleSheet(
            "font-size: 17px; color: #78c88c;"
            if ready and not s.toast
            else (
                "font-size: 17px; color: #f0aa50;"
                if s.toast
                else "font-size: 17px; color: #f0f0f4;"
            )
        )

        w.btn_d.setText("D  Stop" if s.detect_on and not aligning else "D  Watch")
        w.btn_d.setEnabled(not aligning)
        w.btn_enter.setObjectName("")
        if ready:
            w.btn_enter.setText("Enter  —  Done")
            w.btn_enter.setObjectName("ctaDone")
            w.btn_enter.setEnabled(True)
        elif aligning:
            w.btn_enter.setText("Enter")
            w.btn_enter.setEnabled(False)
        elif s.call_visible:
            w.btn_enter.setText("Enter  Close")
            w.btn_enter.setEnabled(True)
        else:
            w.btn_enter.setText("Enter")
            w.btn_enter.setEnabled(True)
        # Re-polish after objectName change
        w.btn_enter.style().unpolish(w.btn_enter)
        w.btn_enter.style().polish(w.btn_enter)
        w.btn_i.setEnabled(s.call_visible or phase in ("CALL", "RESULT", "REPLAY", "CHECKING"))

        side = (s.align_side or "").upper()
        if aligning and side == "L":
            w.cam_l_title.setText("LEFT  ·  click here")
            w.cam_l_title.setObjectName("camTitleActive")
            w.cam_r_title.setText("RIGHT")
            w.cam_r_title.setObjectName("camTitle")
        elif aligning and side == "R":
            w.cam_l_title.setText("LEFT")
            w.cam_l_title.setObjectName("camTitle")
            w.cam_r_title.setText("RIGHT  ·  click here")
            w.cam_r_title.setObjectName("camTitleActive")
        else:
            w.cam_l_title.setText("LEFT")
            w.cam_l_title.setObjectName("camTitle")
            w.cam_r_title.setText("RIGHT")
            w.cam_r_title.setObjectName("camTitle")
        for lab in (w.cam_l_title, w.cam_r_title):
            lab.style().unpolish(lab)
            lab.style().polish(lab)

        if aligning:
            w.align_strip.show()
            step = max(0, min(8, int(s.align_step)))
            dots = []
            for i in range(8):
                if ready or i < step:
                    dots.append("●")
                elif i == step:
                    dots.append("◉")
                else:
                    dots.append("○")
            if ready:
                phase_tag = "READY"
            elif step < 4:
                phase_tag = "LEFT"
            else:
                phase_tag = "RIGHT"
            w.align_steps.setText(
                "  ".join(dots)
                + (
                    "   READY"
                    if ready
                    else f"   {phase_tag}  {min(step + 1, 8)}/8"
                )
            )
            w.align_title.setText(
                s.align_title or ("Looks good? Press Enter" if ready else "Line up both posts")
            )
            w.align_detail.setText(
                s.align_detail
                or (
                    "Plane locked from your posts · drag to nudge · Enter finishes"
                    if ready
                    else ""
                )
            )
            if ready:
                w.align_strip.setObjectName("alignStripReady")
                w.align_title.setStyleSheet(
                    "color: #78c88c; font-size: 18px; font-weight: 700;"
                )
                w.btn_align_enter.show()
            else:
                w.align_strip.setObjectName("alignStrip")
                w.align_title.setStyleSheet(
                    "color: #4aa3c8; font-size: 17px; font-weight: 700;"
                )
                w.btn_align_enter.hide()
            w.align_strip.style().unpolish(w.align_strip)
            w.align_strip.style().polish(w.align_strip)
        else:
            w.align_strip.hide()
            w.btn_align_enter.hide()

    def poll_key(self) -> int:
        if self.win is not None and self.win._keys:
            return int(self.win._keys.pop(0))
        return 255

    def poll_mouse(self) -> list[MouseEvent]:
        if self.win is None:
            return []
        evs = list(self.win._mouse)
        self.win._mouse.clear()
        return evs

    def viewport_size(self) -> tuple[int, int]:
        if self.win is not None:
            return self.win.width(), self.win.height()
        return self.viewport_w, self.viewport_h
