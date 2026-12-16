"""
In-process session manager for the React UI.

Owns cameras / demo VideoCaptures / optional Pi preview. Source switches
always go through stop() → open(). Broadcasts JPEG frames + state over WS.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from wreneye import cam_orient
from wreneye import stereo_plane_calib as plane
from wreneye.demo_clip import get_demo, list_demos
from wreneye.event_pipeline import (
    EventCall,
    EventResult,
    save_event,
    save_kept_recording,
)
from wreneye.settings import get_settings
from wreneye import ui as ui_helpers
from wreneye.web_errors import (
    KEEP_NO_FRAMES,
    SOURCE_BUSY,
    align_need_more,
    align_wrong_side,
    cam_open_failed,
    demo_missing,
    pi_offline,
)
from wreneye.web_log import LOG

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPORTS = PROJECT_ROOT / "exports" / "stereo"


def _open_capture(src: int | str) -> cv2.VideoCapture:
    if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
        idx = int(src)
        if hasattr(cv2, "CAP_DSHOW"):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(idx)
    else:
        cap = cv2.VideoCapture(str(src))
    return cap


def _jpeg(frame: np.ndarray, quality: int = 75) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return b""
    return buf.tobytes()


def _letterbox_click(
    x: float,
    y: float,
    view_w: int,
    view_h: int,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int] | None:
    """Map click in letterboxed view coords → source frame pixels."""
    if view_w <= 0 or view_h <= 0 or frame_w <= 0 or frame_h <= 0:
        return None
    scale = min(view_w / frame_w, view_h / frame_h)
    disp_w = frame_w * scale
    disp_h = frame_h * scale
    ox = (view_w - disp_w) * 0.5
    oy = (view_h - disp_h) * 0.5
    if x < ox or y < oy or x > ox + disp_w or y > oy + disp_h:
        return None
    fx = int(round((x - ox) / scale))
    fy = int(round((y - oy) / scale))
    fx = max(0, min(frame_w - 1, fx))
    fy = max(0, min(frame_h - 1, fy))
    return fx, fy


@dataclass
class AlignClicks:
    far_l: list[tuple[int, int]] = field(default_factory=list)
    far_r: list[tuple[int, int]] = field(default_factory=list)
    near_l: list[tuple[int, int]] = field(default_factory=list)
    near_r: list[tuple[int, int]] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        return {
            "far_l": len(self.far_l),
            "far_r": len(self.far_r),
            "near_l": len(self.near_l),
            "near_r": len(self.near_r),
        }


@dataclass
class CallState:
    banner: str = ""
    detail: str = ""
    call: str = ""
    frame_i: int = 0
    frame_n: int = 0
    playing: bool = False
    speed: float = 1.0
    metrics: str = ""
    kept_path: str | None = None
    discarded: bool = False
    note: str = ""
    confidence: float = 0.0
    confidence_note: str = ""


class WebSession:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._switch_lock = threading.Lock()
        self._switching = False

        self.mode: str = "demo"  # local | pi | demo
        self.demo_name: str | None = None
        self.phase: str = "idle"  # idle | watching | align | armed | deciding | replay
        self.source_ready: bool = False
        self.source_message: str = "Pick a source to begin"
        self.aligned: bool = False
        self.fps: float = 0.0
        self.ae_on: bool = False
        self.detect_armed: bool = False
        self.toast: str = ""

        self._cap_l: cv2.VideoCapture | None = None
        self._cap_r: cv2.VideoCapture | None = None
        self._frame_l: np.ndarray | None = None
        self._frame_r: np.ndarray | None = None
        self._jpeg_l: bytes = b""
        self._jpeg_r: bytes = b""
        self._orient = cam_orient.load_cam_orient()

        self.align = AlignClicks()
        self.plane_snap: dict | None = None
        self._load_plane()

        self.call = CallState()
        self._last_event: EventResult | None = None
        self._replay_frames_l: list[np.ndarray] = []
        self._replay_frames_r: list[np.ndarray] = []
        self._replay_stop = threading.Event()

        self._board_detect = False
        self._charuco_cfg = None
        self._decide_thread: threading.Thread | None = None
        self._replay_accum = 0.0
        self._last_frame_push = 0.0
        self._capture_paused = False
        self._live_post_ov: dict[str, Any] = {"key": None, "l": None, "r": None}

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._listeners: list[Callable[[dict], None]] = []
        self._pi_client = None

        self._start_loop()

    # —— public state ——
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            step = None
            if self.phase == "align":
                c = self.align.counts()
                cs = ui_helpers.get_calib_step(
                    c["far_l"], c["far_r"], False, False,
                    c["near_l"], c["near_r"],
                    plane_ready=self.aligned and c["far_l"] >= 2 and c["far_r"] >= 2,
                )
                step = {
                    "index": cs.index,
                    "side": cs.side,
                    "point": cs.point,
                    "title": cs.title,
                    "detail": cs.detail,
                    "done": cs.done,
                    "post": cs.post,
                }
            return {
                "mode": self.mode,
                "demo": self.demo_name,
                "phase": self.phase,
                "source_ready": self.source_ready,
                "source_message": self.source_message,
                "switching": self._switching,
                "aligned": self.aligned,
                "fps": round(self.fps, 1),
                "ae_on": self.ae_on,
                "detect_armed": self.detect_armed,
                "orient": self._orient.label(),
                "orient_left": self._orient.left.label(),
                "orient_right": self._orient.right.label(),
                "align_step": step,
                "align_counts": self.align.counts(),
                "call": {
                    "banner": self.call.banner,
                    "detail": self.call.detail,
                    "call": self.call.call,
                    "frame_i": self.call.frame_i,
                    "frame_n": self.call.frame_n,
                    "playing": self.call.playing,
                    "speed": self.call.speed,
                    "metrics": self.call.metrics,
                    "kept_path": self.call.kept_path,
                    "discarded": self.call.discarded,
                    "can_keep": bool(
                        self._last_event
                        and self._last_event.frames_l
                        and not self.call.discarded
                    ),
                    "note": self.call.note,
                    "confidence": round(float(self.call.confidence or 0.0), 0),
                    "confidence_note": self.call.confidence_note or "",
                },
                "board_detect": self._board_detect,
                "has_frames": self._frame_l is not None and self._frame_r is not None,
            }

    def subscribe(self, fn: Callable[[dict], None]) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(fn)

        def _unsub() -> None:
            with self._lock:
                if fn in self._listeners:
                    self._listeners.remove(fn)

        return _unsub

    def _broadcast(self, msg: dict) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(msg)
            except Exception:  # noqa: BLE001
                pass

    def _push_state(self) -> None:
        self._broadcast({"type": "state", "state": self.snapshot()})

    def get_jpegs(self) -> tuple[bytes, bytes]:
        with self._lock:
            return self._jpeg_l, self._jpeg_r

    # —— source switching ——
    def set_source(self, mode: str, demo: str | None = None) -> dict[str, Any]:
        mode = (mode or "").strip().lower()
        if mode not in ("local", "pi", "demo"):
            raise ValueError("mode must be local, pi, or demo")
        if not self._switch_lock.acquire(blocking=False):
            raise SOURCE_BUSY
        try:
            self._switching = True
            self._push_state()
            LOG.action(f"Switching source → {mode}" + (f" / {demo}" if demo else ""))
            self._stop_captures()
            with self._lock:
                self.mode = mode
                self.demo_name = demo
                self.phase = "idle"
                self.detect_armed = False
                self.source_ready = False
                self.source_message = f"Opening {mode}…"
                self._clear_call_locked()
            self._push_state()

            if mode == "demo":
                self._open_demo(demo)
            elif mode == "local":
                self._open_local()
            else:
                self._open_pi()

            with self._lock:
                self.source_ready = True
                self.phase = "watching"
                self.source_message = self._ready_message()
            LOG.info(self.source_message)
            self._push_state()
            return self.snapshot()
        except Exception as exc:
            with self._lock:
                self.source_ready = False
                self.source_message = str(exc)
                self.phase = "idle"
            LOG.error(str(exc), code=getattr(exc, "code", "SOURCE"))
            self._push_state()
            raise
        finally:
            self._switching = False
            self._switch_lock.release()
            self._push_state()

    def _ready_message(self) -> str:
        if self.mode == "demo":
            return f"Demo ready - {self.demo_name or 'first clip'}"
        if self.mode == "pi":
            s = get_settings()
            return f"Pi LIVE — {s.preview_host or 'auto'}:{s.preview_port}"
        return "Local cameras ready"

    def _stop_captures(self) -> None:
        self._replay_stop.set()
        self._capture_paused = True
        time.sleep(0.05)  # let the frame loop notice pause
        with self._lock:
            caps = (self._cap_l, self._cap_r)
            self._cap_l = self._cap_r = None
            pi = self._pi_client
            self._pi_client = None
            self._frame_l = self._frame_r = None
            self._jpeg_l = self._jpeg_r = b""
        for cap in caps:
            if cap is not None:
                try:
                    cap.release()
                except Exception:  # noqa: BLE001
                    pass
        if pi is not None:
            try:
                pi.stop()
            except Exception:  # noqa: BLE001
                pass

    def _open_demo(self, name: str | None) -> None:
        demo = get_demo(name)
        if demo is None:
            raise demo_missing(name or "")
        cap_l = _open_capture(str(demo.left))
        cap_r = _open_capture(str(demo.right))
        if not cap_l.isOpened() or not cap_r.isOpened():
            cap_l.release()
            cap_r.release()
            raise demo_missing(demo.name)
        # Prefer clip meta orient when present
        meta = demo.path / "meta.json"
        orient = cam_orient.orient_from_clip_meta(meta)
        if orient is not None:
            self._orient = orient
        else:
            self._orient = cam_orient.load_cam_orient(reload=True)
        self._cap_l, self._cap_r = cap_l, cap_r
        self.demo_name = demo.name
        self._capture_paused = False
        LOG.info(f"Opened demo {demo.label()}")

    def _open_local(self) -> None:
        s = get_settings()
        # Try common indices 0/1 then 0/2
        pairs = [(0, 1), (0, 2), (1, 2)]
        last_err = ""
        for a, b in pairs:
            cap_l = _open_capture(a)
            cap_r = _open_capture(b)
            ok_l = cap_l.isOpened()
            ok_r = cap_r.isOpened()
            if ok_l and ok_r:
                for cap in (cap_l, cap_r):
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, s.capture_width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.capture_height)
                self._cap_l, self._cap_r = cap_l, cap_r
                self._orient = cam_orient.load_cam_orient(reload=True)
                self._capture_paused = False
                LOG.info(f"Opened local cameras {a}/{b}")
                return
            last_err = f"indices {a}/{b} open L={ok_l} R={ok_r}"
            cap_l.release()
            cap_r.release()
        raise cam_open_failed("local", last_err)

    def _open_pi(self) -> None:
        s = get_settings()
        host = (s.preview_host or "").strip()
        if not host:
            raise pi_offline("(set preview_host in Settings)")
        try:
            from wreneye.preview_stream import PreviewClient
        except Exception as exc:  # noqa: BLE001
            raise pi_offline(host) from exc
        try:
            client = PreviewClient(host, int(s.preview_port))
            client.start()
            # Wait briefly for first frame
            deadline = time.time() + 3.0
            got = False
            while time.time() < deadline:
                pair = client.latest()
                if pair is not None:
                    got = True
                    break
                time.sleep(0.05)
            if not got:
                client.close()
                raise pi_offline(host)
            self._pi_client = client
            self._orient = cam_orient.load_cam_orient(reload=True)
            self._capture_paused = False
            LOG.info(f"Connected Pi preview {host}:{s.preview_port}")
        except Exception as exc:
            if hasattr(exc, "code"):
                raise
            raise pi_offline(host) from exc

    # —— frame loop ——
    def _start_loop(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="wreneye-web-frames", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._replay_stop.set()
        self._stop_captures()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        last_t = time.time()
        frames = 0
        while not self._stop.is_set():
            try:
                if self.phase == "replay" and self._replay_frames_l:
                    self._tick_replay()
                else:
                    self._tick_live()
                frames += 1
                now = time.time()
                if now - last_t >= 1.0:
                    self.fps = frames / (now - last_t)
                    frames = 0
                    last_t = now
                    self._push_state()
            except Exception as exc:  # noqa: BLE001
                LOG.error(f"Frame loop: {exc}")
                time.sleep(0.1)
            time.sleep(0.001)

    def _tick_live(self) -> None:
        if self._capture_paused or self.phase in ("deciding",):
            time.sleep(0.03)
            return
        fl = fr = None
        with self._lock:
            pi = self._pi_client
            cap_l, cap_r = self._cap_l, self._cap_r
            orient = self._orient
            mode = self.mode
        if pi is not None:
            pair = pi.latest()
            if pair is not None:
                fl, fr = pair[0], pair[1]
        elif cap_l is not None and cap_r is not None:
            ok_l, raw_l = cap_l.read()
            ok_r, raw_r = cap_r.read()
            if mode == "demo":
                if not ok_l or raw_l is None:
                    cap_l.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok_l, raw_l = cap_l.read()
                if not ok_r or raw_r is None:
                    cap_r.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok_r, raw_r = cap_r.read()
            if ok_l and ok_r and raw_l is not None and raw_r is not None:
                fl = cam_orient.orient_side(raw_l, "left", orient)
                fr = cam_orient.orient_side(raw_r, "right", orient)

        if fl is None or fr is None:
            time.sleep(0.02)
            return

        # Optional ChArUco overlay
        if self._board_detect:
            try:
                from wreneye.charuco_board import BoardConfig, detect_board
                cfg = self._charuco_cfg or BoardConfig()
                det_l = detect_board(fl, cfg, draw=True)
                det_r = detect_board(fr, cfg, draw=True)
                if det_l.overlay_bgr is not None:
                    fl = det_l.overlay_bgr
                if det_r.overlay_bgr is not None:
                    fr = det_r.overlay_bgr
            except Exception:  # noqa: BLE001
                pass

        # Subtle yellow posts on live / demo (not during Align clicks)
        if self.phase != "align" and bool(get_settings().show_plane):
            try:
                self._stamp_live_posts(fl, fr)
            except Exception:  # noqa: BLE001
                pass

        if self.phase == "align":
            try:
                c = self.align.counts()
                step = ui_helpers.get_calib_step(
                    c["far_l"], c["far_r"], False, False,
                    c["near_l"], c["near_r"],
                )
                # Yellow post rays + click marks (same as Qt Align)
                clicks = plane.ClickState()
                clicks.mode = step.post if step.post in ("far", "near") else "far"
                clicks.far_l = list(self.align.far_l)
                clicks.far_r = list(self.align.far_r)
                clicks.near_l = list(self.align.near_l)
                clicks.near_r = list(self.align.near_r)
                clicks.draw_on(fl, fr)
                ui_helpers.draw_calib_coach(fl, fr, step, time.time())
            except Exception:  # noqa: BLE001
                pass

        jl, jr = _jpeg(fl), _jpeg(fr)
        with self._lock:
            self._frame_l, self._frame_r = fl, fr
            self._jpeg_l, self._jpeg_r = jl, jr
        self._push_frames()

    def _push_frames(self) -> None:
        """Throttle WS frame events (~18 fps) so the UI stays smooth."""
        now = time.time()
        if now - self._last_frame_push < 0.055:
            return
        self._last_frame_push = now
        self._broadcast({"type": "frames", "left": True, "right": True, "ts": now})

    def _publish_replay_frame(self, *, force: bool = False) -> int:
        """Encode + push the current replay frame. Returns frame index."""
        with self._lock:
            n = len(self._replay_frames_l)
            if n == 0:
                return 0
            i = max(0, min(n - 1, int(self.call.frame_i)))
            self.call.frame_i = i
            self.call.frame_n = n
            fl = self._replay_frames_l[i]
            fr = self._replay_frames_r[i] if i < len(self._replay_frames_r) else fl
        jl, jr = _jpeg(fl), _jpeg(fr)
        with self._lock:
            self._jpeg_l, self._jpeg_r = jl, jr
            self._frame_l, self._frame_r = fl, fr
        if force:
            self._last_frame_push = 0.0
        self._push_frames()
        return i

    def _tick_replay(self) -> None:
        with self._lock:
            n = len(self._replay_frames_l)
            if n == 0:
                return
            prev_i = int(self.call.frame_i)
            speed = max(0.125, float(self.call.speed or 1.0))
            if self.call.playing:
                # Accumulate fractional frames so ½ / ¼ / ⅛ work correctly
                self._replay_accum += speed
                step = int(self._replay_accum)
                if step >= 1:
                    self._replay_accum -= step
                    self.call.frame_i = min(n - 1, self.call.frame_i + step)
                    if self.call.frame_i >= n - 1:
                        self.call.playing = False
                        self._replay_accum = 0.0
            i = max(0, min(n - 1, self.call.frame_i))
            if i != prev_i:
                self.call.metrics = self._metrics_for_frame(self._last_event, i)
        self._publish_replay_frame(force=i != prev_i)
        # State (frame index / metrics) a bit slower than frames — keeps WS light
        if i != prev_i or int(time.time() * 4) % 2 == 0:
            self._push_state()
        # Pause: don't spin the encoder as hard
        time.sleep(1.0 / 30.0 if self.call.playing else 1.0 / 12.0)

    # —— actions ——
    def action(self, name: str, payload: dict | None = None) -> dict[str, Any]:
        payload = payload or {}
        name = (name or "").strip().lower()
        handlers = {
            "arm": self.arm,
            "disarm": self.disarm,
            "align_start": self.align_start,
            "align_click": lambda: self.align_click(payload),
            "align_save": self.align_save,
            "align_reset": self.align_reset,
            "orient_cycle": lambda: self.orient_cycle(str(payload.get("side", "left"))),
            "keep_replay": lambda: self.keep_replay(payload),
            "discard_replay": self.discard_replay,
            "replay_play": lambda: self.replay_control("play"),
            "replay_pause": lambda: self.replay_control("pause"),
            "replay_toggle": lambda: self.replay_control("toggle"),
            "replay_step": lambda: self.replay_control("step", payload.get("delta", 1)),
            "replay_seek": lambda: self.replay_control("seek", payload.get("frame")),
            "replay_speed": lambda: self.replay_control("speed", payload.get("speed")),
            "close_call": self.close_call,
            "demo_next": self.demo_next,
            "demo_prev": self.demo_prev,
            "demo_rerun": self.demo_rerun,
            "board_detect_on": lambda: self.set_board_detect(True),
            "board_detect_off": lambda: self.set_board_detect(False),
            "home": self.home,
        }
        fn = handlers.get(name)
        if fn is None:
            raise ValueError(f"Unknown action: {name}")
        return fn()

    def home(self) -> dict[str, Any]:
        with self._lock:
            self.detect_armed = False
            if self.phase in ("replay", "deciding", "armed"):
                self.phase = "watching" if self.source_ready else "idle"
            self._clear_call_locked()
        LOG.action("Home — back to watching")
        self._push_state()
        return self.snapshot()

    def arm(self) -> dict[str, Any]:
        if not self.source_ready:
            raise ValueError("Source not ready — open Demo, Local cams, or Pi first")
        if self.phase == "deciding":
            return self.snapshot()
        if self.mode == "demo":
            return self._start_demo_decide()
        if not self.aligned and self.plane_snap is None:
            LOG.warn("Arm without plane — detect may lack Call geometry", code="PLANE_MISSING")
        with self._lock:
            self.detect_armed = True
            self.phase = "armed"
        LOG.action("Detect armed")
        if self._pi_client is not None:
            try:
                self._pi_client.send_arm(True)
            except Exception as exc:  # noqa: BLE001
                LOG.warn(f"Pi arm command failed: {exc}")
        self._push_state()
        return self.snapshot()

    def disarm(self) -> dict[str, Any]:
        with self._lock:
            self.detect_armed = False
            if self.phase == "armed":
                self.phase = "watching"
        if self._pi_client is not None:
            try:
                self._pi_client.send_arm(False)
            except Exception:  # noqa: BLE001
                pass
        LOG.action("Detect disarmed")
        self._push_state()
        return self.snapshot()

    def _start_demo_decide(self) -> dict[str, Any]:
        """Kick off demo decide on a worker thread so the UI stays responsive."""
        demo = get_demo(self.demo_name)
        if demo is None:
            raise demo_missing(self.demo_name or "")
        if self._decide_thread is not None and self._decide_thread.is_alive():
            return self.snapshot()
        with self._lock:
            self.phase = "deciding"
            self.detect_armed = True
            self._clear_call_locked()
        self._push_state()
        LOG.action(f"Running demo — {demo.name}", hint="Deciding in background…")

        def _worker() -> None:
            try:
                self._run_demo_decide_body(demo.name)
            except Exception as exc:  # noqa: BLE001
                LOG.error(f"Demo decide failed: {exc}", hint="Try another demo or check samples/")
                with self._lock:
                    self.phase = "watching" if self.source_ready else "idle"
                    self.detect_armed = False
                self._push_state()

        self._decide_thread = threading.Thread(
            target=_worker, name="wreneye-demo-decide", daemon=True,
        )
        self._decide_thread.start()
        return self.snapshot()

    def _run_demo_decide_body(self, demo_name: str) -> None:
        """Load demo frames, run YOLO decide when possible, open replay with overlays."""
        demo = get_demo(demo_name)
        if demo is None:
            raise demo_missing(demo_name)

        # Freeze LIVE readers while we load the clip once
        self._stop_captures()
        frames_l: list[np.ndarray] = []
        frames_r: list[np.ndarray] = []
        cap_l = _open_capture(str(demo.left))
        cap_r = _open_capture(str(demo.right))
        try:
            while True:
                ok_l, raw_l = cap_l.read()
                ok_r, raw_r = cap_r.read()
                if not ok_l or not ok_r or raw_l is None or raw_r is None:
                    break
                fl = cam_orient.orient_side(raw_l, "left", self._orient)
                fr = cam_orient.orient_side(raw_r, "right", self._orient)
                frames_l.append(fl)
                frames_r.append(fr)
                if len(frames_l) > 400:
                    break
        finally:
            cap_l.release()
            cap_r.release()

        if not frames_l:
            try:
                self._open_demo(demo.name)
            except Exception:  # noqa: BLE001
                pass
            raise demo_missing(demo.name)

        call = (demo.call or "goal").lower()
        if call in ("no_goal",):
            call = "no_cross"
        banner = {
            "goal": "POINT",
            "wide": "WIDE",
            "post": "OFF THE POST",
            "no_cross": "STILL IN PLAY",
        }.get(call, call.upper())

        result: EventResult | None = None
        try:
            result = self._try_real_decide(frames_l, frames_r)
        except Exception as exc:  # noqa: BLE001
            LOG.warn(f"Quality decide failed: {exc}", hint="Using expected demo call")

        if result is None:
            ec = EventCall.GOAL
            for member in EventCall:
                if member.value == call or member.name.lower() == call:
                    ec = member
                    break
            result = EventResult(
                call=ec,
                banner=banner,
                n_frames=len(frames_l),
                frames_l=frames_l,
                frames_r=frames_r,
                frames_l_clean=list(frames_l),
                frames_r_clean=list(frames_r),
                message=f"Demo expected · {banner}",
                clip_fps=15.0,
                confidence=40.0,
                confidence_note="demo expected call (no stereo decide)",
            )
            LOG.warn(
                "Demo replay without YOLO trail",
                hint="Align plane + keep models/football_yolov8n.pt for yellow box",
            )
        else:
            # Prefer model call; keep expected banner only if model had no stereo
            if int(getattr(result, "n_stereo", 0) or 0) < 1 and banner:
                result.banner = banner
                result.call = next(
                    (m for m in EventCall if m.value == call),
                    result.call,
                )
            result.frames_l_clean = list(frames_l)
            result.frames_r_clean = list(frames_r)
            result.frames_l = frames_l
            result.frames_r = frames_r
            result.clip_fps = result.clip_fps or 15.0

        detail = ui_helpers.explain_call(result.banner).meaning

        try:
            save_event(result, result.clip_fps or 15.0)
        except Exception as exc:  # noqa: BLE001
            LOG.warn(f"Auto-save event failed: {exc}")

        self._enter_replay(result, detail=detail)

        try:
            self._open_demo(demo.name)
            self._capture_paused = False
            with self._lock:
                self.source_ready = True
        except Exception as exc:  # noqa: BLE001
            LOG.warn(f"Could not resume demo preview: {exc}")
            self._capture_paused = False

    def _try_real_decide(
        self,
        frames_l: list[np.ndarray],
        frames_r: list[np.ndarray],
    ) -> EventResult | None:
        model_path = PROJECT_ROOT / "models" / "football_yolov8n.pt"
        if not model_path.is_file():
            return None
        from ultralytics import YOLO

        from wreneye import stereo_config as scfg
        from wreneye.event_pipeline import decide_from_dets, track_clip_quality
        from wreneye.event_pipeline import _build_trail_uvs as build_trail_uvs
        from wreneye.stereo_calibrate import make_proj_for_side
        from wreneye.stereo_config import camera_positions

        s = get_settings()
        model = YOLO(str(model_path))
        h, w = frames_l[0].shape[:2]
        data = self.plane_snap if isinstance(self.plane_snap, dict) else {}
        # Mouth / cam spacing = settings only (never plane.json / click span)
        baseline = float(s.baseline_m)
        behind = float(s.behind_m)
        h_left = float(data.get("h_left_deg", data.get("h_angle_deg", s.h_angle_deg)))
        h_right = float(data.get("h_right_deg", -abs(s.h_angle_deg)))
        v_angle = float(data.get("v_angle_deg", s.v_angle_deg))
        focal = float(data.get("focal_px", scfg.FOCAL_FX_SPEC))
        pos_l_t, pos_r_t = camera_positions(baseline, behind)
        pos_l = np.asarray(pos_l_t, dtype=np.float64)
        pos_r = np.asarray(pos_r_t, dtype=np.float64)
        P1 = make_proj_for_side("left", pos_l, h_left, v_angle, focal, w, h)
        P2 = make_proj_for_side("right", pos_r, h_right, v_angle, focal, w, h)
        dets, _stats = track_clip_quality(
            frames_l,
            frames_r,
            model=model,
            imgsz=s.imgsz,
            conf=s.yolo_conf,
            P1=P1,
            P2=P2,
            pos_l=pos_l,
            pos_r=pos_r,
            require_stereo=False,
        )
        if not dets:
            return None

        if self.plane_snap is not None or self.aligned:
            # Z=0 = Align posts/mouth plane (same as yellow overlay)
            plane_frame = None
            clicks = plane.ClickState()
            clicks.load_dict((data or {}).get("clicks") or {})
            if not clicks.both_posts_ready():
                clicks.far_l = list(self.align.far_l[:2])
                clicks.far_r = list(self.align.far_r[:2])
                clicks.near_l = list(self.align.near_l[:2])
                clicks.near_r = list(self.align.near_r[:2])
            if clicks.both_posts_ready():
                plane_frame, pnote = plane.fit_goal_plane_from_clicks(
                    clicks, P1, P2,
                    pos_l=pos_l, pos_r=pos_r,
                    baseline_fallback=baseline,
                )
                if plane_frame is None:
                    LOG.warn(f"Align plane fit skipped: {pnote}")
                else:
                    LOG.info(pnote)
            result = decide_from_dets(
                dets, P1, P2, pos_l, pos_r, baseline,
                plane_frame=plane_frame,
                align_clicks=clicks,
            )
        else:
            # Boxes + 2D trail without a plane (no 3D call)
            hits = sum(
                1
                for fd in dets
                if getattr(fd, "det_l", None) is not None or getattr(fd, "det_r", None) is not None
            )
            result = EventResult(
                call=EventCall.NO_CROSS,
                banner="STILL IN PLAY",
                n_frames=len(dets),
                n_stereo=0,
                dets=list(dets),
                frame_uv_l=build_trail_uvs(dets, side="l"),
                frame_uv_r=build_trail_uvs(dets, side="r"),
                message=f"Tracked ball ({hits} hits) — Align for 3D call",
            )
        result.frames_l = frames_l
        result.frames_r = frames_r
        result.frames_l_clean = [f.copy() for f in frames_l]
        result.frames_r_clean = [f.copy() for f in frames_r]
        result.clip_fps = 15.0
        result.dets = list(dets)
        return result

    def _stamp_live_posts(self, fl: np.ndarray, fr: np.ndarray) -> None:
        """Draw muted yellow uprights onto live frames (in place)."""
        if not (self.aligned or self.plane_snap):
            return
        kw = self._replay_plane_kwargs([fl], [fr])
        if not kw:
            return
        from wreneye.app_common import pin_from_clicks

        hl, wl = fl.shape[:2]
        hr, wr = fr.shape[:2]
        clicks = kw["clicks"]
        baseline = float(kw["baseline"])
        extend_up = float(kw["extend_up"])
        half = baseline / 2.0
        key = (
            hl, wl, hr, wr,
            round(baseline, 4),
            len(clicks.far_l), len(clicks.near_l),
            len(clicks.far_r), len(clicks.near_r),
            id(kw.get("snap_l")), id(kw.get("snap_r")),
        )
        cache = self._live_post_ov
        if cache.get("key") != key or cache.get("l") is None or cache.get("r") is None:
            Po1, Po2 = kw["Po1"], kw["Po2"]
            pos_ol, pos_or = kw["pos_ol"], kw["pos_or"]
            sn_l, sn_r = kw.get("snap_l"), kw.get("snap_r")
            vp_l = plane.resolve_post_vp(Po1, clicks.far_l, clicks.near_l)
            vp_r = plane.resolve_post_vp(Po2, clicks.far_r, clicks.near_r)
            pin_l = pin2_l = pin_r = pin2_r = None
            pin_xl = pin2_xl = pin_xr = pin2_xr = None
            if len(clicks.far_l) >= 2:
                pin_l, pin_xl = pin_from_clicks(
                    Po1, clicks.far_l, baseline, extend_up, +half,
                )
            if len(clicks.near_l) >= 2:
                pin2_l, pin2_xl = pin_from_clicks(
                    Po1, clicks.near_l, baseline, extend_up, -half,
                )
            if len(clicks.far_r) >= 2:
                pin_r, pin_xr = pin_from_clicks(
                    Po2, clicks.far_r, baseline, extend_up, -half,
                )
            if len(clicks.near_r) >= 2:
                pin2_r, pin2_xr = pin_from_clicks(
                    Po2, clicks.near_r, baseline, extend_up, +half,
                )
            cache["l"] = plane.build_plane_overlay(
                (hl, wl), Po1, baseline, extend_up,
                pos_ol, pos_or, "L", affine=sn_l,
                posts_only=True, compact=True,
                pin_uv=pin_l, pin_post_x=pin_xl, pin_vp=vp_l,
                pin2_uv=pin2_l, pin2_post_x=pin2_xl,
            )
            cache["r"] = plane.build_plane_overlay(
                (hr, wr), Po2, baseline, extend_up,
                pos_ol, pos_or, "R", affine=sn_r,
                posts_only=True, compact=True,
                pin_uv=pin_r, pin_post_x=pin_xr, pin_vp=vp_r,
                pin2_uv=pin2_r, pin2_post_x=pin2_xr,
            )
            cache["key"] = key

        # Soft blend — live posts stay subtle vs bright Align / replay yellow
        alpha = 0.38
        for frame, ov in ((fl, cache["l"]), (fr, cache["r"])):
            if ov is None or ov.shape[:2] != frame.shape[:2]:
                continue
            mask = ov.any(axis=2)
            if not mask.any():
                continue
            base = frame[mask].astype(np.float32)
            over = ov[mask].astype(np.float32)
            frame[mask] = np.clip(
                base * (1.0 - alpha) + over * alpha, 0, 255,
            ).astype(np.uint8)

    def _replay_plane_kwargs(
        self,
        frames_l: list[np.ndarray],
        frames_r: list[np.ndarray],
    ) -> dict[str, Any] | None:
        """Build stamp_replay_planes args from the saved Align plane, or None."""
        data = self.plane_snap
        if not data or not frames_l or not frames_r:
            return None
        try:
            from wreneye import stereo_config as scfg
            from wreneye.stereo_calibrate import make_proj_for_side

            s = get_settings()
            hl, wl = frames_l[0].shape[:2]
            hr, wr = frames_r[0].shape[:2]
            baseline = float(s.baseline_m)
            extend_up = float(data.get("extend_up_m", 3.0))
            h_left = float(data.get("h_left_deg", data.get("h_angle_deg", s.h_angle_deg)))
            h_right = float(data.get("h_right_deg", -abs(s.h_angle_deg)))
            v_angle = float(data.get("v_angle_deg", s.v_angle_deg))
            focal = float(data.get("focal_px", scfg.FOCAL_FX_SPEC))

            pos_ol = np.array([-baseline / 2.0, 0.0, 0.0], dtype=np.float64)
            pos_or = np.array([baseline / 2.0, 0.0, 0.0], dtype=np.float64)
            # Overlay cams at behind=0 (same as Align / Qt replay)
            Po1 = make_proj_for_side("left", pos_ol, h_left, v_angle, focal, wl, hl)
            Po2 = make_proj_for_side("right", pos_or, h_right, v_angle, focal, wr, hr)

            clicks = plane.ClickState()
            clicks.load_dict(data.get("clicks") or {})
            # Fall back to in-session Align clicks if plane.json has none
            if not clicks.both_posts_ready():
                clicks.far_l = list(self.align.far_l[:2])
                clicks.far_r = list(self.align.far_r[:2])
                clicks.near_l = list(self.align.near_l[:2])
                clicks.near_r = list(self.align.near_r[:2])
            if not clicks.both_posts_ready():
                return None

            snap_l = data.get("overlay_snap_left")
            snap_r = data.get("overlay_snap_right")
            snap_l_arr = None if snap_l is None else np.asarray(snap_l, dtype=np.float64)
            snap_r_arr = None if snap_r is None else np.asarray(snap_r, dtype=np.float64)

            aw = int(data.get("image_width") or wl)
            ah = int(data.get("image_height") or hl)
            return {
                "Po1": Po1,
                "Po2": Po2,
                "pos_ol": pos_ol,
                "pos_or": pos_or,
                "baseline": baseline,
                "extend_up": extend_up,
                "snap_l": snap_l_arr,
                "snap_r": snap_r_arr,
                "clicks": clicks,
                "align_wh": (aw, ah),
            }
        except Exception as exc:  # noqa: BLE001
            LOG.warn(f"Replay plane args failed: {exc}")
            return None

    def _enter_replay(self, result: EventResult, *, detail: str = "") -> None:
        # Bake goal plane + yellow box + trail onto display frames
        try:
            from wreneye.app_common import bake_replay_overlays

            src_l = list(
                getattr(result, "frames_l_clean", None) or result.frames_l or []
            )
            src_r = list(
                getattr(result, "frames_r_clean", None) or result.frames_r or []
            )
            plane_kw = self._replay_plane_kwargs(src_l, src_r)
            painted_l, painted_r = bake_replay_overlays(
                result, copy_frames=True, plane_kwargs=plane_kw,
            )
            if painted_l and painted_r:
                result.frames_l = painted_l
                result.frames_r = painted_r
            elif plane_kw is None and not self.aligned:
                LOG.warn(
                    "Replay without goal plane",
                    hint="Align + Save plane so posts show in Call",
                )
        except Exception as exc:  # noqa: BLE001
            LOG.warn(f"Replay overlay bake skipped: {exc}")

        s = get_settings()
        metrics0 = self._metrics_for_frame(result, 0)
        conf = float(getattr(result, "confidence", 0.0) or 0.0)
        conf_note = str(getattr(result, "confidence_note", "") or "")
        with self._lock:
            self._last_event = result
            self._replay_frames_l = list(result.frames_l)
            self._replay_frames_r = list(result.frames_r)
            self.phase = "replay"
            self.detect_armed = False
            self.call = CallState(
                banner=result.banner,
                detail=detail or result.message,
                call=getattr(result.call, "value", str(result.call)),
                frame_i=0,
                frame_n=len(result.frames_l),
                playing=True,
                speed=0.5,
                metrics=metrics0
                or ui_helpers.format_crossing_summary(
                    result.crossing_xyz,
                    float(getattr(result, "call_baseline_m", 0.0) or s.baseline_m),
                    call_banner=result.banner,
                    call_x_m=getattr(result, "call_x_m", None),
                    from_2d_bar=bool(getattr(result, "from_2d_bar", False)),
                ),
                confidence=conf,
                confidence_note=conf_note,
            )
        self._replay_stop.clear()
        conf_txt = f" · {conf:.0f}%" if conf > 0 else ""
        LOG.info(f"Call — {result.banner}{conf_txt}", detail=detail or conf_note)
        self._push_state()

    def _metrics_for_frame(self, result: EventResult | None, frame_i: int) -> str:
        if result is None:
            return ""
        s = get_settings()
        call_base = float(getattr(result, "call_baseline_m", 0.0) or 0.0) or float(
            s.baseline_m
        )
        from_2d = bool(getattr(result, "from_2d_bar", False))
        call_x = getattr(result, "call_x_m", None)
        xyz = None
        if result.frame_xyz and 0 <= frame_i < len(result.frame_xyz):
            xyz = result.frame_xyz[frame_i]
        xyz_world = None
        world_list = getattr(result, "frame_xyz_world", None) or []
        if world_list and 0 <= frame_i < len(world_list):
            xyz_world = world_list[frame_i]
        # Prefer per-frame 3D when available (plane-frame XYZ + world for range)
        if xyz is not None:
            try:
                from wreneye.stereo_config import camera_positions

                pos_l_t, pos_r_t = camera_positions(s.baseline_m, s.behind_m)
                return ui_helpers.format_frame_metrics(
                    xyz,
                    np.asarray(pos_l_t, dtype=np.float64),
                    np.asarray(pos_r_t, dtype=np.float64),
                    frame_i=frame_i,
                    frame_n=result.n_frames or len(result.frames_l),
                    crossing_xyz=result.crossing_xyz,
                    baseline_m=call_base,
                    call_banner=result.banner,
                    xyz_world=xyz_world,
                    from_2d_bar=from_2d,
                    call_x_m=call_x,
                )
            except Exception:  # noqa: BLE001
                pass
        # Fall back to image UV from trail / det
        uv = None
        if result.frame_uv_l and 0 <= frame_i < len(result.frame_uv_l):
            uv = result.frame_uv_l[frame_i]
        if uv is None and result.frame_uv_r and 0 <= frame_i < len(result.frame_uv_r):
            uv = result.frame_uv_r[frame_i]
        lines = [
            ui_helpers.format_crossing_summary(
                result.crossing_xyz,
                call_base,
                call_banner=result.banner,
                call_x_m=call_x,
                from_2d_bar=from_2d,
            )
        ]
        if uv is not None:
            lines.append(f"Image  u {uv[0]:.0f}  v {uv[1]:.0f}")
        else:
            lines.append("No ball this frame")
        if xyz is None:
            lines.append("No 3D this frame (need both cameras)")
        return "\n".join(lines)

    def _clear_call_locked(self) -> None:
        self.call = CallState()
        self._last_event = None
        self._replay_frames_l = []
        self._replay_frames_r = []

    def close_call(self) -> dict[str, Any]:
        with self._lock:
            self._clear_call_locked()
            self.phase = "watching" if self.source_ready else "idle"
        LOG.action("Closed call — watching")
        self._push_state()
        return self.snapshot()

    def keep_replay(self, payload: dict | str | None = None) -> dict[str, Any]:
        """
        Save the current Call clip.

        payload: name/title, note, label (truth), call_correct (bool|None)
        Legacy: a bare note string is still accepted.
        """
        if isinstance(payload, str):
            payload = {"note": payload}
        payload = payload or {}
        title = str(payload.get("name") or payload.get("title") or "").strip()
        note = str(payload.get("note") or "").strip()
        truth = str(
            payload.get("outcome")
            or payload.get("label")
            or payload.get("truth_label")
            or ""
        ).strip()
        place = str(payload.get("place") or "").strip()
        verdict = str(payload.get("verdict") or "").strip()
        raw_correct = payload.get("call_correct", payload.get("correct"))
        call_correct: bool | None = None
        if verdict:
            from wreneye.clip_catalog import normalize_verdict, verdict_to_bool

            call_correct = verdict_to_bool(normalize_verdict(verdict))
        elif isinstance(raw_correct, str):
            token = raw_correct.strip().lower()
            if token in ("1", "true", "yes", "y", "correct"):
                call_correct = True
            elif token in ("0", "false", "no", "n", "wrong", "incorrect"):
                call_correct = False
            else:
                call_correct = None
        elif isinstance(raw_correct, bool):
            call_correct = raw_correct
        elif raw_correct is not None:
            call_correct = bool(raw_correct)

        with self._lock:
            if self.call.discarded:
                raise KEEP_NO_FRAMES
            if self.call.kept_path:
                path = self.call.kept_path
                LOG.info(f"Already kept → {path}")
                return {
                    "ok": True,
                    "path": path,
                    "already": True,
                    "state": self.snapshot(),
                }
            ev = self._last_event
            auto_call = getattr(ev.call, "value", str(ev.call)) if ev is not None else ""
        if ev is None or not ev.frames_l:
            raise KEEP_NO_FRAMES

        # If they said the auto call was correct and didn't pick a truth label, use auto
        if call_correct is True and not truth and auto_call:
            truth = str(auto_call)
        path = save_kept_recording(
            ev,
            fps=ev.clip_fps or 15.0,
            title=title,
            note=note,
            truth_label=truth,
            call_correct=call_correct,
            place=place,
            verdict=verdict,
        )
        if not path:
            raise KEEP_NO_FRAMES

        folder_id = Path(path).name
        if truth:
            try:
                from wreneye import labels_store

                labels_store.set_label(
                    folder_id,
                    truth,
                    note=note,
                    source="saved",
                    auto_call=str(auto_call or ""),
                    call_correct=call_correct,
                    title=title,
                )
            except Exception as exc:  # noqa: BLE001
                LOG.warn(f"Could not write label on Keep: {exc}")

        with self._lock:
            self.call.kept_path = path
            self.call.note = note or title
        LOG.action(
            f"Kept replay → {path}",
            detail=title or "",
            hint="Open Label → Kept to review",
        )
        self._push_state()
        return {
            "ok": True,
            "path": path,
            "id": folder_id,
            "already": False,
            "state": self.snapshot(),
        }

    def discard_replay(self) -> dict[str, Any]:
        with self._lock:
            self.call.discarded = True
            # Release heavy frames but keep banner
            if self._last_event is not None:
                self._last_event.frames_l = []
                self._last_event.frames_r = []
                self._last_event.frames_l_clean = []
                self._last_event.frames_r_clean = []
        LOG.action("Discarded replay (auto event may still exist)")
        self._push_state()
        return self.snapshot()

    def replay_control(self, kind: str, value: Any = None) -> dict[str, Any]:
        refresh = False
        with self._lock:
            n = max(1, len(self._replay_frames_l) or int(self.call.frame_n) or 1)
            if kind == "play":
                self.call.playing = True
                self._replay_accum = 0.0
            elif kind == "pause":
                self.call.playing = False
                self._replay_accum = 0.0
                refresh = True
            elif kind == "toggle":
                self.call.playing = not self.call.playing
                self._replay_accum = 0.0
                refresh = not self.call.playing
            elif kind == "step":
                # Exactly one frame (or |delta| frames) — pause first so the
                # replay tick cannot race ahead of this seek.
                delta = int(value) if value is not None else 1
                if delta == 0:
                    delta = 1
                self.call.playing = False
                self._replay_accum = 0.0
                self.call.frame_n = n
                self.call.frame_i = max(0, min(n - 1, int(self.call.frame_i) + delta))
                self.call.metrics = self._metrics_for_frame(self._last_event, self.call.frame_i)
                refresh = True
            elif kind == "seek" and value is not None:
                self.call.playing = False
                self._replay_accum = 0.0
                self.call.frame_n = n
                self.call.frame_i = max(0, min(n - 1, int(value)))
                self.call.metrics = self._metrics_for_frame(self._last_event, self.call.frame_i)
                refresh = True
            elif kind == "speed" and value is not None:
                self.call.speed = float(value)
                self._replay_accum = 0.0
        if refresh:
            self._publish_replay_frame(force=True)
        self._push_state()
        return self.snapshot()

    def demo_next(self) -> dict[str, Any]:
        demos = list_demos()
        if not demos:
            raise demo_missing()
        names = [d.name for d in demos]
        cur = self.demo_name or names[0]
        try:
            i = names.index(cur)
        except ValueError:
            i = 0
        nxt = names[(i + 1) % len(names)]
        return self.set_source("demo", nxt)

    def demo_prev(self) -> dict[str, Any]:
        demos = list_demos()
        if not demos:
            raise demo_missing()
        names = [d.name for d in demos]
        cur = self.demo_name or names[0]
        try:
            i = names.index(cur)
        except ValueError:
            i = 0
        prv = names[(i - 1) % len(names)]
        return self.set_source("demo", prv)

    def demo_rerun(self) -> dict[str, Any]:
        if self.mode != "demo":
            raise ValueError("Not in demo mode")
        return self.arm()

    # —— align ——
    def align_start(self) -> dict[str, Any]:
        with self._lock:
            self.phase = "align"
            self.detect_armed = False
            self.align = AlignClicks()
        LOG.action("Align started — click posts")
        self._push_state()
        return self.snapshot()

    def align_reset(self) -> dict[str, Any]:
        with self._lock:
            self.align = AlignClicks()
            self.aligned = False
        LOG.action("Align clicks reset")
        self._push_state()
        return self.snapshot()

    def align_click(self, payload: dict) -> dict[str, Any]:
        if self.phase != "align":
            raise ValueError("Not in align mode")
        side = str(payload.get("side", "")).upper()[:1]
        if side not in ("L", "R"):
            raise ValueError("side must be L or R")
        x = float(payload.get("x", -1))
        y = float(payload.get("y", -1))
        view_w = int(payload.get("view_w") or payload.get("viewW") or 0)
        view_h = int(payload.get("view_h") or payload.get("viewH") or 0)
        with self._lock:
            frame = self._frame_l if side == "L" else self._frame_r
        if frame is None:
            raise ValueError("No frame yet")
        fh, fw = frame.shape[:2]
        if view_w > 0 and view_h > 0:
            mapped = _letterbox_click(x, y, view_w, view_h, fw, fh)
            if mapped is None:
                raise ValueError("Click outside the image")
            fx, fy = mapped
        else:
            fx, fy = int(x), int(y)

        c = self.align.counts()
        step = ui_helpers.get_calib_step(
            c["far_l"], c["far_r"], False, False, c["near_l"], c["near_r"],
        )
        if step.done:
            raise align_need_more("Align already complete — press Save plane")
        if step.side != side:
            raise align_wrong_side("LEFT" if step.side == "L" else "RIGHT")

        pt = (fx, fy)
        if step.side == "L" and step.post == "far":
            self.align.far_l.append(pt)
        elif step.side == "L" and step.post == "near":
            self.align.near_l.append(pt)
        elif step.side == "R" and step.post == "far":
            self.align.far_r.append(pt)
        else:
            self.align.near_r.append(pt)

        LOG.action(f"Align click {side} ({fx},{fy}) — {step.title}")
        self._push_state()
        return self.snapshot()

    def align_save(self) -> dict[str, Any]:
        c = self.align.counts()
        step = ui_helpers.get_calib_step(
            c["far_l"], c["far_r"], False, False, c["near_l"], c["near_r"],
        )
        if not (c["far_l"] >= 2 and c["far_r"] >= 2 and c["near_l"] >= 2 and c["near_r"] >= 2):
            raise align_need_more(step.detail)

        with self._lock:
            fl = self._frame_l
            fr = self._frame_r
        if fl is None or fr is None:
            raise ValueError("No frame for plane snap")
        h, w = fl.shape[:2]
        hr, wr = fr.shape[:2]
        s = get_settings()

        clicks = plane.ClickState()
        clicks.far_l = list(self.align.far_l[:2])
        clicks.far_r = list(self.align.far_r[:2])
        clicks.near_l = list(self.align.near_l[:2])
        clicks.near_r = list(self.align.near_r[:2])

        from wreneye import stereo_config as scfg
        from wreneye.app_common import lock_align_geometry
        from wreneye.stereo_calibrate import make_proj_for_side
        from wreneye.stereo_config import camera_positions

        focal = float(scfg.FOCAL_FX_SPEC)
        pos_l_t, pos_r_t = camera_positions(s.baseline_m, s.behind_m)
        pos_l = np.asarray(pos_l_t, dtype=np.float64)
        pos_r = np.asarray(pos_r_t, dtype=np.float64)
        # Overlay uses behind=0 convenience poses (same as live Align)
        pos_ol = np.array([-s.baseline_m / 2.0, 0.0, 0.0], dtype=np.float64)
        pos_or = np.array([s.baseline_m / 2.0, 0.0, 0.0], dtype=np.float64)
        h_left = float(s.h_angle_deg)
        h_right = -abs(float(s.h_angle_deg))
        P1 = make_proj_for_side("left", pos_l, h_left, s.v_angle_deg, focal, w, h)
        P2 = make_proj_for_side("right", pos_r, h_right, s.v_angle_deg, focal, wr, hr)
        Po1 = make_proj_for_side("left", pos_ol, h_left, s.v_angle_deg, focal, w, h)
        Po2 = make_proj_for_side("right", pos_or, h_right, s.v_angle_deg, focal, wr, hr)
        extend_up = 3.0
        ok, snap_l, snap_r, note = lock_align_geometry(
            clicks, P1, P2, Po1, Po2, s.baseline_m, extend_up, None, None,
        )
        if not ok:
            raise align_need_more(note or "Plane lock failed")

        plane.save_plane(
            s.baseline_m,
            s.behind_m,
            s.h_angle_deg,
            s.v_angle_deg,
            extend_up,
            focal,
            w,
            h,
            clicks,
            int(self._orient.left.rotate_deg),
            h_left=h_left,
            h_right=h_right,
            snap_l=snap_l,
            snap_r=snap_r,
            flip_ud=bool(self._orient.left.flip_ud),
        )
        self.plane_snap = plane.load_plane() or {"ok": True}
        self.aligned = True
        self._live_post_ov = {"key": None, "l": None, "r": None}
        with self._lock:
            self.phase = "watching"
        LOG.action(f"Plane saved → {plane.PLANE_PATH}", detail=note)
        self._push_state()
        return self.snapshot()

    def _load_plane(self) -> None:
        try:
            data = plane.load_plane()
            if data:
                self.plane_snap = data
                self.aligned = True
        except Exception:  # noqa: BLE001
            self.plane_snap = None
            self.aligned = False

    def orient_cycle(self, side: str) -> dict[str, Any]:
        self._orient = cam_orient.cycle_and_save(side)
        LOG.action(f"Orient {side}: {self._orient.label()}")
        self._push_state()
        return self.snapshot()

    def set_board_detect(self, on: bool) -> dict[str, Any]:
        self._board_detect = bool(on)
        LOG.action(f"Board detect {'on' if on else 'off'}")
        self._push_state()
        return self.snapshot()

    def capture_for_lens(self, side: str) -> np.ndarray:
        with self._lock:
            frame = self._frame_l if side.lower().startswith("l") else self._frame_r
            if frame is None:
                raise ValueError("No live frame — open a source first")
            return frame.copy()


SESSION = WebSession()
