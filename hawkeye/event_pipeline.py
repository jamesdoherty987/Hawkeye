"""
Event-driven ball pipeline for Pi-efficient Hawkeye Play.

Live phases (main thread):
  WATCH   → motion only + pre-roll ring
  CONFIRM → YOLO when motion wakes
  RECORD  → buffer clip until ball lost on both cams

Decide runs in a background worker on the finished clip (dets collected
live — no full YOLO re-pass by default) and returns GOAL / WIDE / POST / NO_CROSS.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from queue import Empty, Full, Queue
import cv2
import numpy as np

from hawkeye import stereo_config as cfg
from hawkeye import stereo_plane_calib as plane
from hawkeye.sky_motion import (
    SkyMotionDetector,
    box_overlaps_motion,
    is_significant_motion,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVENTS_DIR = PROJECT_ROOT / "exports" / "stereo" / "events"

# Pi-friendly defaults (overridden by hawkeye.toml via settings.apply_settings)
PRE_ROLL_S = 1.2
LOST_S = 0.8
CONFIRM_ARM_S = 1.4
MIN_TRACK_FRAMES = 6
MAX_BUFFER_S = 12.0
BUFFER_SCALE = 0.5
DEFAULT_IMGSZ = 416  # laptop from-Pi decide; edge Pi does not run YOLO
MIN_STEREO_FOR_CALL = 2
# Cap YOLO passes on long Pi clips so the UI does not freeze for minutes
MAX_YOLO_PASSES = 120  # denser boxes on long Pi clips (laptop GPU can take it)


class PlayPhase(Enum):
    WATCH = auto()
    CONFIRM = auto()
    RECORD = auto()


class EventCall(str, Enum):
    GOAL = "goal"
    WIDE = "wide"
    POST = "post"          # crossed while overlapping a post (directly above)
    NO_CROSS = "no_cross"
    SHORT = "short"
    BUSY = "busy"


@dataclass
class FrameDet:
    """Optional per-camera detection for one recorded frame (display / decide)."""

    det_l: tuple | None = None  # (cx, cy, conf, xyxy)
    det_r: tuple | None = None


@dataclass
class EventResult:
    call: EventCall
    banner: str
    path_xyz: list[tuple[float, float, float]] = field(default_factory=list)
    # Per-frame 3D (aligned with dets/frames); None when stereo failed that frame.
    frame_xyz: list[tuple[float, float, float] | None] = field(default_factory=list)
    crossing_xyz: tuple[float, float, float] | None = None
    n_frames: int = 0
    n_stereo: int = 0
    frames_l: list[np.ndarray] = field(default_factory=list)
    frames_r: list[np.ndarray] = field(default_factory=list)
    dets: list[FrameDet] = field(default_factory=list)
    saved_path: str | None = None
    message: str = ""
    clip_fps: float = 0.0  # source capture rate for replay timing


def shrink(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 0.999:
        return frame.copy()
    h, w = frame.shape[:2]
    return cv2.resize(
        frame,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


class PreRoll:
    """Rolling pre-roll of downscaled frames."""

    def __init__(self, seconds: float, fps_guess: float, scale: float) -> None:
        self.scale = scale
        self._seconds = seconds
        n = max(2, int(seconds * max(fps_guess, 10.0)))
        self.left: deque[np.ndarray] = deque(maxlen=n)
        self.right: deque[np.ndarray] = deque(maxlen=n)

    def resize_for_fps(self, fps: float) -> None:
        n = max(2, int(self._seconds * max(fps, 10.0)))
        if self.left.maxlen != n:
            self.left = deque(self.left, maxlen=n)
            self.right = deque(self.right, maxlen=n)

    def push(self, frame_l: np.ndarray, frame_r: np.ndarray) -> None:
        self.left.append(shrink(frame_l, self.scale))
        self.right.append(shrink(frame_r, self.scale))

    def snapshot(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        return list(self.left), list(self.right)

    def clear(self) -> None:
        self.left.clear()
        self.right.clear()


@dataclass
class RecordBuffer:
    frames_l: list[np.ndarray] = field(default_factory=list)
    frames_r: list[np.ndarray] = field(default_factory=list)
    dets: list[FrameDet] = field(default_factory=list)
    last_det_l: float = -1e9
    last_det_r: float = -1e9
    started: float = 0.0

    def clear(self) -> None:
        self.frames_l.clear()
        self.frames_r.clear()
        self.dets.clear()
        self.last_det_l = -1e9
        self.last_det_r = -1e9
        self.started = 0.0

    def both_lost(self, now: float, lost_s: float) -> bool:
        return (now - self.last_det_l) > lost_s and (now - self.last_det_r) > lost_s

    def start_from_preroll(
        self,
        pre_l: list[np.ndarray],
        pre_r: list[np.ndarray],
        now: float,
        det_l,
        det_r,
    ) -> None:
        self.clear()
        self.frames_l = list(pre_l)
        self.frames_r = list(pre_r)
        self.dets = [FrameDet() for _ in range(len(self.frames_l))]
        if self.dets:
            self.dets[-1] = FrameDet(det_l=det_l, det_r=det_r)
        self.started = now
        if det_l is not None:
            self.last_det_l = now
        if det_r is not None:
            self.last_det_r = now


def scale_det_to_buffer(det, src_wh: tuple[int, int], dst_wh: tuple[int, int]):
    if det is None:
        return None
    sx = dst_wh[0] / max(src_wh[0], 1)
    sy = dst_wh[1] / max(src_wh[1], 1)
    cx, cy, conf, xyxy = det
    xyxy = np.asarray(xyxy, dtype=np.float64).copy()
    xyxy[0] *= sx
    xyxy[2] *= sx
    xyxy[1] *= sy
    xyxy[3] *= sy
    return float(cx) * sx, float(cy) * sy, float(conf), xyxy


def _call_to_event(call: str) -> EventCall | None:
    if call == "goal":
        return EventCall.GOAL
    if call == "wide":
        return EventCall.WIDE
    if call == "post":
        return EventCall.POST
    return None


def _banner_for(call: EventCall, n_stereo: int) -> str:
    if call == EventCall.GOAL:
        return "GOAL"
    if call == EventCall.WIDE:
        return "WIDE"
    if call == EventCall.POST:
        return "ON POST"
    if n_stereo == 0:
        # Not a stereo bug by itself — ball never locked in BOTH cams for 3D
        return "NO 3D"
    return "NO CROSS"


def _interpolate_crossing(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    z_plane: float,
) -> tuple[float, float, float]:
    """Linear interpolate A→B to the plane depth z_plane."""
    za, zb = a[2], b[2]
    if abs(za - zb) < 1e-9:
        return b
    t = (za - z_plane) / (za - zb)
    t = float(np.clip(t, 0.0, 1.0))
    return (
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
    )


def decide_from_dets(
    dets: list[FrameDet],
    P1: np.ndarray,
    P2: np.ndarray,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
    baseline: float,
) -> EventResult:
    """
    Rebuild stereo path and find the first field→plane crossing.

    Uses interpolation between consecutive stereo samples so a ball that
    jumps from Z=+0.3 to Z=−0.2 still gets a fair X at the plane.
    """
    path: list[tuple[float, float, float]] = []
    frame_xyz: list[tuple[float, float, float] | None] = []
    samples: list[tuple[float, float, float]] = []
    z_gate = float(plane.PLANE_CROSS_M)
    radius = float(cfg.BALL_RADIUS_M)

    for fd in dets:
        xyz = plane.estimate_ball_xyz(fd.det_l, fd.det_r, P1, P2, pos_l, pos_r)
        if xyz is None:
            frame_xyz.append(None)
            continue
        x, y, z = map(float, xyz)
        pt = (x, y, z)
        path.append(pt)
        frame_xyz.append(pt)
        samples.append(pt)

    n_stereo = len(samples)
    final = EventCall.NO_CROSS
    crossing: tuple[float, float, float] | None = None
    note = f"stereo pts={n_stereo}/{len(dets)}"

    # 1) Prefer a clear Z crossing between consecutive stereo samples
    if n_stereo >= MIN_STEREO_FOR_CALL:
        for a, b in zip(samples, samples[1:]):
            if a[2] > z_gate and b[2] <= z_gate:
                cross = _interpolate_crossing(a, b, z_gate)
                raw = plane.live_ball_call(cross[0], min(cross[2], z_gate), baseline, radius)
                ev = _call_to_event(raw)
                if ev is not None:
                    final = ev
                    crossing = cross
                    note += f"; cross Z {a[2]:+.2f}→{b[2]:+.2f}"
                    break

    # 2) Fallback: already through on first good samples (clip started late)
    if final == EventCall.NO_CROSS and n_stereo >= MIN_STEREO_FOR_CALL:
        through = [p for p in samples if p[2] <= z_gate]
        field = [p for p in samples if p[2] > z_gate]
        if through and field:
            # had both sides but no adjacent pair — use first through point
            cross = through[0]
            raw = plane.live_ball_call(cross[0], cross[2], baseline, radius)
            ev = _call_to_event(raw)
            if ev is not None:
                final = ev
                crossing = cross
                note += "; cross via through-sample"
        elif through and not field:
            # entire stereo path already behind plane
            cross = through[0]
            raw = plane.live_ball_call(cross[0], cross[2], baseline, radius)
            ev = _call_to_event(raw)
            if ev is not None:
                final = ev
                crossing = cross
                note += "; path already through"

    if n_stereo < MIN_STEREO_FOR_CALL and final == EventCall.NO_CROSS:
        if n_stereo == 0:
            note += "; ball not locked in both cameras (no stereo 3D)"
        else:
            note += "; need ≥2 stereo pts for a plane crossing"

    return EventResult(
        call=final,
        banner=_banner_for(final, n_stereo),
        path_xyz=path,
        frame_xyz=frame_xyz,
        crossing_xyz=crossing,
        n_frames=len(dets),
        n_stereo=n_stereo,
        message=note,
    )


def save_event(
    result: EventResult,
    fps: float,
) -> str | None:
    """Save side-by-side MP4 + JSON call under exports/stereo/events/."""
    if not result.frames_l or not result.frames_r:
        return None
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = EVENTS_DIR / f"event_{stamp}_{result.call.value}"
    mp4 = stem.with_suffix(".mp4")
    meta = stem.with_suffix(".json")

    h = max(result.frames_l[0].shape[0], result.frames_r[0].shape[0])

    def fit(img: np.ndarray) -> np.ndarray:
        if img.shape[0] == h:
            return img
        scale = h / img.shape[0]
        return cv2.resize(
            img, (max(1, int(img.shape[1] * scale)), h), interpolation=cv2.INTER_AREA,
        )

    sample = np.hstack([fit(result.frames_l[0]), fit(result.frames_r[0])])
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(mp4), fourcc, max(fps, 8.0), (sample.shape[1], sample.shape[0]),
    )
    try:
        for fl, fr in zip(result.frames_l, result.frames_r):
            writer.write(np.hstack([fit(fl), fit(fr)]))
    finally:
        writer.release()

    payload = {
        "call": result.call.value,
        "banner": result.banner,
        "n_frames": result.n_frames,
        "n_stereo": result.n_stereo,
        "crossing_xyz": list(result.crossing_xyz) if result.crossing_xyz else None,
        "path_xyz": [list(p) for p in result.path_xyz],
        "message": result.message,
        "video": mp4.name,
    }
    meta.write_text(json.dumps(payload, indent=2))
    result.saved_path = str(mp4)
    return str(mp4)


@dataclass
class _Job:
    dets: list[FrameDet]
    frames_l: list[np.ndarray]
    frames_r: list[np.ndarray]
    P1: np.ndarray
    P2: np.ndarray
    pos_l: np.ndarray
    pos_r: np.ndarray
    baseline: float
    fps: float


class DecideWorker:
    """Single background worker with one pending slot (never drop the latest clip)."""

    def __init__(self) -> None:
        self._q: Queue = Queue(maxsize=1)
        self._lock = threading.Lock()
        self._busy = False
        self._pending: _Job | None = None
        self._latest: EventResult | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="hawkeye-decide", daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy or self._pending is not None

    def submit(
        self,
        dets: list[FrameDet],
        frames_l: list[np.ndarray],
        frames_r: list[np.ndarray],
        P1: np.ndarray,
        P2: np.ndarray,
        pos_l: np.ndarray,
        pos_r: np.ndarray,
        baseline: float,
        fps: float,
    ) -> bool:
        """Queue job now, or keep as pending if worker is busy. Always accepts latest."""
        job = _Job(
            dets=list(dets),
            frames_l=list(frames_l),
            frames_r=list(frames_r),
            P1=P1.copy(),
            P2=P2.copy(),
            pos_l=pos_l.copy(),
            pos_r=pos_r.copy(),
            baseline=float(baseline),
            fps=float(fps),
        )
        try:
            self._q.put_nowait(job)
            with self._lock:
                self._pending = None
            return True
        except Full:
            with self._lock:
                self._pending = job
            return False

    def pump(self) -> None:
        """Submit a stashed pending job once the queue has room."""
        with self._lock:
            job = self._pending
        if job is None:
            return
        try:
            self._q.put_nowait(job)
            with self._lock:
                if self._pending is job:
                    self._pending = None
        except Full:
            pass

    def pop_result(self) -> EventResult | None:
        with self._lock:
            out = self._latest
            self._latest = None
            return out

    def shutdown(self) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(None)  # type: ignore[arg-type]
        except Full:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._q.get(timeout=0.2)
            except Empty:
                continue
            if job is None:
                break
            with self._lock:
                self._busy = True
            try:
                result = decide_from_dets(
                    job.dets, job.P1, job.P2, job.pos_l, job.pos_r, job.baseline,
                )
                result.frames_l = job.frames_l
                result.frames_r = job.frames_r
                result.dets = job.dets
                result.n_frames = len(job.frames_l)
                result.clip_fps = float(job.fps)
                if len(job.frames_l) < MIN_TRACK_FRAMES:
                    result.call = EventCall.SHORT
                    result.banner = "TOO SHORT"
                    result.message = "clip too short"
                else:
                    try:
                        save_event(result, job.fps)
                    except Exception as exc:  # noqa: BLE001
                        result.message = f"{result.message}; save failed: {exc}"
                with self._lock:
                    self._latest = result
            finally:
                with self._lock:
                    self._busy = False


def phase_label(phase: PlayPhase, recording: bool = False) -> str:
    if phase == PlayPhase.WATCH:
        return "WATCH"
    if phase == PlayPhase.CONFIRM:
        return "CHECK"
    if phase == PlayPhase.RECORD:
        return "REC"
    return phase.name


def _yolo_light_frame(frame: np.ndarray) -> np.ndarray:
    """
    Mild CLAHE when the frame is dark (NOIR / indoor) — YOLO input only.

    Replay / saved frames stay untouched so the Call window looks natural.
    """
    if frame is None or frame.size == 0:
        return frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    if med >= 85.0:
        return frame
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        boosted = clahe.apply(gray)
        return cv2.cvtColor(boosted, cv2.COLOR_GRAY2BGR)
    except Exception:  # noqa: BLE001
        return frame


def _gate_det_by_motion(det, motion, *, min_overlap: float = 0.05):
    """
    Keep YOLO only when it overlaps a moving blob.

    Stops still background objects (posts, hoop, clutter) from winning the
    yellow box while the real ball is moving elsewhere.
    """
    if det is None:
        return None
    if motion is None or not motion.ready:
        return det
    if motion.shake or not motion.blobs:
        return None
    _cx, _cy, _conf, xyxy = det
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    if box_overlaps_motion(x1, y1, x2, y2, motion.blobs) < min_overlap:
        return None
    return det


def _detect_in_motion_rois(
    model,
    frame: np.ndarray,
    motion,
    conf: float,
    ball_classes: list[int] | None,
    imgsz: int,
    device: str | None,
    *,
    max_rois: int = 3,
):
    """YOLO on padded motion blobs — catches small far balls full-frame misses."""
    if motion is None or not motion.blobs:
        return None
    h, w = frame.shape[:2]
    ranked = sorted(motion.blobs, key=lambda b: b.area, reverse=True)
    best = None
    best_conf = -1.0
    dev = plane.resolve_yolo_device(device)
    for blob in ranked[:max_rois]:
        pad = max(16, int(math.sqrt(blob.area) * 1.0))
        x1 = max(0, blob.x1 - pad)
        y1 = max(0, blob.y1 - pad)
        x2 = min(w, blob.x2 + pad)
        y2 = min(h, blob.y2 + pad)
        if x2 - x1 < 16 or y2 - y1 < 16:
            continue
        crop = frame[y1:y2, x1:x2]
        try:
            kw: dict = dict(
                conf=max(0.08, float(conf) * 0.7),
                imgsz=min(max(int(imgsz), 320), 640),
                verbose=False,
                max_det=2,
                device=dev,
            )
            if ball_classes:
                kw["classes"] = ball_classes
            res = model.predict(crop, **kw)[0]
        except Exception:  # noqa: BLE001
            continue
        if res.boxes is None or len(res.boxes) == 0:
            continue
        i = int(res.boxes.conf.argmax())
        c = float(res.boxes.conf[i])
        if c < best_conf:
            continue
        xyxy = res.boxes.xyxy[i].cpu().numpy().astype(np.float64)
        xyxy[0] += x1
        xyxy[2] += x1
        xyxy[1] += y1
        xyxy[3] += y1
        if not plane._plausible_ball_xyxy(xyxy, frame.shape[:2]):
            continue
        cx = 0.5 * (xyxy[0] + xyxy[2])
        cy = 0.5 * (xyxy[1] + xyxy[3])
        best = (float(cx), float(cy), c, xyxy)
        best_conf = c
    return best


def decide_from_video_files(
    path_l: Path | str,
    path_r: Path | str,
    *,
    model,
    ball_classes: list[int] | None,
    P1: np.ndarray,
    P2: np.ndarray,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
    baseline: float,
    imgsz: int = DEFAULT_IMGSZ,
    conf: float = 0.18,
    yolo_stride: int = 1,
    max_frames: int = 2000,
    rotate_deg: int = 0,
    device: str | None = None,
) -> EventResult:
    """
    Offline / from-Pi path: YOLO on the laptop GPU across the *whole* clip.

    Long/dup-bloated clips are evenly subsampled so replay isn't stuck on the
    first second. Dark frames get mild CLAHE for YOLO only.
    """
    path_l = Path(path_l)
    path_r = Path(path_r)
    cap_l = cv2.VideoCapture(str(path_l))
    cap_r = cv2.VideoCapture(str(path_r))
    if not cap_l.isOpened() or not cap_r.isOpened():
        cap_l.release()
        cap_r.release()
        return EventResult(
            call=EventCall.SHORT,
            banner="NO VIDEO",
            message=f"could not open {path_l.name} / {path_r.name}",
        )

    frames_l: list[np.ndarray] = []
    frames_r: list[np.ndarray] = []
    dets: list[FrameDet] = []
    last_det_l = last_det_r = None
    fps = float(cap_l.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    fps = float(np.clip(fps, 8.0, 60.0))
    try:
        i = 0
        while i < max_frames:
            ok_l, fr_l = cap_l.read()
            ok_r, fr_r = cap_r.read()
            if not ok_l or fr_l is None or not ok_r or fr_r is None:
                break
            frames_l.append(plane.orient_frame(fr_l, rotate_deg))
            frames_r.append(plane.orient_frame(fr_r, rotate_deg))
            i += 1
    finally:
        cap_l.release()
        cap_r.release()

    n_raw = len(frames_l)
    # Evenly keep the full timeline (old Pi clips had 2000+ duplicate frames)
    max_keep = 480
    if n_raw > max_keep:
        pick = np.linspace(0, n_raw - 1, max_keep, dtype=np.int32)
        frames_l = [frames_l[int(i)] for i in pick]
        frames_r = [frames_r[int(i)] for i in pick]
    n = len(frames_l)
    if n < MIN_TRACK_FRAMES:
        return EventResult(
            call=EventCall.SHORT,
            banner="TOO SHORT",
            n_frames=n,
            frames_l=frames_l,
            frames_r=frames_r,
            dets=[FrameDet() for _ in range(n)],
            message=f"clip too short ({n} frames)",
        )

    # YOLO on evenly spaced frames spanning the whole clip (not just the head)
    n_yolo = min(n, MAX_YOLO_PASSES)
    yolo_idxs = set(int(i) for i in np.linspace(0, n - 1, n_yolo, dtype=np.int32))
    imgsz = max(416, int(imgsz))
    conf = float(conf)
    yolo_device = plane.resolve_yolo_device(device)

    motion_l = SkyMotionDetector(
        warmup_frames=6,
        min_blob_area=40.0,
        max_blob_area=25000.0,
        diff_threshold=22,
        max_mask_frac=0.12,
    )
    motion_r = SkyMotionDetector(
        warmup_frames=6,
        min_blob_area=40.0,
        max_blob_area=25000.0,
        diff_threshold=22,
        max_mask_frac=0.12,
    )

    hits_l = hits_r = hits_both = 0
    miss_l = miss_r = 0
    hold_miss = 2  # keep last box briefly so replay doesn't flicker off
    for i, (view_l, view_r) in enumerate(zip(frames_l, frames_r)):
        res_l = motion_l.process(view_l)
        res_r = motion_r.process(view_r)
        if i in yolo_idxs:
            yolo_l = _yolo_light_frame(view_l)
            yolo_r = _yolo_light_frame(view_r)
            det_l = det_r = None
            # 1) ROI on movers — best for the actual ball
            if is_significant_motion(res_l):
                det_l = _detect_in_motion_rois(
                    model, yolo_l, res_l, conf, ball_classes, imgsz, yolo_device,
                )
            if is_significant_motion(res_r):
                det_r = _detect_in_motion_rois(
                    model, yolo_r, res_r, conf, ball_classes, imgsz, yolo_device,
                )
            # 2) Full-frame only to fill misses — then require motion overlap
            #    so static clutter doesn't steal the yellow box.
            if det_l is None or det_r is None:
                try:
                    raw_l, raw_r = plane.detect_both(
                        model, yolo_l, yolo_r, conf, ball_classes,
                        imgsz=imgsz, device=yolo_device,
                    )
                except Exception:  # noqa: BLE001
                    raw_l = raw_r = None
                if det_l is None:
                    det_l = _gate_det_by_motion(raw_l, res_l)
                if det_r is None:
                    det_r = _gate_det_by_motion(raw_r, res_r)
            if det_l is not None:
                last_det_l = det_l
                miss_l = 0
            else:
                miss_l += 1
                if miss_l > hold_miss:
                    last_det_l = None
            if det_r is not None:
                last_det_r = det_r
                miss_r = 0
            else:
                miss_r += 1
                if miss_r > hold_miss:
                    last_det_r = None
            time.sleep(0)
            if last_det_l is not None:
                hits_l += 1
            if last_det_r is not None:
                hits_r += 1
            if last_det_l is not None and last_det_r is not None:
                hits_both += 1
        dets.append(FrameDet(det_l=last_det_l, det_r=last_det_r))

    result = decide_from_dets(dets, P1, P2, pos_l, pos_r, baseline)
    result.frames_l = frames_l
    result.frames_r = frames_r
    result.dets = dets
    result.n_frames = n
    result.clip_fps = float(fps)
    n_hits = sum(
        1 for fd in dets
        if fd.det_l is not None or fd.det_r is not None
    )
    result.message = (
        f"{result.message}; offline fps≈{fps:.1f} keep={n}/{n_raw} "
        f"yolo_passes={len(yolo_idxs)} imgsz={imgsz} conf={conf:.2f} "
        f"device={yolo_device} "
        f"yolo_hits={n_hits}/{n} (L={hits_l} R={hits_r} both={hits_both})"
    )

    def _save_bg(res: EventResult = result, clip_fps: float = fps) -> None:
        try:
            save_event(res, clip_fps)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! Event save failed: {exc}")

    threading.Thread(target=_save_bg, daemon=True).start()
    return result
