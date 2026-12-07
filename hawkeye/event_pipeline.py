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

from hawkeye import stereo_plane_calib as plane
from hawkeye.ball_kalman import BallKalman
from hawkeye.cam_orient import load_cam_orient, orient_side
from hawkeye.lens_calib import load_lens_calib
from hawkeye.sky_motion import (
    SkyMotionDetector,
    box_overlaps_motion,
    is_significant_motion,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVENTS_DIR = PROJECT_ROOT / "exports" / "stereo" / "events"
SAVED_DIR = PROJECT_ROOT / "exports" / "stereo" / "saved"

# Pi-friendly defaults (overridden by hawkeye.toml via settings.apply_settings)
PRE_ROLL_S = 1.2
LOST_S = 0.8
CONFIRM_ARM_S = 1.4
MIN_TRACK_FRAMES = 6
MAX_BUFFER_S = 12.0
BUFFER_SCALE = 0.5
DEFAULT_IMGSZ = 800  # laptop from-Pi decide; edge Pi does not run YOLO
MIN_STEREO_FOR_CALL = 2
# Cap YOLO passes on long Pi clips (laptop decide — OK to be slow / thorough)
MAX_YOLO_PASSES = 240
# Keep the yellow box on brief YOLO / motion misses (offline Call path)
OFFLINE_HOLD_MISSES = 8
OFFLINE_SEARCH_BASE = 180.0
# Moving + ball-like (static still blocked). Slightly soft so dual-cam locks more.
OFFLINE_MOTION_OVERLAP = 0.08
OFFLINE_MOTION_OVERLAP_TRACK = 0.04
OFFLINE_MIN_SPEED_PX = 1.5
OFFLINE_SOFT_CONF = 0.06
# Pair L@t with R@t±k when same-frame stereo misses (low clip FPS)
STEREO_CROSS_FRAMES = 3
# If last stereo hits approach Z=0 but never sample through, extrapolate Call
APPROACH_Z_MAX_M = 0.35
APPROACH_EXTRAP_T_MAX = 2.5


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
    # Precomputed image projections of frame_xyz (cheap replay trail — no re-triangulate)
    frame_uv_l: list[tuple[float, float] | None] = field(default_factory=list)
    frame_uv_r: list[tuple[float, float] | None] = field(default_factory=list)
    crossing_xyz: tuple[float, float, float] | None = None
    crossing_uv_l: tuple[float, float] | None = None
    crossing_uv_r: tuple[float, float] | None = None
    n_frames: int = 0
    n_stereo: int = 0
    frames_l: list[np.ndarray] = field(default_factory=list)
    frames_r: list[np.ndarray] = field(default_factory=list)
    # Pre-plane-bake copies for Save (K) — no posts/plane burned in
    frames_l_clean: list[np.ndarray] = field(default_factory=list)
    frames_r_clean: list[np.ndarray] = field(default_factory=list)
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
    *,
    allow_extrap: bool = False,
    max_t: float = APPROACH_EXTRAP_T_MAX,
) -> tuple[float, float, float] | None:
    """Linear map A→B onto Z=z_plane. Optional short extrapolate past B."""
    za, zb = float(a[2]), float(b[2])
    if abs(za - zb) < 1e-9:
        if abs(zb - z_plane) < 1e-6:
            return (float(b[0]), float(b[1]), float(z_plane))
        return None
    t = (za - z_plane) / (za - zb)
    if allow_extrap:
        if t < 0.0 or t > float(max_t):
            return None
    else:
        if t < 0.0 or t > 1.0:
            return None
    return (
        float(a[0] + t * (b[0] - a[0])),
        float(a[1] + t * (b[1] - a[1])),
        float(z_plane),
    )


def _lerp_xyz(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    t = float(np.clip(t, 0.0, 1.0))
    return (
        float(a[0] + t * (b[0] - a[0])),
        float(a[1] + t * (b[1] - a[1])),
        float(a[2] + t * (b[2] - a[2])),
    )


def _fill_frame_xyz_gaps(
    frame_xyz: list[tuple[float, float, float] | None],
    *,
    crossing: tuple[float, float, float] | None = None,
    z_plane: float = 0.0,
) -> list[tuple[float, float, float] | None]:
    """
    Linear fill between known stereo frames so replay trail is continuous.
    If a gap straddles Z=0, snap the nearest filled frame to `crossing`.
    """
    out = list(frame_xyz)
    known = [i for i, p in enumerate(out) if p is not None]
    for a, b in zip(known, known[1:]):
        if b <= a + 1:
            continue
        pa, pb = out[a], out[b]
        if pa is None or pb is None:
            continue
        span = b - a
        for k in range(1, span):
            out[a + k] = _lerp_xyz(pa, pb, k / float(span))
        if (
            crossing is not None
            and pa[2] > z_plane
            and pb[2] <= z_plane
            and abs(pa[2] - pb[2]) > 1e-9
        ):
            t = (pa[2] - z_plane) / (pa[2] - pb[2])
            k = int(round(float(np.clip(t, 0.0, 1.0)) * span))
            k = int(np.clip(k, 1, span - 1)) if span > 1 else 0
            idx = a + k if span > 1 else a
            out[idx] = crossing
    return out


def _project_xyz_uv(
    xyz: tuple[float, float, float] | None, P: np.ndarray,
) -> tuple[float, float] | None:
    if xyz is None:
        return None
    try:
        return plane.project_world(P, np.array(xyz, dtype=np.float64))
    except Exception:  # noqa: BLE001
        return None


def _stereo_xyz_for_frame(
    i: int,
    dets: list[FrameDet],
    P1: np.ndarray,
    P2: np.ndarray,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
) -> tuple[np.ndarray | None, str]:
    """
    Same-frame stereo first; if only one eye hit this frame, try the other
    eye within ±STEREO_CROSS_FRAMES (helps ~15–20 fps clips).
    """
    fd = dets[i]
    xyz = plane.estimate_ball_xyz(fd.det_l, fd.det_r, P1, P2, pos_l, pos_r)
    if xyz is not None:
        return xyz, "same"
    n = len(dets)
    for dt in range(1, int(STEREO_CROSS_FRAMES) + 1):
        for j in (i - dt, i + dt):
            if j < 0 or j >= n:
                continue
            od = dets[j]
            if fd.det_l is not None and od.det_r is not None:
                xyz = plane.estimate_ball_xyz(
                    fd.det_l, od.det_r, P1, P2, pos_l, pos_r,
                )
                if xyz is not None:
                    return xyz, f"L0/R{j - i:+d}"
            if fd.det_r is not None and od.det_l is not None:
                xyz = plane.estimate_ball_xyz(
                    od.det_l, fd.det_r, P1, P2, pos_l, pos_r,
                )
                if xyz is not None:
                    return xyz, f"L{j - i:+d}/R0"
    return None, ""


def decide_from_dets(
    dets: list[FrameDet],
    P1: np.ndarray,
    P2: np.ndarray,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
    baseline: float,
) -> EventResult:
    """
    Rebuild stereo path and Call from triangulated centre vs posts.

    Call = first field→through crossing at exact Z=0 (X vs posts → GOAL/POST/WIDE).
    Replay trail fills stereo gaps and marks that Z=0 point.
    """
    frame_xyz: list[tuple[float, float, float] | None] = []
    # (frame_index, xyz)
    samples: list[tuple[int, tuple[float, float, float]]] = []
    cross_frame_hits = 0
    z_plane = 0.0  # goal face — Call + marker at true plane

    for i, _fd in enumerate(dets):
        xyz, how = _stereo_xyz_for_frame(i, dets, P1, P2, pos_l, pos_r)
        if xyz is None:
            frame_xyz.append(None)
            continue
        if how and how != "same":
            cross_frame_hits += 1
        pt = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        frame_xyz.append(pt)
        samples.append((i, pt))

    n_stereo = len(samples)
    final = EventCall.NO_CROSS
    crossing: tuple[float, float, float] | None = None
    note = f"stereo pts={n_stereo}/{len(dets)}"
    if cross_frame_hits:
        note += f" (cross-frame {cross_frame_hits})"

    half = float(baseline) * 0.5

    def _apply_crossing(
        cross: tuple[float, float, float], tag: str,
    ) -> None:
        nonlocal crossing, final, note
        raw = plane.live_ball_call(cross[0], z_plane, baseline, 0.0)
        ev = _call_to_event(raw)
        if ev is None:
            return
        crossing = cross
        final = ev
        note += (
            f"; {tag} X={cross[0]:+.3f} (posts ±{half:.3f}m) {raw}"
        )

    # 1) Adjacent stereo samples: field → through
    if n_stereo >= MIN_STEREO_FOR_CALL:
        for (_ia, a), (_ib, b) in zip(samples, samples[1:]):
            if a[2] > z_plane and b[2] <= z_plane:
                cross = _interpolate_crossing(a, b, z_plane)
                if cross is not None:
                    _apply_crossing(
                        cross, f"cross Z {a[2]:+.2f}→{b[2]:+.2f}",
                    )
                break

    # 2) Gap-filled trail may connect Z+ to Z− when stereo hits were sparse
    if crossing is None and n_stereo >= MIN_STEREO_FOR_CALL:
        filled = _fill_frame_xyz_gaps(frame_xyz, crossing=None, z_plane=z_plane)
        for i in range(len(filled) - 1):
            a, b = filled[i], filled[i + 1]
            if a is None or b is None:
                continue
            if a[2] > z_plane and b[2] <= z_plane:
                cross = _interpolate_crossing(a, b, z_plane)
                if cross is not None:
                    _apply_crossing(
                        cross, f"filled-cross Z {a[2]:+.2f}→{b[2]:+.2f}",
                    )
                break

    # 3) Already through plane
    if crossing is None and n_stereo >= MIN_STEREO_FOR_CALL:
        through = [p for _i, p in samples if p[2] <= z_plane]
        if through:
            t0 = through[0]
            _apply_crossing(
                (float(t0[0]), float(t0[1]), z_plane),
                "through Z=0",
            )

    # 4) Approaching Z=0 but last stereo never sampled through (common at ~17fps)
    if crossing is None and n_stereo >= MIN_STEREO_FOR_CALL:
        for j in range(len(samples) - 1, 0, -1):
            _ia, a = samples[j - 1]
            _ib, b = samples[j]
            if not (a[2] > b[2] > z_plane):
                continue
            if b[2] > APPROACH_Z_MAX_M:
                continue
            cross = _interpolate_crossing(
                a, b, z_plane, allow_extrap=True,
            )
            if cross is None:
                continue
            _apply_crossing(
                cross,
                f"approach Z {a[2]:+.2f}→{b[2]:+.2f} extrap",
            )
            break

    if n_stereo < MIN_STEREO_FOR_CALL and final == EventCall.NO_CROSS:
        if n_stereo == 0:
            note += "; ball not locked in both cameras (no stereo 3D)"
        else:
            note += "; need ≥2 stereo pts for a plane crossing"

    # Continuous replay trail (fill gaps; snap Z=0 onto the trail)
    frame_xyz = _fill_frame_xyz_gaps(
        frame_xyz, crossing=crossing, z_plane=z_plane,
    )
    path = [p for p in frame_xyz if p is not None]
    if crossing is not None and not any(
        abs(p[2] - z_plane) < 1e-4 for p in path
    ):
        path.append(crossing)

    frame_uv_l = [_project_xyz_uv(pt, P1) for pt in frame_xyz]
    frame_uv_r = [_project_xyz_uv(pt, P2) for pt in frame_xyz]
    crossing_uv_l = _project_xyz_uv(crossing, P1)
    crossing_uv_r = _project_xyz_uv(crossing, P2)

    return EventResult(
        call=final,
        banner=_banner_for(final, n_stereo),
        path_xyz=path,
        frame_xyz=frame_xyz,
        frame_uv_l=frame_uv_l,
        frame_uv_r=frame_uv_r,
        crossing_xyz=crossing,
        crossing_uv_l=crossing_uv_l,
        crossing_uv_r=crossing_uv_r,
        n_frames=len(dets),
        n_stereo=n_stereo,
        message=note,
    )


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float) -> None:
    if not frames:
        raise RuntimeError("no frames")
    h, w = frames[0].shape[:2]
    write_fps = float(max(8.0, float(fps) or 15.0))
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), write_fps, (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter failed for {path}")
    try:
        for fr in frames:
            if fr.shape[0] != h or fr.shape[1] != w:
                fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
            writer.write(fr)
    finally:
        writer.release()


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


def save_kept_recording(
    result: EventResult,
    *,
    fps: float | None = None,
    out_root: Path | str | None = None,
) -> str | None:
    """
    Keep a replay clip on disk for later (operator Save / K).

    Writes exports/stereo/saved/event_<stamp>_<call>/ with left.mp4, right.mp4,
    side_by_side.mp4 (plane/posts if already baked for replay), matching
    *_clean.mp4 when pre-bake frames were kept, and meta.json.
    """
    if not result.frames_l or not result.frames_r:
        return None
    root = Path(out_root) if out_root else SAVED_DIR
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    call = getattr(result.call, "value", str(result.call or "clip"))
    folder = root / f"event_{stamp}_{call}"
    n = 1
    while folder.exists():
        folder = root / f"event_{stamp}_{call}_{n}"
        n += 1
    folder.mkdir(parents=True, exist_ok=True)

    clip_fps = float(fps or getattr(result, "clip_fps", 0) or 15.0)
    clip_fps = float(np.clip(clip_fps, 8.0, 60.0))

    def _side_by_side(
        frames_l: list[np.ndarray], frames_r: list[np.ndarray],
    ) -> list[np.ndarray]:
        h = max(frames_l[0].shape[0], frames_r[0].shape[0])

        def fit(img: np.ndarray) -> np.ndarray:
            if img.shape[0] == h:
                return img
            scale = h / img.shape[0]
            return cv2.resize(
                img,
                (max(1, int(img.shape[1] * scale)), h),
                interpolation=cv2.INTER_AREA,
            )

        return [np.hstack([fit(fl), fit(fr)]) for fl, fr in zip(frames_l, frames_r)]

    left_path = folder / "left.mp4"
    right_path = folder / "right.mp4"
    side_path = folder / "side_by_side.mp4"
    _write_mp4(left_path, list(result.frames_l), clip_fps)
    _write_mp4(right_path, list(result.frames_r), clip_fps)
    _write_mp4(side_path, _side_by_side(result.frames_l, result.frames_r), clip_fps)

    clean_l = list(getattr(result, "frames_l_clean", None) or [])
    clean_r = list(getattr(result, "frames_r_clean", None) or [])
    # Live / unbaked: frames are already clean — still write *_clean for a stable layout
    if (not clean_l or not clean_r) and not getattr(result, "planes_baked", False):
        clean_l = list(result.frames_l)
        clean_r = list(result.frames_r)

    left_clean = right_clean = side_clean = None
    if clean_l and clean_r and len(clean_l) == len(clean_r):
        left_clean = folder / "left_clean.mp4"
        right_clean = folder / "right_clean.mp4"
        side_clean = folder / "side_by_side_clean.mp4"
        _write_mp4(left_clean, clean_l, clip_fps)
        _write_mp4(right_clean, clean_r, clip_fps)
        _write_mp4(side_clean, _side_by_side(clean_l, clean_r), clip_fps)

    payload = {
        "call": call,
        "banner": result.banner,
        "n_frames": result.n_frames or len(result.frames_l),
        "n_stereo": result.n_stereo,
        "clip_fps": clip_fps,
        "crossing_xyz": list(result.crossing_xyz) if result.crossing_xyz else None,
        "path_xyz": [list(p) for p in (result.path_xyz or [])],
        "message": result.message,
        "left": left_path.name,
        "right": right_path.name,
        "side_by_side": side_path.name,
        "left_clean": left_clean.name if left_clean else None,
        "right_clean": right_clean.name if right_clean else None,
        "side_by_side_clean": side_clean.name if side_clean else None,
        "planes_baked": bool(getattr(result, "planes_baked", False)),
        "kept_at": datetime.now().isoformat(timespec="seconds"),
    }
    (folder / "meta.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    result.saved_path = str(folder)
    return str(folder)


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
    Stronger CLAHE when the frame is dark (NOIR / indoor) — YOLO input only.

    Replay / saved frames stay untouched so the Call window looks natural.
    """
    if frame is None or frame.size == 0:
        return frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    if med >= 100.0:
        return frame
    try:
        clip = 3.5 if med < 70.0 else 2.5
        clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8))
        boosted = clahe.apply(gray)
        return cv2.cvtColor(boosted, cv2.COLOR_GRAY2BGR)
    except Exception:  # noqa: BLE001
        return frame


def _gate_det_by_motion(
    det,
    motion,
    *,
    min_overlap: float | None = None,
    track_active: bool = False,
    prediction: tuple[float, float] | None = None,
    search_radius: float = OFFLINE_SEARCH_BASE,
):
    """
    Accept only if the box overlaps a moving blob.

    High YOLO conf alone is never enough — kills static posts/markings in replay.
    """
    if det is None:
        return None
    if motion is None or not motion.ready:
        return None
    if motion.shake or not motion.blobs:
        return None
    # Cold-start needs real scene motion, not a lone noisy blob
    if not track_active and not is_significant_motion(motion):
        return None

    _cx, _cy, _conf, xyxy = det
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    need = float(
        min_overlap
        if min_overlap is not None
        else (
            OFFLINE_MOTION_OVERLAP_TRACK
            if track_active
            else OFFLINE_MOTION_OVERLAP
        )
    )
    if box_overlaps_motion(x1, y1, x2, y2, motion.blobs) < need:
        return None
    if prediction is not None and track_active:
        dist = math.hypot(float(_cx) - prediction[0], float(_cy) - prediction[1])
        if dist > search_radius * 1.6:
            return None
    return det


def _motion_soft_dets(
    motion,
    *,
    shape_hw: tuple[int, int],
    prediction: tuple[float, float] | None,
    search_radius: float,
    soft_conf: float,
) -> list:
    """
    Moving blobs that look ball-sized become soft candidates.

    Conf stays below typical YOLO hits so a real detection wins the score.
    Static scene → empty list.
    """
    if motion is None or not motion.ready or motion.shake or not motion.blobs:
        return []
    if not is_significant_motion(motion) and prediction is None:
        return []
    out: list = []
    for blob in motion.blobs[:5]:
        if float(blob.compactness) < 0.18:
            continue
        w = float(blob.x2 - blob.x1)
        h = float(blob.y2 - blob.y1)
        if w < 5.0 or h < 5.0 or max(w / max(h, 1.0), h / max(w, 1.0)) > 3.5:
            continue
        if prediction is not None:
            dist = math.hypot(blob.cx - prediction[0], blob.cy - prediction[1])
            if dist > search_radius * 2.0:
                continue
        xyxy = np.array(
            [blob.x1, blob.y1, blob.x2, blob.y2], dtype=np.float64,
        )
        if not plane._plausible_ball_xyxy(xyxy, shape_hw):
            continue
        # Keep soft conf clearly under YOLO so appearance still wins ties
        c = min(0.045, float(soft_conf) * (0.35 + 0.65 * float(blob.compactness)))
        out.append((float(blob.cx), float(blob.cy), c, xyxy))
    return out


def _dets_from_boxes(boxes, shape_hw: tuple[int, int], min_conf: float) -> list:
    """All plausible ball boxes from one YOLO result (best-first)."""
    if boxes is None or len(boxes) == 0:
        return []
    out: list = []
    order = boxes.conf.argsort(descending=True)
    for idx in order:
        i = int(idx)
        c = float(boxes.conf[i])
        if c < min_conf:
            continue
        xyxy = boxes.xyxy[i].cpu().numpy().astype(np.float64)
        if not plane._plausible_ball_xyxy(xyxy, shape_hw):
            continue
        cx = 0.5 * (xyxy[0] + xyxy[2])
        cy = 0.5 * (xyxy[1] + xyxy[3])
        out.append((float(cx), float(cy), c, xyxy))
    return out


def _detect_in_motion_rois(
    model,
    frame: np.ndarray,
    motion,
    conf: float,
    ball_classes: list[int] | None,
    imgsz: int,
    device: str | None,
    *,
    max_rois: int = 4,
    prediction: tuple[float, float] | None = None,
    search_radius: float = OFFLINE_SEARCH_BASE,
) -> list:
    """YOLO on padded motion blobs — returns candidate list near the track."""
    if motion is None or not motion.blobs:
        return []
    h, w = frame.shape[:2]
    ranked = sorted(motion.blobs, key=lambda b: b.area, reverse=True)
    if prediction is not None:
        ranked = sorted(
            ranked,
            key=lambda b: math.hypot(b.cx - prediction[0], b.cy - prediction[1]),
        )
    found: list = []
    dev = plane.resolve_yolo_device(device)
    crop_conf = max(0.06, float(conf) * 0.65)
    for blob in ranked[:max_rois]:
        if prediction is not None:
            if math.hypot(blob.cx - prediction[0], blob.cy - prediction[1]) > (
                search_radius * 2.0
            ):
                continue
        pad = max(20, int(math.sqrt(blob.area) * 1.15))
        x1 = max(0, blob.x1 - pad)
        y1 = max(0, blob.y1 - pad)
        x2 = min(w, blob.x2 + pad)
        y2 = min(h, blob.y2 + pad)
        if x2 - x1 < 16 or y2 - y1 < 16:
            continue
        crop = frame[y1:y2, x1:x2]
        try:
            kw: dict = dict(
                conf=crop_conf,
                imgsz=min(max(int(imgsz), 320), max(640, int(imgsz))),
                verbose=False,
                max_det=3,
                device=dev,
            )
            if ball_classes:
                kw["classes"] = ball_classes
            res = model.predict(crop, **kw)[0]
        except Exception:  # noqa: BLE001
            continue
        if res.boxes is None or len(res.boxes) == 0:
            continue
        order = res.boxes.conf.argsort(descending=True)
        for idx in order[:3]:
            i = int(idx)
            c = float(res.boxes.conf[i])
            if c < crop_conf:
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
            found.append((float(cx), float(cy), c, xyxy))
    return found


@dataclass
class _BallSideTrack:
    """Per-camera yellow-box lock for offline decide / Call replay."""

    kalman: BallKalman = field(default_factory=BallKalman)
    last: tuple | None = None
    misses: int = 0
    ema_w: float = 0.0
    ema_h: float = 0.0
    _pred: tuple[float, float] | None = None
    _static_hits: int = 0

    def reset(self) -> None:
        self.kalman.reset()
        self.last = None
        self.misses = 0
        self.ema_w = 0.0
        self.ema_h = 0.0
        self._pred = None
        self._static_hits = 0

    @property
    def active(self) -> bool:
        return self.kalman.initialized and self.last is not None

    def begin_frame(self) -> tuple[tuple[float, float] | None, float]:
        if not self.kalman.initialized:
            self._pred = None
            return None, OFFLINE_SEARCH_BASE
        self._pred = self.kalman.predict()
        return self._pred, self.kalman.search_radius(
            base_radius=OFFLINE_SEARCH_BASE, max_radius=520.0, speed_scale=3.0
        )

    def _smooth_box(self, cx: float, cy: float, xyxy, conf: float) -> tuple:
        w = float(xyxy[2] - xyxy[0])
        h = float(xyxy[3] - xyxy[1])
        if self.ema_w <= 1.0:
            self.ema_w, self.ema_h = w, h
        else:
            self.ema_w = 0.7 * self.ema_w + 0.3 * w
            self.ema_h = 0.7 * self.ema_h + 0.3 * h
        hw, hh = 0.5 * self.ema_w, 0.5 * self.ema_h
        smooth = np.array(
            [cx - hw, cy - hh, cx + hw, cy + hh], dtype=np.float64
        )
        return float(cx), float(cy), float(conf), smooth

    def commit(self, det) -> tuple | None:
        cx, cy, conf, xyxy = det
        had_track = self.kalman.initialized
        self.kalman.update(float(cx), float(cy))
        out = self._smooth_box(float(cx), float(cy), xyxy, float(conf))
        self.last = out
        self.misses = 0
        # After lock is established, reject a near-zero-speed "ball" (post/glare)
        if had_track and self.kalman.speed_px < OFFLINE_MIN_SPEED_PX:
            self._static_hits += 1
            if self._static_hits >= 3:
                self.reset()
                return None
        else:
            self._static_hits = 0
        return out

    def coast(self, motion=None) -> tuple | None:
        if self.last is None:
            return None
        # Never keep a yellow box on a still scene
        if motion is not None and motion.ready:
            if motion.shake or not motion.blobs:
                self.reset()
                return None
            _cx, _cy, _c, xyxy = self.last
            x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
            if box_overlaps_motion(
                x1, y1, x2, y2, motion.blobs,
            ) < OFFLINE_MOTION_OVERLAP_TRACK:
                self.reset()
                return None
        if self._pred is None:
            return self.last
        cx, cy = self._pred
        _lcx, _lcy, conf, _xy = self.last
        if self.ema_w <= 1.0:
            return self.last
        hw, hh = 0.5 * self.ema_w, 0.5 * self.ema_h
        xyxy = np.array([cx - hw, cy - hh, cx + hw, cy + hh], dtype=np.float64)
        out = (float(cx), float(cy), float(conf), xyxy)
        self.last = out
        return out

    def miss(self, motion=None) -> tuple | None:
        self.misses += 1
        if self.misses > OFFLINE_HOLD_MISSES:
            self.reset()
            return None
        return self.coast(motion)


def _score_det(
    det,
    prediction: tuple[float, float] | None,
    search_radius: float,
    motion,
) -> float | None:
    """
    Must overlap motion. Prefer higher YOLO conf when overlap is similar so a
    real detection beats a pure motion-blob proposal.
    """
    cx, cy, conf, xyxy = det
    if motion is None or not motion.ready or not motion.blobs:
        return None
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    ov = box_overlaps_motion(x1, y1, x2, y2, motion.blobs)
    if ov < 0.02:
        return None
    score = 550.0 * ov + float(conf) * 1000.0
    if prediction is not None:
        dist = math.hypot(float(cx) - prediction[0], float(cy) - prediction[1])
        if dist > search_radius * 1.6:
            return None
        score -= dist * 4.0
    return score


def _pick_tracked_det(
    candidates: list,
    motion,
    *,
    prediction: tuple[float, float] | None,
    search_radius: float,
    track_active: bool,
):
    # Never cold-start without a real mover (still posts / glare / markings)
    if not track_active and not is_significant_motion(motion):
        return None
    best = None
    best_score = -1e18
    for det in candidates:
        gated = _gate_det_by_motion(
            det,
            motion,
            track_active=track_active,
            prediction=prediction,
            search_radius=search_radius,
        )
        if gated is None:
            continue
        score = _score_det(gated, prediction, search_radius, motion)
        if score is None:
            continue
        if score > best_score:
            best_score = score
            best = gated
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
    auto_save: bool = True,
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
    _ = rotate_deg  # legacy; per-cam orient comes from cam_orient.json
    cam_orient = load_cam_orient()
    try:
        i = 0
        while i < max_frames:
            ok_l, fr_l = cap_l.read()
            ok_r, fr_r = cap_r.read()
            if not ok_l or fr_l is None or not ok_r or fr_r is None:
                break
            frames_l.append(orient_side(fr_l, "left", cam_orient))
            frames_r.append(orient_side(fr_r, "right", cam_orient))
            i += 1
    finally:
        cap_l.release()
        cap_r.release()

    # Undistort once for decide/replay (checkerboard K if lens_calib.json present)
    lens = load_lens_calib()
    if lens.left is not None or lens.right is not None:
        frames_l = [lens.undistort(f, "left") for f in frames_l]
        frames_r = [lens.undistort(f, "right") for f in frames_r]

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
    imgsz = max(640, int(imgsz))
    conf = float(conf)
    soft_conf = max(OFFLINE_SOFT_CONF, min(float(conf), 0.15) * 0.7)
    yolo_device = plane.resolve_yolo_device(device)

    motion_l = SkyMotionDetector(
        warmup_frames=5,
        min_blob_area=28.0,
        max_blob_area=28000.0,
        diff_threshold=18,
        max_mask_frac=0.14,
        min_compactness=0.22,
    )
    motion_r = SkyMotionDetector(
        warmup_frames=5,
        min_blob_area=28.0,
        max_blob_area=28000.0,
        diff_threshold=18,
        max_mask_frac=0.14,
        min_compactness=0.22,
    )

    track_l = _BallSideTrack()
    track_r = _BallSideTrack()
    hits_l = hits_r = hits_both = 0

    def _side_candidates(frame, motion, prediction, search_r):
        cands: list = []
        moving = is_significant_motion(motion) or (
            prediction is not None and motion is not None and motion.blobs
        )
        if moving:
            cands.extend(
                _detect_in_motion_rois(
                    model,
                    frame,
                    motion,
                    soft_conf,
                    ball_classes,
                    imgsz,
                    yolo_device,
                    prediction=prediction,
                    search_radius=search_r,
                )
            )
            cands.extend(
                _motion_soft_dets(
                    motion,
                    shape_hw=frame.shape[:2],
                    prediction=prediction,
                    search_radius=search_r,
                    soft_conf=soft_conf,
                )
            )
        return cands

    for i, (view_l, view_r) in enumerate(zip(frames_l, frames_r)):
        res_l = motion_l.process(view_l)
        res_r = motion_r.process(view_r)
        pred_l, rad_l = track_l.begin_frame()
        pred_r, rad_r = track_r.begin_frame()

        if i in yolo_idxs:
            yolo_l = _yolo_light_frame(view_l)
            yolo_r = _yolo_light_frame(view_r)
            cands_l = _side_candidates(yolo_l, res_l, pred_l, rad_l)
            cands_r = _side_candidates(yolo_r, res_r, pred_r, rad_r)

            # Full-frame YOLO only while something is actually moving
            run_full_l = is_significant_motion(res_l)
            run_full_r = is_significant_motion(res_r)
            if run_full_l or run_full_r:
                try:
                    kw: dict = dict(
                        conf=soft_conf,
                        imgsz=int(imgsz),
                        verbose=False,
                        device=yolo_device,
                        max_det=6,
                        iou=0.5,
                    )
                    if ball_classes:
                        kw["classes"] = ball_classes
                    full = model.predict([yolo_l, yolo_r], **kw)
                    if run_full_l:
                        cands_l.extend(
                            _dets_from_boxes(
                                full[0].boxes, yolo_l.shape[:2], soft_conf,
                            )
                        )
                    if run_full_r:
                        cands_r.extend(
                            _dets_from_boxes(
                                full[1].boxes, yolo_r.shape[:2], soft_conf,
                            )
                        )
                except Exception:  # noqa: BLE001
                    pass

            pick_l = _pick_tracked_det(
                cands_l,
                res_l,
                prediction=pred_l,
                search_radius=rad_l,
                track_active=track_l.active,
            )
            pick_r = _pick_tracked_det(
                cands_r,
                res_r,
                prediction=pred_r,
                search_radius=rad_r,
                track_active=track_r.active,
            )
            last_det_l = (
                track_l.commit(pick_l) if pick_l is not None else track_l.miss(res_l)
            )
            last_det_r = (
                track_r.commit(pick_r) if pick_r is not None else track_r.miss(res_r)
            )
            time.sleep(0)
            if last_det_l is not None:
                hits_l += 1
            if last_det_r is not None:
                hits_r += 1
            if last_det_l is not None and last_det_r is not None:
                hits_both += 1
        else:
            # Coast only while motion still overlaps the box
            last_det_l = track_l.coast(res_l) if track_l.active else None
            last_det_r = track_r.coast(res_r) if track_r.active else None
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
        f"yolo_passes={len(yolo_idxs)} imgsz={imgsz} "
        f"conf={conf:.2f}/soft={soft_conf:.2f} "
        f"device={yolo_device} "
        f"yolo_hits={n_hits}/{n} (L={hits_l} R={hits_r} both={hits_both})"
    )

    if auto_save:
        def _save_bg(res: EventResult = result, clip_fps: float = fps) -> None:
            try:
                save_event(res, clip_fps)
            except Exception as exc:  # noqa: BLE001
                print(f"  ! Event save failed: {exc}")

        threading.Thread(target=_save_bg, daemon=True).start()
    return result
