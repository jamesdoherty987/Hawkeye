"""
Event-driven ball pipeline for Pi-efficient Hawkeye Play.

Live phases (main thread):
  WATCH   → motion only + pre-roll ring
  CONFIRM → YOLO when motion wakes
  RECORD  → buffer clip until ball lost on both cams

Decide runs in a background worker on the finished clip (dets collected
live — no full YOLO re-pass by default) and returns GOAL / WIDE / POST / no_cross (NO GOAL).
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
OFFLINE_HOLD_MISSES = 16
OFFLINE_SEARCH_BASE = 220.0
# Moving + ball-like (static still blocked). Soft so dual-cam locks more.
OFFLINE_MOTION_OVERLAP = 0.06
OFFLINE_MOTION_OVERLAP_TRACK = 0.03
OFFLINE_MIN_SPEED_PX = 1.2
OFFLINE_SOFT_CONF = 0.04
# Ignore tiny flicker blobs when deciding "real motion" vs wall noise
OFFLINE_MOTION_MIN_AREA = 45.0
# Firm yellow box after a short consistent trajectory (then backfill early frames)
TRAJ_NEED_FRAMES = 2
TRAJ_MIN_DISP_PX = 10.0
TRAJ_MIN_PATH_PX = 16.0
# Walk motion blobs backward from lock to cover ball entry before YOLO
MOTION_BACKFILL_MAX = 18
MOTION_BACKFILL_GATE_PX = 95.0
# How many top dets per side to try for stereo pairing
STEREO_CAND_TOP = 4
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
    return "NO GOAL"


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


def _flip_z(
    frame_xyz: list[tuple[float, float, float] | None],
) -> list[tuple[float, float, float] | None]:
    return [
        None if p is None else (float(p[0]), float(p[1]), -float(p[2]))
        for p in frame_xyz
    ]


def _ensure_field_positive_z(
    frame_xyz: list[tuple[float, float, float] | None],
) -> tuple[list[tuple[float, float, float] | None], bool]:
    """
    +Z = field (entering), 0 = plane, −Z = past/through.

    Orient from the first clear crossing: real shot is +→−.
    If the first crossing is −→+ (inverted stereo / wall-first), flip Z.
    Else keep if any +Z sample exists; otherwise flip.
    """
    pts = [p for p in frame_xyz if p is not None]
    if not pts:
        return frame_xyz, False
    for a, b in zip(pts, pts[1:]):
        za, zb = float(a[2]), float(b[2])
        if za > 0.0 and zb <= 0.0:
            return frame_xyz, False
        if za < 0.0 and zb >= 0.0:
            return _flip_z(frame_xyz), True
    if max(float(p[2]) for p in pts) >= 0.0:
        return frame_xyz, False
    return _flip_z(frame_xyz), True


def _trim_before_rebound(
    samples: list[tuple[int, tuple[float, float, float]]],
    z_plane: float = 0.0,
) -> list[tuple[int, tuple[float, float, float]]]:
    """Keep path until the first through→field bounce; drop the rebound."""
    if not samples:
        return []
    out = [samples[0]]
    for (_ia, a), (ib, b) in zip(samples, samples[1:]):
        if float(a[2]) < z_plane and float(b[2]) >= z_plane:
            break
        out.append((ib, b))
    return out


def _find_one_way_crossing(
    samples: list[tuple[int, tuple[float, float, float]]],
    frame_xyz: list[tuple[float, float, float] | None],
    z_plane: float = 0.0,
) -> tuple[tuple[float, float, float] | None, str, int | None]:
    """
    First field→through crossing only (+Z → −Z).

    Returns (crossing_xyz, tag, frame_index). Rebound never counts.
    """
    usable = _trim_before_rebound(samples, z_plane)
    if len(usable) < MIN_STEREO_FOR_CALL:
        return None, "", None

    # 1) Adjacent stereo samples
    for (_ia, a), (ib, b) in zip(usable, usable[1:]):
        if float(a[2]) > z_plane and float(b[2]) <= z_plane:
            cross = _interpolate_crossing(a, b, z_plane)
            if cross is not None:
                return cross, f"cross Z {a[2]:+.2f}→{b[2]:+.2f}", int(ib)

    # 2) Sparse hits: gap-fill only inside the pre-rebound span
    i0, i1 = usable[0][0], usable[-1][0]
    window = list(frame_xyz)
    for i in range(len(window)):
        if i < i0 or i > i1:
            window[i] = None
    filled = _fill_frame_xyz_gaps(window, crossing=None, z_plane=z_plane)
    for i in range(i0, i1):
        a, b = filled[i], filled[i + 1]
        if a is None or b is None:
            continue
        if float(a[2]) > z_plane and float(b[2]) <= z_plane:
            cross = _interpolate_crossing(a, b, z_plane)
            if cross is not None:
                return (
                    cross,
                    f"filled-cross Z {a[2]:+.2f}→{b[2]:+.2f}",
                    i + 1,
                )

    # 3) Saw field then through, but missed the exact edge frames
    through = [(i, p) for i, p in usable if p[2] <= z_plane]
    fieldish = [p for _i, p in usable if p[2] > z_plane]
    if through and fieldish:
        i, t0 = through[0]
        return (
            (float(t0[0]), float(t0[1]), float(z_plane)),
            "through Z=0",
            int(i),
        )

    # 4) Approaching plane but clip ended before −Z (low fps)
    for j in range(len(usable) - 1, 0, -1):
        _ia, a = usable[j - 1]
        ib, b = usable[j]
        if not (a[2] > b[2] > z_plane):
            continue
        if b[2] > APPROACH_Z_MAX_M:
            continue
        cross = _interpolate_crossing(a, b, z_plane, allow_extrap=True)
        if cross is not None:
            return (
                cross,
                f"approach Z {a[2]:+.2f}→{b[2]:+.2f} extrap",
                int(ib),
            )

    return None, "", None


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


def _det_conf(det) -> float:
    if det is None:
        return 0.0
    try:
        return float(det[2])
    except (TypeError, ValueError, IndexError):
        return 0.0


def _uv_from_det(det) -> tuple[float, float] | None:
    """Image-plane centre of a yellow-box det — trail should follow this."""
    if det is None:
        return None
    try:
        return float(det[0]), float(det[1])
    except (TypeError, ValueError, IndexError):
        return None


def _fill_uv_gaps(
    uvs: list[tuple[float, float] | None],
) -> list[tuple[float, float] | None]:
    """Linear fill between known image UVs so the trail stays continuous."""
    out = list(uvs)
    known = [i for i, p in enumerate(out) if p is not None]
    for a, b in zip(known, known[1:]):
        if b <= a + 1:
            continue
        # Don't bridge huge gaps (wrong association looks like a reverse jump)
        if b - a > 8:
            continue
        ua, ub = out[a], out[b]
        if ua is None or ub is None:
            continue
        span = float(b - a)
        for k in range(1, b - a):
            t = k / span
            out[a + k] = (
                ua[0] + (ub[0] - ua[0]) * t,
                ua[1] + (ub[1] - ua[1]) * t,
            )
    return out


def _build_trail_uvs(
    dets: list[FrameDet],
    *,
    side: str,
    frame_xyz: list[tuple[float, float, float] | None],
    P: np.ndarray,
) -> list[tuple[float, float] | None]:
    """
    Replay trail UVs: prefer the painted ball centre so the line tracks the box.
    Fall back to reprojected 3D only where that side has no det.
    """
    uvs: list[tuple[float, float] | None] = []
    for i, fd in enumerate(dets):
        det = fd.det_l if side == "l" else fd.det_r
        uv = _uv_from_det(det)
        if uv is None and i < len(frame_xyz):
            uv = _project_xyz_uv(frame_xyz[i], P)
        uvs.append(uv)
    return _fill_uv_gaps(uvs)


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

    Skip pairing with motion-only backfill dets (very low conf) — those made
    the 3D trail jump / look reversed relative to the yellow box.
    """
    fd = dets[i]
    # Motion-backfill conf is ~0.05; weak+weak pairs made the path look reversed
    solid = 0.07
    weak_l = _det_conf(fd.det_l) < solid
    weak_r = _det_conf(fd.det_r) < solid
    if not (weak_l and weak_r):
        xyz = plane.estimate_ball_xyz(fd.det_l, fd.det_r, P1, P2, pos_l, pos_r)
        if xyz is not None:
            return xyz, "same"
    n = len(dets)
    for dt in range(1, int(STEREO_CROSS_FRAMES) + 1):
        for j in (i - dt, i + dt):
            if j < 0 or j >= n:
                continue
            od = dets[j]
            if (
                fd.det_l is not None
                and od.det_r is not None
                and _det_conf(fd.det_l) >= solid
                and _det_conf(od.det_r) >= solid
            ):
                xyz = plane.estimate_ball_xyz(
                    fd.det_l, od.det_r, P1, P2, pos_l, pos_r,
                )
                if xyz is not None:
                    return xyz, f"L0/R{j - i:+d}"
            if (
                fd.det_r is not None
                and od.det_l is not None
                and _det_conf(fd.det_r) >= solid
                and _det_conf(od.det_l) >= solid
            ):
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
    Stereo path + Call from ball centres vs posts.

    Call = first field→through only (+Z → −Z). Rebound is ignored.
    """
    frame_xyz: list[tuple[float, float, float] | None] = []
    samples: list[tuple[int, tuple[float, float, float]]] = []
    cross_frame_hits = 0
    z_plane = 0.0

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

    frame_xyz, z_flipped = _ensure_field_positive_z(frame_xyz)
    if z_flipped:
        samples = [(i, p) for i, p in enumerate(frame_xyz) if p is not None]

    n_stereo = len(samples)
    note = f"stereo pts={n_stereo}/{len(dets)}"
    if cross_frame_hits:
        note += f" (cross-frame {cross_frame_hits})"
    if z_flipped:
        note += "; Z flipped so + is field / entering"

    crossing: tuple[float, float, float] | None = None
    final = EventCall.NO_CROSS
    if n_stereo >= MIN_STEREO_FOR_CALL:
        crossing, tag, _fi = _find_one_way_crossing(samples, frame_xyz, z_plane)
        if crossing is not None:
            raw = plane.live_ball_call(crossing[0], z_plane, baseline, 0.0)
            ev = _call_to_event(raw)
            if ev is not None:
                final = ev
                half = float(baseline) * 0.5
                note += (
                    f"; {tag} X={crossing[0]:+.3f} "
                    f"(posts ±{half:.3f}m) {raw} (one-way)"
                )
            else:
                crossing = None
    elif n_stereo == 0:
        note += "; ball not locked in both cameras (no stereo 3D)"
    else:
        note += "; need ≥2 stereo pts for a plane crossing"

    # Full path for replay display; Call marker stays on the one-way hit
    frame_xyz = _fill_frame_xyz_gaps(
        frame_xyz, crossing=crossing, z_plane=z_plane,
    )
    path = [p for p in frame_xyz if p is not None]
    if crossing is not None and not any(
        abs(p[2] - z_plane) < 1e-4 for p in path
    ):
        path.append(crossing)

    frame_uv_l = _build_trail_uvs(dets, side="l", frame_xyz=frame_xyz, P=P1)
    frame_uv_r = _build_trail_uvs(dets, side="r", frame_xyz=frame_xyz, P=P2)

    return EventResult(
        call=final,
        banner=_banner_for(final, n_stereo),
        path_xyz=path,
        frame_xyz=frame_xyz,
        frame_uv_l=frame_uv_l,
        frame_uv_r=frame_uv_r,
        crossing_xyz=crossing,
        crossing_uv_l=_project_xyz_uv(crossing, P1),
        crossing_uv_r=_project_xyz_uv(crossing, P2),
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
        self._epoch = 0  # bumped by discard() so in-flight results are ignored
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

    def discard(self) -> None:
        """Drop queued/ready work; ignore any in-flight decide when it finishes."""
        with self._lock:
            self._epoch += 1
            self._pending = None
            self._latest = None
        while True:
            try:
                job = self._q.get_nowait()
            except Empty:
                break
            if job is None:
                # shutdown sentinel — put it back
                try:
                    self._q.put_nowait(None)  # type: ignore[arg-type]
                except Full:
                    pass
                break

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
                job_epoch = self._epoch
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
                    if job_epoch == self._epoch:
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


def _dominant_motion_blob(motion):
    """Best ball-like mover — prefer this over wall flicker / tiny noise."""
    if motion is None or not motion.ready or not motion.blobs:
        return None
    ranked = [
        b for b in motion.blobs
        if float(b.area) >= OFFLINE_MOTION_MIN_AREA and float(b.compactness) >= 0.20
    ]
    if not ranked:
        ranked = list(motion.blobs)
    return max(
        ranked,
        key=lambda b: math.sqrt(max(float(b.area), 1.0)) * float(b.compactness),
    )


def _real_scene_motion(motion) -> bool:
    return bool(
        is_significant_motion(motion, min_area=OFFLINE_MOTION_MIN_AREA)
    )


def _gate_det_by_motion(
    det,
    motion,
    *,
    min_overlap: float | None = None,
    track_active: bool = False,
    prediction: tuple[float, float] | None = None,
    search_radius: float = OFFLINE_SEARCH_BASE,
):
    """Accept only dets that sit on motion (YOLO alone is never enough)."""
    if det is None or motion is None or not motion.ready:
        return None
    if motion.shake or not motion.blobs:
        return None
    if not track_active and not _real_scene_motion(motion):
        return None

    cx, cy, _conf, xyxy = det
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    need = float(
        min_overlap
        if min_overlap is not None
        else (OFFLINE_MOTION_OVERLAP_TRACK if track_active else OFFLINE_MOTION_OVERLAP)
    )
    ov = box_overlaps_motion(x1, y1, x2, y2, motion.blobs)
    if ov >= need:
        # Already locked: reject jumps far from prediction unless on dominant mover
        if track_active and prediction is not None:
            dist = math.hypot(float(cx) - prediction[0], float(cy) - prediction[1])
            dom = _dominant_motion_blob(motion)
            on_dom = (
                dom is not None
                and math.hypot(float(cx) - float(dom.cx), float(cy) - float(dom.cy))
                <= max(search_radius * 2.2, 280.0)
            )
            if dist > search_radius * 1.6 and not on_dom:
                return None
        return det

    # Motion blink: keep near prediction only when nothing clear is moving
    if (
        track_active
        and prediction is not None
        and not _real_scene_motion(motion)
        and math.hypot(float(cx) - prediction[0], float(cy) - prediction[1])
        <= search_radius * 1.35
    ):
        return det
    return None


def _motion_soft_dets(
    motion,
    *,
    shape_hw: tuple[int, int],
    prediction: tuple[float, float] | None,
    search_radius: float,
    soft_conf: float,
    track_active: bool = False,
) -> list:
    """
    Motion-only proposals for KEEP-ALIVE when a YOLO track already exists.

    Never used to cold-start a "ball" from random movement.
    """
    if not track_active or prediction is None:
        return []
    if motion is None or not motion.ready or motion.shake or not motion.blobs:
        return []
    out: list = []
    for blob in motion.blobs[:5]:
        if float(blob.compactness) < 0.28:
            continue
        w = float(blob.x2 - blob.x1)
        h = float(blob.y2 - blob.y1)
        if w < 6.0 or h < 6.0 or max(w / max(h, 1.0), h / max(w, 1.0)) > 2.2:
            continue
        dist = math.hypot(blob.cx - prediction[0], blob.cy - prediction[1])
        if dist > search_radius * 1.35:
            continue
        xyxy = np.array(
            [blob.x1, blob.y1, blob.x2, blob.y2], dtype=np.float64,
        )
        if not plane._plausible_ball_xyxy(xyxy, shape_hw):
            continue
        c = min(0.04, float(soft_conf) * 0.35)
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
    crop_imgsz = min(max(int(imgsz), 320), max(640, int(imgsz)))
    crops: list = []
    origins: list[tuple[int, int]] = []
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
        crops.append(frame[y1:y2, x1:x2])
        origins.append((x1, y1))
    if not crops:
        return found
    try:
        kw: dict = dict(
            conf=crop_conf,
            imgsz=crop_imgsz,
            verbose=False,
            max_det=3,
            device=dev,
        )
        if ball_classes:
            kw["classes"] = ball_classes
        results = model.predict(crops, **kw)
    except Exception:  # noqa: BLE001
        return found
    for res, (ox, oy) in zip(results, origins):
        if res is None or res.boxes is None or len(res.boxes) == 0:
            continue
        order = res.boxes.conf.argsort(descending=True)
        for idx in order[:3]:
            i = int(idx)
            c = float(res.boxes.conf[i])
            if c < crop_conf:
                continue
            xyxy = res.boxes.xyxy[i].cpu().numpy().astype(np.float64)
            xyxy[0] += ox
            xyxy[2] += ox
            xyxy[1] += oy
            xyxy[3] += oy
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
    _history: list = field(default_factory=list)  # (cx, cy) recent path
    _box_hist: list = field(default_factory=list)  # provisional boxes for backfill
    confirmed: bool = False
    just_confirmed: bool = False
    _stereo_hits: int = 0

    def reset(self) -> None:
        self.kalman.reset()
        self.last = None
        self.misses = 0
        self.ema_w = 0.0
        self.ema_h = 0.0
        self._pred = None
        self._static_hits = 0
        self._history = []
        self._box_hist = []
        self.confirmed = False
        self.just_confirmed = False
        self._stereo_hits = 0

    @property
    def active(self) -> bool:
        return self.kalman.initialized and self.last is not None

    def begin_frame(self) -> tuple[tuple[float, float] | None, float]:
        self.just_confirmed = False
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

    def _trajectory_ok(self) -> bool:
        """True when recent centres move as a path, not jitter on one spot."""
        pts = self._history[-TRAJ_NEED_FRAMES:]
        if len(pts) < TRAJ_NEED_FRAMES:
            return False
        path = sum(
            math.hypot(x1 - x0, y1 - y0)
            for (x0, y0), (x1, y1) in zip(pts, pts[1:])
        )
        disp = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        return disp >= TRAJ_MIN_DISP_PX or path >= TRAJ_MIN_PATH_PX

    def commit(
        self,
        det,
        motion=None,
        *,
        stereo_ok: bool = False,
        require_stereo: bool = False,
        frame_i: int = -1,
    ) -> tuple | None:
        """
        Update track. Emit a yellow box only after confirmation
        (trajectory + stereo when required). Provisional boxes are kept so
        early ball frames can be backfilled the moment we lock.
        """
        cx, cy, conf, xyxy = det
        if motion is not None and _real_scene_motion(motion):
            x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
            if box_overlaps_motion(x1, y1, x2, y2, motion.blobs) < OFFLINE_MOTION_OVERLAP_TRACK:
                return None

        self.kalman.update(float(cx), float(cy))
        out = self._smooth_box(float(cx), float(cy), xyxy, float(conf))
        self.last = out
        self.misses = 0
        self._history.append((float(cx), float(cy)))
        self._box_hist.append((int(frame_i), out))
        keep = max(24, TRAJ_NEED_FRAMES * 8)
        if len(self._history) > keep:
            self._history = self._history[-keep:]
            self._box_hist = self._box_hist[-keep:]
        if stereo_ok:
            self._stereo_hits += 1

        # Still lock (posts / wall) after firm confirm — drop quickly
        if self.confirmed and self.kalman.speed_px < OFFLINE_MIN_SPEED_PX:
            self._static_hits += 1
            if self._static_hits >= 5:
                self.reset()
                return None
        else:
            self._static_hits = 0

        if not self.confirmed:
            stereo_ready = (not require_stereo) or self._stereo_hits >= 1
            if self._trajectory_ok() and stereo_ready:
                self.confirmed = True
                self.just_confirmed = True
            else:
                return None  # provisional — no box yet (backfilled on confirm)
        return out

    def take_backfill_boxes(self) -> list[tuple[int, object]]:
        """Provisional (frame_i, box) before the confirm frame."""
        if len(self._box_hist) < 2:
            return []
        return list(self._box_hist[:-1])

    def seed_xy_wh(self) -> tuple[float, float, float, float] | None:
        """Centre + size for motion-path backfill after lock."""
        if self.last is None:
            return None
        cx, cy, _c, xy = self.last
        w = max(8.0, float(xy[2] - xy[0]))
        h = max(8.0, float(xy[3] - xy[1]))
        if self.ema_w > 1.0:
            w, h = float(self.ema_w), float(self.ema_h)
        return float(cx), float(cy), w, h

    def _snap_to_motion(self, cx: float, cy: float, motion) -> tuple[float, float] | None:
        """Nearest ball-like mover, preferring the dominant blob."""
        if motion is None or not motion.ready or not motion.blobs:
            return None
        dom = _dominant_motion_blob(motion)
        chosen = None
        best_s = -1.0
        for blob in motion.blobs:
            if float(blob.area) < OFFLINE_MOTION_MIN_AREA * 0.5:
                continue
            dist = math.hypot(float(blob.cx) - cx, float(blob.cy) - cy)
            max_d = 320.0 if (dom is not None and blob is dom) else 180.0
            if dist > max_d:
                continue
            s = (
                float(blob.compactness) * 100.0
                + min(math.sqrt(max(float(blob.area), 1.0)), 60.0)
                - dist * 0.35
            )
            if dom is not None and blob is dom:
                s += 80.0
            if s > best_s:
                best_s = s
                chosen = blob
        if chosen is None or best_s <= 0.0:
            return None
        side = max(8.0, math.sqrt(max(float(chosen.area), 1.0)))
        self.ema_w = 0.6 * max(self.ema_w, side) + 0.4 * side
        self.ema_h = self.ema_w
        return float(chosen.cx), float(chosen.cy)

    def coast(self, motion=None) -> tuple | None:
        """Keep box only after firm confirm; snap to nearby motion when possible."""
        if self.last is None or not self.confirmed:
            return None
        if motion is not None and motion.ready and motion.shake:
            self.reset()
            return None
        if self._pred is None:
            return self.last

        cx, cy = float(self._pred[0]), float(self._pred[1])
        _, _, conf, lxy = self.last

        if motion is not None and _real_scene_motion(motion):
            lov = box_overlaps_motion(
                float(lxy[0]), float(lxy[1]), float(lxy[2]), float(lxy[3]),
                motion.blobs,
            )
            snapped = self._snap_to_motion(cx, cy, motion)
            if snapped is not None:
                cx, cy = snapped
            elif lov < OFFLINE_MOTION_OVERLAP_TRACK:
                # Clear mover elsewhere, lock not on it — drop
                self.reset()
                return None

        if self.ema_w <= 1.0:
            hw = hh = 12.0
        else:
            hw, hh = 0.5 * self.ema_w, 0.5 * self.ema_h
        xyxy = np.array([cx - hw, cy - hh, cx + hw, cy + hh], dtype=np.float64)
        out = (float(cx), float(cy), float(conf), xyxy)
        self.last = out
        return out

    def miss(self, motion=None) -> tuple | None:
        self.misses += 1
        # Provisional tracks die fast; firm tracks get a longer hold
        hold = TRAJ_NEED_FRAMES + 2 if not self.confirmed else OFFLINE_HOLD_MISSES
        if self.misses > hold:
            self.reset()
            return None
        return self.coast(motion)


def _motion_blob_candidates(motion, top_k: int = 4) -> list:
    """Ball-like movers this frame (for backward path association)."""
    if motion is None or not motion.ready or not motion.blobs:
        return []
    ranked = [
        b for b in motion.blobs
        if float(b.area) >= OFFLINE_MOTION_MIN_AREA * 0.45
        and float(b.compactness) >= 0.18
    ]
    if not ranked:
        ranked = list(motion.blobs)
    ranked.sort(
        key=lambda b: math.sqrt(max(float(b.area), 1.0)) * float(b.compactness),
        reverse=True,
    )
    return ranked[: max(1, int(top_k))]


def _det_from_motion_blob(blob, w: float, h: float, conf: float = 0.05) -> tuple:
    cx, cy = float(blob.cx), float(blob.cy)
    side = max(8.0, math.sqrt(max(float(blob.area), 1.0)))
    bw = float(w) if w > 1.0 else side
    bh = float(h) if h > 1.0 else side
    hw, hh = 0.5 * bw, 0.5 * bh
    xyxy = np.array([cx - hw, cy - hh, cx + hw, cy + hh], dtype=np.float64)
    return cx, cy, float(conf), xyxy


def _backfill_motion_path(
    dets: list[FrameDet],
    trail: list,
    *,
    side: str,
    seed_cx: float,
    seed_cy: float,
    box_w: float,
    box_h: float,
    confirm_i: int,
    max_back: int = MOTION_BACKFILL_MAX,
) -> int:
    """
    Once a ball is locked, walk motion blobs backward and paint boxes on
    earlier frames that were movers but not yet labelled as ball.
    """
    cx, cy = float(seed_cx), float(seed_cy)
    filled = 0
    gate = float(MOTION_BACKFILL_GATE_PX)
    misses = 0
    for fi in range(int(confirm_i) - 1, max(-1, int(confirm_i) - max_back - 1), -1):
        if fi < 0 or fi >= len(dets) or fi >= len(trail):
            break
        blobs = trail[fi] or []
        if not blobs:
            misses += 1
            if misses >= 2:
                break
            gate *= 1.2
            continue
        best = None
        best_d = 1e9
        for b in blobs:
            d = math.hypot(float(b.cx) - cx, float(b.cy) - cy)
            if d < best_d:
                best_d = d
                best = b
        if best is None or best_d > gate:
            break
        misses = 0
        gate = float(MOTION_BACKFILL_GATE_PX)
        box = _det_from_motion_blob(best, box_w, box_h)
        old = dets[fi]
        if side == "l":
            if old.det_l is None:
                dets[fi] = FrameDet(det_l=box, det_r=old.det_r)
                filled += 1
            else:
                box = old.det_l
        else:
            if old.det_r is None:
                dets[fi] = FrameDet(det_l=old.det_l, det_r=box)
                filled += 1
            else:
                box = old.det_r
        cx, cy = float(box[0]), float(box[1])
    return filled


def _score_det(
    det,
    prediction: tuple[float, float] | None,
    search_radius: float,
    motion,
) -> float | None:
    """Score gated dets: motion overlap + YOLO conf + pull to dominant mover."""
    cx, cy, conf, xyxy = det
    if motion is None or not motion.ready or not motion.blobs:
        return None
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    ov = box_overlaps_motion(x1, y1, x2, y2, motion.blobs)
    if ov < OFFLINE_MOTION_OVERLAP_TRACK:
        return None
    score = 800.0 * ov + float(conf) * 700.0
    dom = _dominant_motion_blob(motion)
    if dom is not None:
        d_dom = math.hypot(float(cx) - float(dom.cx), float(cy) - float(dom.cy))
        if d_dom > 260.0 and _real_scene_motion(motion):
            return None
        score += max(0.0, 450.0 - d_dom * 2.5)
    if prediction is not None:
        dist = math.hypot(float(cx) - prediction[0], float(cy) - prediction[1])
        near_dom = (
            dom is not None
            and math.hypot(float(cx) - float(dom.cx), float(cy) - float(dom.cy)) <= 120.0
        )
        if dist > search_radius * 1.6 and not near_dom:
            return None
        score -= dist * 2.5
    return score


def _rank_tracked_dets(
    candidates: list,
    motion,
    *,
    prediction: tuple[float, float] | None,
    search_radius: float,
    track_active: bool,
    top_k: int = STEREO_CAND_TOP,
) -> list:
    """Best-first gated candidates for one side."""
    if not track_active and not _real_scene_motion(motion):
        return []
    ranked: list[tuple[float, object]] = []
    for det in candidates:
        gated = _gate_det_by_motion(
            det, motion,
            track_active=track_active,
            prediction=prediction,
            search_radius=search_radius,
        )
        if gated is None:
            continue
        score = _score_det(gated, prediction, search_radius, motion)
        if score is None:
            continue
        ranked.append((float(score), gated))
    ranked.sort(key=lambda t: t[0], reverse=True)
    return [d for _s, d in ranked[: max(1, int(top_k))]]


def _stereo_dets_agree(
    det_l,
    det_r,
    P1: np.ndarray,
    P2: np.ndarray,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
) -> bool:
    """True when L/R boxes triangulate as the same 3D point."""
    if det_l is None or det_r is None:
        return False
    try:
        return plane.estimate_ball_xyz(det_l, det_r, P1, P2, pos_l, pos_r) is not None
    except Exception:  # noqa: BLE001
        return False


def _pick_stereo_pair(
    cands_l: list,
    cands_r: list,
    motion_l,
    motion_r,
    *,
    pred_l,
    pred_r,
    rad_l: float,
    rad_r: float,
    track_l_active: bool,
    track_r_active: bool,
    confirmed_l: bool,
    confirmed_r: bool,
    P1: np.ndarray | None,
    P2: np.ndarray | None,
    pos_l: np.ndarray | None,
    pos_r: np.ndarray | None,
) -> tuple[object | None, object | None, bool]:
    """
    Choose L/R dets. Prefer a stereo-agreeing pair when geometry is available.
    Before firm lock, mono-only picks are not returned (avoids wall false locks).
    """
    ranked_l = _rank_tracked_dets(
        cands_l, motion_l, prediction=pred_l, search_radius=rad_l,
        track_active=track_l_active,
    )
    ranked_r = _rank_tracked_dets(
        cands_r, motion_r, prediction=pred_r, search_radius=rad_r,
        track_active=track_r_active,
    )
    have_stereo = (
        P1 is not None and P2 is not None
        and pos_l is not None and pos_r is not None
    )
    if have_stereo:
        if ranked_l and ranked_r:
            for dl in ranked_l:
                for dr in ranked_r:
                    if _stereo_dets_agree(dl, dr, P1, P2, pos_l, pos_r):
                        return dl, dr, True
        # Incomplete or disagreeing: mono keep-alive only after firm lock
        return (
            ranked_l[0] if (confirmed_l and ranked_l) else None,
            ranked_r[0] if (confirmed_r and ranked_r) else None,
            False,
        )
    return (
        ranked_l[0] if ranked_l else None,
        ranked_r[0] if ranked_r else None,
        False,
    )


def track_clip_quality(
    frames_l: list[np.ndarray],
    frames_r: list[np.ndarray],
    *,
    model,
    ball_classes: list[int] | None = None,
    imgsz: int = DEFAULT_IMGSZ,
    conf: float = 0.08,
    device: str | None = None,
    P1: np.ndarray | None = None,
    P2: np.ndarray | None = None,
    pos_l: np.ndarray | None = None,
    pos_r: np.ndarray | None = None,
) -> tuple[list[FrameDet], dict]:
    """
    Full-quality ball track over a finished clip (recording / replay / decide).

    Never skips frames for speed: YOLO + motion every frame, low conf.
    Firm yellow boxes need a short consistent trajectory; when P1/P2 are
    provided, a stereo-agreeing L/R pair is required before the first lock.
    """
    n = min(len(frames_l), len(frames_r))
    if n < 1:
        return [], {"n": 0, "hits_l": 0, "hits_r": 0, "hits_both": 0}

    imgsz = max(640, int(imgsz))
    soft_conf = max(OFFLINE_SOFT_CONF, min(float(conf), 0.12))
    yolo_device = plane.resolve_yolo_device(device)
    require_stereo = (
        P1 is not None and P2 is not None
        and pos_l is not None and pos_r is not None
    )
    motion_l = SkyMotionDetector(
        warmup_frames=5,
        min_blob_area=28.0,
        max_blob_area=28000.0,
        diff_threshold=18,
        max_mask_frac=0.14,
        min_compactness=0.18,
    )
    motion_r = SkyMotionDetector(
        warmup_frames=5,
        min_blob_area=28.0,
        max_blob_area=28000.0,
        diff_threshold=18,
        max_mask_frac=0.14,
        min_compactness=0.18,
    )
    track_l = _BallSideTrack()
    track_r = _BallSideTrack()
    dets: list[FrameDet] = []
    trail_l: list = []
    trail_r: list = []
    hits_l = hits_r = hits_both = 0

    def _side_candidates(
        frame, motion, prediction, search_r, *, track_active: bool, confirmed: bool,
    ):
        cands: list = []
        if motion is None or not motion.ready:
            return cands
        # Crop YOLO around movers (needs model confirmation — not motion alone)
        if motion.blobs or is_significant_motion(motion) or track_active:
            cands.extend(
                _detect_in_motion_rois(
                    model, frame, motion, soft_conf, ball_classes, imgsz,
                    yolo_device, prediction=prediction, search_radius=search_r,
                )
            )
        # Motion-soft only after firm lock (keep-alive), never cold-start
        if confirmed:
            cands.extend(
                _motion_soft_dets(
                    motion, shape_hw=frame.shape[:2], prediction=prediction,
                    search_radius=search_r, soft_conf=soft_conf,
                    track_active=True,
                )
            )
        return cands

    for view_l, view_r in zip(frames_l[:n], frames_r[:n]):
        res_l = motion_l.process(view_l)
        res_r = motion_r.process(view_r)
        trail_l.append(_motion_blob_candidates(res_l))
        trail_r.append(_motion_blob_candidates(res_r))

        # Drop a stuck lock before predicting if motion clearly moved elsewhere
        for tr, res in ((track_l, res_l), (track_r, res_r)):
            if not tr.active or tr.last is None or not _real_scene_motion(res):
                continue
            _cx, _cy, _c, xy = tr.last
            ov = box_overlaps_motion(
                float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3]), res.blobs,
            )
            if ov < OFFLINE_MOTION_OVERLAP_TRACK:
                tr.reset()

        pred_l, rad_l = track_l.begin_frame()
        pred_r, rad_r = track_r.begin_frame()
        yolo_l = _yolo_light_frame(view_l)
        yolo_r = _yolo_light_frame(view_r)
        cands_l = _side_candidates(
            yolo_l, res_l, pred_l, rad_l,
            track_active=track_l.active, confirmed=track_l.confirmed,
        )
        cands_r = _side_candidates(
            yolo_r, res_r, pred_r, rad_r,
            track_active=track_r.active, confirmed=track_r.confirmed,
        )

        # Full-frame YOLO every frame — new locks must come from YOLO
        try:
            kw: dict = dict(
                conf=soft_conf, imgsz=int(imgsz), verbose=False,
                device=yolo_device, max_det=8, iou=0.5,
            )
            if ball_classes:
                kw["classes"] = ball_classes
            full = model.predict([yolo_l, yolo_r], **kw)
            cands_l.extend(
                _dets_from_boxes(full[0].boxes, yolo_l.shape[:2], soft_conf)
            )
            cands_r.extend(
                _dets_from_boxes(full[1].boxes, yolo_r.shape[:2], soft_conf)
            )
        except Exception:  # noqa: BLE001
            pass

        pick_l, pick_r, stereo_ok = _pick_stereo_pair(
            cands_l, cands_r, res_l, res_r,
            pred_l=pred_l, pred_r=pred_r,
            rad_l=rad_l, rad_r=rad_r,
            track_l_active=track_l.active,
            track_r_active=track_r.active,
            confirmed_l=track_l.confirmed,
            confirmed_r=track_r.confirmed,
            P1=P1, P2=P2, pos_l=pos_l, pos_r=pos_r,
        )

        frame_i = len(dets)
        last_det_l = (
            track_l.commit(
                pick_l, res_l,
                stereo_ok=bool(stereo_ok and require_stereo),
                require_stereo=require_stereo and not track_l.confirmed,
                frame_i=frame_i,
            )
            if pick_l is not None
            else track_l.miss(res_l)
        )
        last_det_r = (
            track_r.commit(
                pick_r, res_r,
                stereo_ok=bool(stereo_ok and require_stereo),
                require_stereo=require_stereo and not track_r.confirmed,
                frame_i=frame_i,
            )
            if pick_r is not None
            else track_r.miss(res_r)
        )
        # Coast only after a firm (trajectory + stereo) lock
        if last_det_l is None and track_l.confirmed:
            last_det_l = track_l.coast(res_l)
        if last_det_r is None and track_r.confirmed:
            last_det_r = track_r.coast(res_r)

        def _apply_confirm_backfill(track: _BallSideTrack, side: str, trail: list) -> None:
            # 1) YOLO provisional boxes from the lock build-up
            for fi, box in track.take_backfill_boxes():
                if not (0 <= fi < len(dets)):
                    continue
                old = dets[fi]
                if side == "l":
                    if old.det_l is None and box is not None:
                        dets[fi] = FrameDet(det_l=box, det_r=old.det_r)
                        nonlocal_hits[0] += 1
                        if old.det_r is not None:
                            nonlocal_hits[2] += 1
                else:
                    if old.det_r is None and box is not None:
                        dets[fi] = FrameDet(det_l=old.det_l, det_r=box)
                        nonlocal_hits[1] += 1
                        if old.det_l is not None:
                            nonlocal_hits[2] += 1
            # 2) Motion path before first YOLO — entry frames of the same mover
            seed = track.seed_xy_wh()
            if seed is None:
                return
            sx, sy, bw, bh = seed
            filled = _backfill_motion_path(
                dets, trail,
                side=side,
                seed_cx=sx, seed_cy=sy,
                box_w=bw, box_h=bh,
                confirm_i=frame_i,
            )
            if side == "l":
                nonlocal_hits[0] += filled
            else:
                nonlocal_hits[1] += filled

        # mutable counters so nested helper can update hits
        nonlocal_hits = [0, 0, 0]
        if track_l.just_confirmed:
            _apply_confirm_backfill(track_l, "l", trail_l)
            hits_l += nonlocal_hits[0]
            hits_both += nonlocal_hits[2]
        if track_r.just_confirmed:
            nonlocal_hits = [0, 0, 0]
            _apply_confirm_backfill(track_r, "r", trail_r)
            hits_r += nonlocal_hits[1]
            hits_both += nonlocal_hits[2]

        if last_det_l is not None:
            hits_l += 1
        if last_det_r is not None:
            hits_r += 1
        if last_det_l is not None and last_det_r is not None:
            hits_both += 1
        dets.append(FrameDet(det_l=last_det_l, det_r=last_det_r))

    stats = {
        "n": n,
        "hits_l": hits_l,
        "hits_r": hits_r,
        "hits_both": hits_both,
        "imgsz": imgsz,
        "conf": soft_conf,
        "device": yolo_device,
        "yolo_every_frame": True,
        "traj_frames": TRAJ_NEED_FRAMES,
        "stereo_gate": bool(require_stereo),
    }
    return dets, stats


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
    conf: float = 0.08,
    yolo_stride: int = 1,
    max_frames: int = 4000,
    rotate_deg: int = 0,
    device: str | None = None,
    auto_save: bool = True,
) -> EventResult:
    """
    Offline / from-Pi path: full-quality track on the laptop across the whole clip.

    Quality first — no frame dropping for speed, YOLO every frame.
    `yolo_stride` is ignored (kept for API compat); recording never skips.
    """
    _ = yolo_stride  # recording/decide path never skips YOLO for speed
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
    n = n_raw
    # Do NOT downsample the clip for speed — recording quality comes first.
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

    dets, stats = track_clip_quality(
        frames_l, frames_r,
        model=model,
        ball_classes=ball_classes,
        imgsz=imgsz,
        conf=conf,
        device=device,
        P1=P1, P2=P2, pos_l=pos_l, pos_r=pos_r,
    )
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
        f"{result.message}; quality-track fps≈{fps:.1f} frames={n}/{n_raw} "
        f"yolo=every imgsz={stats.get('imgsz')} "
        f"conf={stats.get('conf'):.2f} device={stats.get('device')} "
        f"hits={n_hits}/{n} "
        f"(L={stats.get('hits_l')} R={stats.get('hits_r')} "
        f"both={stats.get('hits_both')})"
    )

    if auto_save:
        def _save_bg(res: EventResult = result, clip_fps: float = fps) -> None:
            try:
                save_event(res, clip_fps)
            except Exception as exc:  # noqa: BLE001
                print(f"  ! Event save failed: {exc}")

        threading.Thread(target=_save_bg, daemon=True).start()
    return result
