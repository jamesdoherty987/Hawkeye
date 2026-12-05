"""
Shared Pi → laptop event clips.

Default shared folder:
  exports/stereo/pi_events/

  pi_events/event_YYYYMMDD_HHMMSS/
    left.mp4
    right.mp4
    meta.json
    READY          ← written last; laptop only picks up complete events

Pi:     python -m hawkeye.edge
Laptop: python hawkeye.py --from-pi
(point both at the same folder if you share over Ethernet)
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PI_EVENTS = PROJECT_ROOT / "exports" / "stereo" / "pi_events"
# Old name kept so existing scripts don't break
DEFAULT_INBOX = DEFAULT_PI_EVENTS

LEFT_NAME = "left.mp4"
RIGHT_NAME = "right.mp4"
META_NAME = "meta.json"
READY_NAME = "READY"
DONE_NAME = "DONE"          # laptop finished processing
FAILED_NAME = "FAILED"      # laptop failed (kept for debug)
CLAIMED_NAME = "CLAIMED"    # laptop is working on it

# Near-live dual preview written by Pi edge for the laptop WAIT screen
PREVIEW_LEFT = "preview_left.jpg"
PREVIEW_RIGHT = "preview_right.jpg"
PREVIEW_META = "preview.json"
# Tiny status beside previews: motion / REC so the laptop UI can flash live
PREVIEW_STATUS = "preview_status.json"

# Laptop presses D → creates this file; Pi only motion/REC while it exists
DETECT_ON_NAME = "DETECT_ON"


def detect_is_armed(events_dir: Path) -> bool:
    return (Path(events_dir) / DETECT_ON_NAME).is_file()


def set_detect_armed(events_dir: Path, armed: bool) -> None:
    """Laptop ↔ Pi handshake: armed means Pi may motion-REC clips."""
    path = Path(events_dir) / DETECT_ON_NAME
    try:
        if armed:
            path.write_text(
                f"armed_at={time.time():.3f}\n",
                encoding="utf-8",
            )
        elif path.is_file():
            path.unlink()
    except OSError:
        pass

# Common Windows ICS share used with the Pi Ethernet setup
_SHARE_CANDIDATES = (
    Path(r"C:\HawkeyeShare\pi_events"),
    Path.home() / "HawkeyeShare" / "pi_events",
)


def _looks_like_live_share(folder: Path) -> bool:
    """True if this folder has a fresh preview or recent event packages."""
    if not folder.is_dir():
        return False
    pl = folder / PREVIEW_LEFT
    pr = folder / PREVIEW_RIGHT
    if pl.is_file() and pr.is_file():
        try:
            age = time.time() - max(pl.stat().st_mtime, pr.stat().st_mtime)
            if age <= 30.0:
                return True
        except OSError:
            pass
    try:
        for child in folder.iterdir():
            if child.is_dir() and child.name.startswith("event_"):
                return True
    except OSError:
        pass
    return False


def resolve_pi_events_dir(
    explicit: Path | str | None = None,
    *,
    configured: Path | str | None = None,
) -> Path:
    """
    Pick the shared Pi→laptop folder.

    Order: CLI path → hawkeye.toml path → live HawkeyeShare → project default.
    Bare `--from-pi` used to always watch the empty project folder while the Pi
    wrote into C:\\HawkeyeShare\\pi_events — that looked like “no live feed”.
    """
    if explicit is not None and str(explicit).strip() and str(explicit) != "DEFAULT":
        return ensure_events_dir(Path(explicit))

    if configured is not None and str(configured).strip():
        return ensure_events_dir(Path(configured))

    for cand in _SHARE_CANDIDATES:
        if _looks_like_live_share(cand):
            return ensure_events_dir(cand)

    return ensure_events_dir(DEFAULT_PI_EVENTS)


def write_live_status(
    events_dir: Path,
    *,
    detect: bool = False,
    motion: bool = False,
    recording: bool = False,
    hits: int = 0,
    need: int = 0,
    hit_l: bool = False,
    hit_r: bool = False,
    reason: str = "",
    note: str = "",
) -> None:
    """Lightweight Pi→laptop live state (motion / REC) next to the preview JPEGs."""
    path = Path(events_dir) / PREVIEW_STATUS
    payload = {
        "t": time.time(),
        "detect": bool(detect),
        "motion": bool(motion),
        "recording": bool(recording),
        "hits": int(hits),
        "need": int(need),
        "hit_l": bool(hit_l),
        "hit_r": bool(hit_r),
        "reason": str(reason or ""),
        "note": str(note or ""),
    }
    try:
        path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    except OSError:
        pass


def read_live_status(
    events_dir: Path,
    *,
    max_age_s: float = 2.0,
) -> dict[str, Any] | None:
    """Read Pi live status if fresh. Returns None when missing/stale."""
    path = Path(events_dir) / PREVIEW_STATUS
    if not path.is_file():
        return None
    try:
        age = time.time() - path.stat().st_mtime
        if age > max_age_s:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def write_live_preview(
    events_dir: Path,
    frame_l: Any,
    frame_r: Any,
    *,
    max_h: int = 480,
    quality: int = 70,
    write_meta: bool = False,
    status: dict[str, Any] | None = None,
    fast: bool = False,
) -> None:
    """
    Atomically refresh preview JPEGs the laptop can show as a live feed.

    Encodes in-memory then writes bytes — cv2.imwrite() to CIFS often fails with
    "permission denied" even when the share is writable.

    ``fast=True``: one direct overwrite per JPEG (no tmp+rename). Slightly more
    tear risk on the laptop; much less CIFS chatter — needed for higher LIVE Hz.
    """
    import os
    import cv2  # local: keep event_package import light for non-cv callers

    def _scale(img: Any) -> Any:
        h, w = img.shape[:2]
        if h <= max_h:
            return img
        scale = max_h / float(h)
        return cv2.resize(img, (max(1, int(w * scale)), max_h), interpolation=cv2.INTER_AREA)

    def _atomic_jpg(path: Path, img: Any) -> None:
        ok, buf = cv2.imencode(
            ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
        )
        if not ok:
            return
        data = buf.tobytes()
        if fast:
            # One CIFS write — preview can tear for a frame; rate matters more
            path.write_bytes(data)
            return
        tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp")
        try:
            tmp.write_bytes(data)
            try:
                tmp.replace(path)
            except OSError:
                # CIFS sometimes blocks rename-over; overwrite in place
                path.write_bytes(data)
                tmp.unlink(missing_ok=True)
        except OSError as exc:
            try:
                # Last resort: direct overwrite (may tear briefly on laptop)
                path.write_bytes(data)
            except OSError as exc2:
                raise OSError(
                    f"preview write failed for {path.name}: {exc2} "
                    f"(tmp also failed: {exc})"
                ) from exc2
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    events_dir.mkdir(parents=True, exist_ok=True)
    _atomic_jpg(events_dir / PREVIEW_LEFT, _scale(frame_l))
    _atomic_jpg(events_dir / PREVIEW_RIGHT, _scale(frame_r))
    # Confirm bytes landed — CIFS can "succeed" poorly; missing files break LIVE
    if not (events_dir / PREVIEW_LEFT).is_file() or not (events_dir / PREVIEW_RIGHT).is_file():
        raise OSError(
            f"preview files missing after write in {events_dir} "
            "(check CIFS mount permissions / remount)"
        )
    # Meta is optional — skipping it avoids an extra CIFS write every frame
    if write_meta:
        try:
            (events_dir / PREVIEW_META).write_text(
                json.dumps({"t": time.time(), "source": "edge_preview"}),
                encoding="utf-8",
            )
        except OSError:
            pass
    if status is not None:
        write_live_status(
            events_dir,
            detect=bool(status.get("detect")),
            motion=bool(status.get("motion")),
            recording=bool(status.get("recording")),
            hits=int(status.get("hits") or 0),
            need=int(status.get("need") or 0),
            hit_l=bool(status.get("hit_l")),
            hit_r=bool(status.get("hit_r")),
            reason=str(status.get("reason") or ""),
            note=str(status.get("note") or ""),
        )


def _decode_jpeg_file(path: Path) -> Any | None:
    """
    Read a JPEG without cv2.imread (ultralytics patches that and crashes on
    empty/partial CIFS files mid-write). Returns None if unreadable.
    """
    import cv2
    import numpy as np

    try:
        if path.stat().st_size < 64:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if not data or len(data) < 64:
        return None
    try:
        arr = np.frombuffer(data, dtype=np.uint8)
        if arr.size == 0:
            return None
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:  # noqa: BLE001 — torn JPEG / OpenCV assert
        return None
    return img


def read_live_preview(
    events_dir: Path,
    *,
    max_age_s: float = 2.5,
    cache: dict[str, Any] | None = None,
) -> tuple[Any, Any] | None:
    """
    Load Pi preview pair if fresh enough. Returns None if stale/missing.

    Pass a reusable ``cache`` dict to skip re-decoding when mtimes are unchanged
    (avoids thrashing CIFS / JPEG decode every UI tick).

    Mid-write empty/torn JPEGs (async Pi preview) return the last good cache
    pair when available — never raise.
    """
    pl = events_dir / PREVIEW_LEFT
    pr = events_dir / PREVIEW_RIGHT
    if not pl.is_file() or not pr.is_file():
        return None
    try:
        mt_l = pl.stat().st_mtime
        mt_r = pr.stat().st_mtime
        age = time.time() - max(mt_l, mt_r)
        if age > max_age_s:
            return None
        if (
            cache is not None
            and cache.get("mt_l") == mt_l
            and cache.get("mt_r") == mt_r
            and cache.get("img_l") is not None
            and cache.get("img_r") is not None
        ):
            return cache["img_l"], cache["img_r"]
        img_l = _decode_jpeg_file(pl)
        img_r = _decode_jpeg_file(pr)
    except OSError:
        return None
    if img_l is None or img_r is None:
        # Tear during Pi write — keep last good frames if we have them
        if (
            cache is not None
            and cache.get("img_l") is not None
            and cache.get("img_r") is not None
        ):
            return cache["img_l"], cache["img_r"]
        return None
    if cache is not None:
        cache["mt_l"] = mt_l
        cache["mt_r"] = mt_r
        cache["img_l"] = img_l
        cache["img_r"] = img_r
        cache["updated_t"] = time.time()
    return img_l, img_r


@dataclass
class EventPackage:
    path: Path
    left: Path
    right: Path
    meta: dict[str, Any]

    @property
    def event_id(self) -> str:
        return self.path.name


def ensure_events_dir(root: Path | str | None = None) -> Path:
    """Create/return the shared Pi→laptop events folder."""
    folder = Path(root) if root else DEFAULT_PI_EVENTS
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# Back-compat alias
ensure_inbox = ensure_events_dir


def new_event_id(now: datetime | None = None) -> str:
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return f"event_{stamp}"


def begin_package(events_dir: Path, event_id: str | None = None) -> Path:
    """
    Create a temp work dir under events_dir/.tmp_<id>/.
    Caller writes mp4s + meta, then calls publish_package().
    """
    ensure_events_dir(events_dir)
    eid = event_id or new_event_id()
    tmp = events_dir / f".tmp_{eid}"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp


def write_meta(tmp_dir: Path, **fields: Any) -> Path:
    payload = {
        "schema": 1,
        "created": datetime.now().isoformat(timespec="seconds"),
        **fields,
    }
    path = tmp_dir / META_NAME
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def publish_package(tmp_dir: Path, events_dir: Path) -> Path:
    """
    Mark READY and atomically rename .tmp_<id> → <id>.
    Returns the final event directory.
    """
    eid = tmp_dir.name
    if eid.startswith(".tmp_"):
        eid = eid[len(".tmp_"):]
    final = events_dir / eid
    if final.exists():
        shutil.rmtree(final, ignore_errors=True)
    (tmp_dir / READY_NAME).write_text(
        datetime.now().isoformat(timespec="seconds"), encoding="utf-8",
    )
    # Same-filesystem rename is atomic on Linux/Windows NTFS shares when local.
    tmp_dir.rename(final)
    return final


def _load_meta(event_dir: Path) -> dict[str, Any]:
    meta_path = event_dir / META_NAME
    if not meta_path.is_file():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


CLAIMED_STALE_S = 15 * 60  # reclaim packages stuck mid-process


def _claimed_is_stale(event_dir: Path, *, max_age_s: float = CLAIMED_STALE_S) -> bool:
    claimed = event_dir / CLAIMED_NAME
    if not claimed.is_file():
        return False
    try:
        age = time.time() - claimed.stat().st_mtime
    except OSError:
        return True
    return age >= max_age_s


def is_ready(event_dir: Path) -> bool:
    if not event_dir.is_dir():
        return False
    if event_dir.name.startswith("."):
        return False
    if not (event_dir / READY_NAME).is_file():
        return False
    if (event_dir / DONE_NAME).is_file() or (event_dir / FAILED_NAME).is_file():
        return False
    if (event_dir / CLAIMED_NAME).is_file() and not _claimed_is_stale(event_dir):
        return False
    left = event_dir / LEFT_NAME
    right = event_dir / RIGHT_NAME
    return left.is_file() and right.is_file() and left.stat().st_size > 0 and right.stat().st_size > 0


def list_ready(
    events_dir: Path,
    *,
    min_mtime: float | None = None,
) -> list[Path]:
    ensure_events_dir(events_dir)
    ready = [p for p in events_dir.iterdir() if is_ready(p)]
    if min_mtime is not None:
        filtered: list[Path] = []
        for p in ready:
            try:
                ready_t = (p / READY_NAME).stat().st_mtime
            except OSError:
                continue
            if ready_t >= min_mtime:
                filtered.append(p)
        ready = filtered
    return sorted(ready, key=lambda p: p.name)


def count_ready(
    events_dir: Path,
    *,
    min_mtime: float | None = None,
) -> int:
    """How many complete clips are waiting for the laptop (not yet claimed)."""
    return len(list_ready(events_dir, min_mtime=min_mtime))


def skip_ready_before(events_dir: Path, cutoff_t: float) -> int:
    """
    Mark older READY clips as DONE so Enter doesn't drain a backlog.
    Returns how many were skipped.
    """
    n = 0
    for p in list_ready(events_dir):
        try:
            ready_t = (p / READY_NAME).stat().st_mtime
        except OSError:
            continue
        if ready_t < cutoff_t:
            mark_done(p, call="skipped", message="older than this laptop session")
            n += 1
    return n


def claim_package(event_dir: Path) -> EventPackage | None:
    """Mark CLAIMED so another laptop process won't double-take."""
    if not is_ready(event_dir):
        return None
    try:
        (event_dir / CLAIMED_NAME).write_text(
            datetime.now().isoformat(timespec="seconds"), encoding="utf-8",
        )
    except OSError:
        return None
    return EventPackage(
        path=event_dir,
        left=event_dir / LEFT_NAME,
        right=event_dir / RIGHT_NAME,
        meta=_load_meta(event_dir),
    )


def mark_done(event_dir: Path, *, call: str = "", message: str = "") -> None:
    payload = {
        "done_at": datetime.now().isoformat(timespec="seconds"),
        "call": call,
        "message": message,
    }
    (event_dir / DONE_NAME).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    claimed = event_dir / CLAIMED_NAME
    if claimed.exists():
        try:
            claimed.unlink()
        except OSError:
            pass


def mark_failed(event_dir: Path, message: str) -> None:
    (event_dir / FAILED_NAME).write_text(
        json.dumps(
            {
                "failed_at": datetime.now().isoformat(timespec="seconds"),
                "message": message,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    claimed = event_dir / CLAIMED_NAME
    if claimed.exists():
        try:
            claimed.unlink()
        except OSError:
            pass


def poll_next(
    events_dir: Path,
    *,
    settle_s: float = 0.05,
    min_mtime: float | None = None,
) -> EventPackage | None:
    """
    Return the oldest ready package (claimed), or None.
    Brief settle wait avoids racing a half-published rename on slow shares.
    min_mtime: ignore READY files older than this (unix time).

    Callers should throttle this — list_ready walks every event folder on the share.
    """
    ready = list_ready(events_dir, min_mtime=min_mtime)
    if not ready:
        return None
    if settle_s > 0:
        time.sleep(settle_s)
        if not is_ready(ready[0]):
            return None
    return claim_package(ready[0])
