"""
Pi capture — live JPEG preview to the share; motion clips only while DETECT_ON.

No YOLO here. Laptop runs YOLO with --from-pi on the same shared folder.

Usage
─────
  Pi:     python -m hawkeye.edge --out /mnt/share/pi_events --left 0 --right 2
  Laptop: python hawkeye.py --from-pi

  Laptop D arms DETECT_ON on the share → Pi starts motion→REC.
  Without DETECT_ON the Pi is LIVE-only (fast preview, no clips).
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from hawkeye import event_package as pkg
from hawkeye import stereo_config as cfg
from hawkeye import stereo_plane_calib as plane
from hawkeye.settings import apply_settings, get_settings
from hawkeye.auto_exposure import nudge_if_too_dark, prefer_camera_auto_exposure
from hawkeye.sky_motion import SkyMotionDetector, is_significant_motion

WINDOW = "Hawkeye Edge (Pi)"


def _write_pair_mp4(
    path_l: Path,
    path_r: Path,
    frames_l: list[np.ndarray],
    frames_r: list[np.ndarray],
    fps: float,
) -> None:
    if not frames_l or not frames_r:
        raise RuntimeError("no frames to write")
    h, w = frames_l[0].shape[:2]
    hr, wr = frames_r[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    wl = cv2.VideoWriter(str(path_l), fourcc, max(fps, 8.0), (w, h))
    wr_w = cv2.VideoWriter(str(path_r), fourcc, max(fps, 8.0), (wr, hr))
    if not wl.isOpened() or not wr_w.isOpened():
        wl.release()
        wr_w.release()
        raise RuntimeError(
            f"VideoWriter failed for {path_l.name}/{path_r.name} "
            "(try another codec / disk path)"
        )
    try:
        for fl, fr in zip(frames_l, frames_r):
            if fl.shape[0] != h or fl.shape[1] != w:
                fl = cv2.resize(fl, (w, h))
            if fr.shape[0] != hr or fr.shape[1] != wr:
                fr = cv2.resize(fr, (wr, hr))
            wl.write(fl)
            wr_w.write(fr)
    finally:
        wl.release()
        wr_w.release()


def main(argv: list[str] | None = None) -> int:
    settings = get_settings(reload=True)
    parser = argparse.ArgumentParser(
        description="Hawkeye Pi capture — LIVE preview; motion clips when laptop arms D",
    )
    parser.add_argument(
        "--left", type=str, default=None,
        help="Left cam: index (4), /dev/video4, or /dev/v4l/by-path/…-video-index0",
    )
    parser.add_argument(
        "--right", type=str, default=None,
        help="Right cam: index (1), /dev/video1, or /dev/v4l/by-path/…-video-index0",
    )
    parser.add_argument(
        "--out", type=str, default=str(pkg.DEFAULT_PI_EVENTS),
        help="Shared folder the laptop watches with --from-pi "
             f"(default: {pkg.DEFAULT_PI_EVENTS})",
    )
    parser.add_argument("--rotate", type=int, default=None, choices=(0, 90, 270))
    parser.add_argument("--pre-roll", type=float, default=settings.pre_roll_s)
    parser.add_argument("--lost-s", type=float, default=settings.lost_s)
    parser.add_argument(
        "--max-s", type=float, default=settings.max_buffer_s,
        help="Hard cap on one event length (seconds)",
    )
    parser.add_argument("--cooldown-s", type=float, default=settings.motion_cooldown_s)
    parser.add_argument(
        "--process-every", type=int, default=max(1, settings.process_every),
        help="Run motion every Nth frame (save CPU)",
    )
    parser.add_argument(
        "--force-detect",
        action="store_true",
        help="Ignore DETECT_ON file (always motion/REC) — debug only",
    )
    parser.add_argument(
        "--preview-fps",
        type=float,
        default=15.0,
        help="LIVE JPEG rate to the laptop over the share (default 15; "
             "30 is heavy on Pi CPU + CIFS, try 15 first)",
    )
    parser.add_argument("--preview", action="store_true", help="Show OpenCV preview")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    if args.config:
        settings = get_settings(Path(args.config), reload=True)
    else:
        apply_settings(settings)

    if args.list:
        # Fast: by-path capture links (no open — avoids V4L2 hangs)
        links = plane.list_working_cameras()
        if links:
            print("  Capture nodes (prefer these with --left / --right):")
            for spec, hint in links:
                extra = f"  ({hint})" if hint else ""
                print(f"    {spec}{extra}")
            if len(links) >= 2:
                print(
                    "\n  Example:\n"
                    f"    python -m hawkeye.edge --out /mnt/share/pi_events "
                    f"--left {links[0][0]} --right {links[1][0]}"
                )
        # Also probe numeric indexes that actually read frames
        print("\n  OpenCV indexes that open:")
        found = plane.list_cameras()
        if not found:
            print("    (none)")
            return 1 if not links else 0
        for i, sz in found:
            print(f"    --left/--right {i}   OK  {sz}")
        if len(found) >= 2:
            print(
                f"\n  Or simply:\n"
                f"    python -m hawkeye.edge --out /mnt/share/pi_events "
                f"--left {found[0][0]} --right {found[1][0]}"
            )
        return 0

    events_dir = pkg.ensure_events_dir(Path(args.out))
    # Start LIVE-only unless laptop already armed (or --force-detect)
    if not args.force_detect:
        pkg.set_detect_armed(events_dir, False)

    rotate_deg = int(args.rotate) if args.rotate is not None else int(cfg.SIDEWAYS_ROTATE_DEG)
    if rotate_deg not in (0, 90, 270):
        rotate_deg = 90
    pre_roll_s = max(0.3, float(args.pre_roll))
    lost_s = max(0.3, float(args.lost_s))
    max_s = max(2.0, float(args.max_s))
    cooldown_s = max(0.2, float(args.cooldown_s))
    process_every = max(1, int(args.process_every))

    def _parse_cam(raw: str | None) -> int | str | None:
        if raw is None:
            return None
        s = str(raw).strip()
        if not s:
            return None
        if s.isdigit():
            return int(s)
        return s

    left_spec = _parse_cam(args.left)
    right_spec = _parse_cam(args.right)

    try:
        cam_l, cam_r = plane.resolve_camera_pair(left_spec, right_spec)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    try:
        # Open both before draining frames — sequential open hangs OV9281s on Pi USB
        cap_l, cap_r = plane.open_camera_pair(cam_l, cam_r)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        print(
            "  Tip: prefer device paths + lower preview rate:\n"
            "    python -m hawkeye.edge --out /mnt/share/pi_events "
            "--left /dev/video0 --right /dev/video1 --preview-fps 15\n"
            "  If select() timeout after Ctrl+C:\n"
            "    sudo fuser -k /dev/video0 /dev/video1\n"
            "    # or unplug both cams 5s and replug",
            file=sys.stderr,
        )
        return 1
    if isinstance(cam_l, int) and isinstance(cam_r, int):
        plane.save_cameras(cam_l, cam_r)

    # Light fix: camera AE on + gentle gain if NOIR frames are crushed dark
    # (never block startup if AE ioctls misbehave)
    try:
        print(f"  Exposure L: {prefer_camera_auto_exposure(cap_l)}")
        print(f"  Exposure R: {prefer_camera_auto_exposure(cap_r)}")
        print(f"  {nudge_if_too_dark(cap_l, label='L')}")
        print(f"  {nudge_if_too_dark(cap_r, label='R')}")
    except Exception as exc:  # noqa: BLE001
        print(f"  ! Exposure tweak skipped: {exc}")

    motion_l = SkyMotionDetector(
        warmup_frames=settings.motion_warmup_frames,
        min_blob_area=settings.motion_min_blob_area,
        max_blob_area=settings.motion_max_blob_area,
        diff_threshold=settings.motion_diff_threshold,
        max_mask_frac=settings.motion_max_mask_frac,
    )
    motion_r = SkyMotionDetector(
        warmup_frames=settings.motion_warmup_frames,
        min_blob_area=settings.motion_min_blob_area,
        max_blob_area=settings.motion_max_blob_area,
        diff_threshold=settings.motion_diff_threshold,
        max_mask_frac=settings.motion_max_mask_frac,
    )
    hit_need = max(1, int(settings.motion_hit_frames))
    # One-cam: still a tiny streak so IR flicker alone does not arm REC
    hit_need_one = max(hit_need + 1, 2)
    motion_hits = 0
    both_hits = 0
    one_hits = 0

    preroll_n = 30
    preroll_l: deque[np.ndarray] = deque(maxlen=preroll_n)
    preroll_r: deque[np.ndarray] = deque(maxlen=preroll_n)
    recording = False
    rec_l: list[np.ndarray] = []
    rec_r: list[np.ndarray] = []
    rec_started = 0.0
    last_motion_t = -1e9
    motion_hold_until = 0.0
    cooldown_until = 0.0
    frame_i = 0
    fps_ema = 25.0
    t_prev = time.time()
    published = 0
    last_preview_t = 0.0
    preview_logged = False
    detect_armed = False
    last_detect_check_t = 0.0
    last_status_reason = ""
    last_reason_log_t = 0.0
    publish_lock = threading.Lock()
    publish_busy = False
    preview_fps = float(np.clip(args.preview_fps, 1.0, 30.0))
    preview_every_s = 1.0 / preview_fps

    print(
        f"\n  Hawkeye Pi capture\n"
        f"  Cams     L={cam_l}  R={cam_r}  rotate={rotate_deg}\n"
        f"  Saving to {events_dir}\n"
        f"  LIVE     JPEG preview ~{preview_fps:.0f} fps over share "
        f"(--preview-fps; 30 is max, often too heavy)\n"
        f"  Detect   OFF until laptop presses D (writes {pkg.DETECT_ON_NAME})\n"
        f"  Motion every {process_every} frame(s)  "
        f"need both-cams×{hit_need} or one-cam×{hit_need_one}  "
        f"thr={settings.motion_diff_threshold}  "
        f"min_area={settings.motion_min_blob_area:.0f}  "
        f"pre-roll={pre_roll_s:.1f}s  lost={lost_s:.1f}s  max={max_s:.1f}s\n"
        f"  Laptop:  python hawkeye.py --from-pi\n"
        f"  Stop: Ctrl+C"
        + ("  ·  local preview: Q quit" if args.preview else "")
        + "\n"
    )

    if args.preview:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 720)

    def _publish_async(
        frames_l: list[np.ndarray],
        frames_r: list[np.ndarray],
        fps: float,
        elapsed: float,
    ) -> None:
        nonlocal published, publish_busy
        try:
            tmp = pkg.begin_package(events_dir)
            _write_pair_mp4(
                tmp / pkg.LEFT_NAME,
                tmp / pkg.RIGHT_NAME,
                frames_l,
                frames_r,
                fps,
            )
            pkg.write_meta(
                tmp,
                left_index=cam_l,
                right_index=cam_r,
                rotate_deg=rotate_deg,
                fps=round(fps, 2),
                n_frames=len(frames_l),
                duration_s=round(elapsed, 2),
                source="edge_capture",
            )
            final = pkg.publish_package(tmp, events_dir)
            published += 1
            print(
                f"  ✓ Clip ready  {final.name}  "
                f"({len(frames_l)} frames ≈{elapsed:.1f}s)  → laptop will decide"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  ERROR publishing event: {exc}", file=sys.stderr)
        finally:
            with publish_lock:
                publish_busy = False

    try:
        while True:
            ok_l, raw_l = plane.read_cam(cap_l)
            ok_r, raw_r = plane.read_cam(cap_r)
            if not ok_l or raw_l is None or not ok_r or raw_r is None:
                time.sleep(0.02)
                continue

            now = time.time()
            dt = max(1e-3, now - t_prev)
            t_prev = now
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)
            preroll_n = max(8, int(pre_roll_s * max(fps_ema, 10.0)))
            if preroll_l.maxlen != preroll_n:
                preroll_l = deque(preroll_l, maxlen=preroll_n)
                preroll_r = deque(preroll_r, maxlen=preroll_n)

            preroll_l.append(raw_l.copy())
            preroll_r.append(raw_r.copy())

            view_l = plane.orient_frame(raw_l, rotate_deg)
            view_r = plane.orient_frame(raw_r, rotate_deg)

            # Refresh detect arm from laptop (~4 Hz) — D toggles DETECT_ON file
            if args.force_detect:
                want_detect = True
            elif now - last_detect_check_t >= 0.25:
                last_detect_check_t = now
                want_detect = pkg.detect_is_armed(events_dir)
            else:
                want_detect = detect_armed

            if want_detect != detect_armed:
                detect_armed = want_detect
                motion_hits = both_hits = one_hits = 0
                if detect_armed:
                    print("  -> DETECT ON (laptop armed) - motion clips enabled")
                    motion_l.reset()
                    motion_r.reset()
                    cooldown_until = now + 0.5
                else:
                    print("  -> DETECT OFF - LIVE preview only (no motion/REC)")
                    if recording:
                        print("  (dropped in-progress REC - detect disarmed)")
                    recording = False
                    rec_l, rec_r = [], []
                    motion_l.reset()
                    motion_r.reset()

            # Motion before preview so LIVE status can flash on the laptop while it happens
            motion = False
            motion_seen = False
            hit_l = hit_r = False
            status_reason = "watch"
            status_note = "Watching for motion on both cameras"
            status_need = hit_need
            if not detect_armed:
                status_reason = "detect_off"
                status_note = "Detect OFF — press D on the laptop"
            elif now < cooldown_until:
                status_reason = "cooldown"
                left = max(0.0, cooldown_until - now)
                status_note = f"Cooldowning after last clip ({left:.1f}s)"
            elif recording:
                status_reason = "recording"
                status_note = "Recording motion clip…"
            if detect_armed and frame_i % process_every == 0:
                scale = float(settings.motion_scale)
                if scale < 0.99:
                    small_l = cv2.resize(view_l, None, fx=scale, fy=scale)
                    small_r = cv2.resize(view_r, None, fx=scale, fy=scale)
                else:
                    small_l, small_r = view_l, view_r
                res_l = motion_l.process(small_l)
                res_r = motion_r.process(small_r)
                # Ignore whole-frame shake (camera nudge) and tiny speckles
                hit_l = res_l.ready and is_significant_motion(res_l)
                hit_r = res_r.ready and is_significant_motion(res_r)
                if res_l.shake or res_r.shake:
                    motion_hits = both_hits = one_hits = 0
                    motion = False
                    status_reason = "shake"
                    status_note = "Ignored — whole-frame shake / light pop"
                elif hit_l and hit_r:
                    one_hits = 0
                    both_hits += 1
                    motion_hits = both_hits
                    motion_seen = True
                    status_need = hit_need
                    status_reason = "both"
                    status_note = (
                        f"Motion both cams {both_hits}/{hit_need} — recording soon"
                    )
                    motion = both_hits >= hit_need
                elif hit_l or hit_r:
                    # One cam can still start REC (ball often only strong on one side)
                    both_hits = 0
                    one_hits += 1
                    motion_hits = one_hits
                    motion_seen = True
                    side = "left" if hit_l else "right"
                    status_need = hit_need_one
                    status_reason = "one_cam"
                    status_note = (
                        f"Motion on {side} only {one_hits}/{hit_need_one} "
                        f"— need longer streak or both cams"
                    )
                    motion = one_hits >= hit_need_one
                else:
                    motion_hits = both_hits = one_hits = 0
                    if detect_armed and now >= cooldown_until and not recording:
                        status_reason = "watch"
                        status_note = "Watching for motion on both cameras"
            if motion_seen or motion:
                motion_hold_until = now + 0.45
            live_motion = bool(detect_armed and (now < motion_hold_until or recording))
            if recording:
                since_motion = now - last_motion_t
                if since_motion > 0.15 and since_motion < lost_s and not motion:
                    status_reason = "hang"
                    status_note = (
                        f"Recording — hanging {lost_s - since_motion:.1f}s "
                        f"after last motion (bridging gaps)"
                    )
                else:
                    status_reason = "recording"
                    status_note = "Recording motion clip…"
            elif motion and detect_armed and now >= cooldown_until:
                status_reason = "arming"
                status_note = "Motion confirmed — starting clip"
            frame_i += 1

            if (
                status_reason != last_status_reason
                and status_reason in ("one_cam", "shake", "both", "arming")
                and (now - last_reason_log_t) >= 0.8
            ):
                print(f"  · {status_note}")
                last_status_reason = status_reason
                last_reason_log_t = now
            elif status_reason != last_status_reason:
                last_status_reason = status_reason

            # LIVE JPEG stream (rate from --preview-fps). Same on/off detect.
            # Keep preview tall enough that the laptop UI stays sharp (avoid 240→upscale mush).
            if recording:
                preview_h, preview_q = 360, 45
            elif preview_fps >= 20:
                preview_h, preview_q = 420, 60
            else:
                preview_h, preview_q = 480, 70
            live_status = {
                "detect": detect_armed,
                "motion": live_motion,
                "recording": bool(recording),
                "hits": int(motion_hits),
                "need": int(status_need),
                "hit_l": bool(hit_l),
                "hit_r": bool(hit_r),
                "reason": status_reason,
                "note": status_note,
            }
            if now - last_preview_t >= preview_every_s:
                try:
                    pkg.write_live_preview(
                        events_dir, view_l, view_r,
                        max_h=preview_h, quality=preview_q, write_meta=False,
                        status=live_status,
                    )
                    last_preview_t = now
                    if not preview_logged:
                        pl = events_dir / pkg.PREVIEW_LEFT
                        pr = events_dir / pkg.PREVIEW_RIGHT
                        print(
                            "  ✓ Live preview writing → shared folder "
                            f"(~{1.0 / preview_every_s:.0f} fps)  "
                            f"{pl.name}={pl.stat().st_size}B  {pr.name}={pr.stat().st_size}B"
                        )
                        preview_logged = True
                except Exception as exc:  # noqa: BLE001
                    # Always show the first failures — silent CIFS denials look like “no LIVE”
                    if (not preview_logged) or frame_i % 60 == 0:
                        print(f"  ✗ preview write failed: {exc}", file=sys.stderr)
                        print(
                            f"     Tried {events_dir} — on Pi run: "
                            f"echo test > {events_dir}/write_test.txt",
                            file=sys.stderr,
                        )
            elif live_motion or recording or status_reason in (
                "one_cam", "shake", "cooldown", "hang",
            ):
                # Keep MOTION/REC / reason fresh even between JPEG ticks
                pkg.write_live_status(
                    events_dir,
                    detect=detect_armed,
                    motion=live_motion,
                    recording=bool(recording),
                    hits=int(motion_hits),
                    need=int(status_need),
                    hit_l=bool(hit_l),
                    hit_r=bool(hit_r),
                    reason=status_reason,
                    note=status_note,
                )

            if detect_armed and recording:
                rec_l.append(raw_l.copy())
                rec_r.append(raw_r.copy())
                if motion:
                    last_motion_t = now
                elapsed = now - rec_started
                # Hang after last motion so a brief detect blink does not split one flight
                quiet = (now - last_motion_t) >= lost_s
                if quiet or elapsed >= max_s:
                    n = min(len(rec_l), len(rec_r))
                    frames_l, frames_r = rec_l[:n], rec_r[:n]
                    recording = False
                    rec_l, rec_r = [], []
                    motion_hits = both_hits = one_hits = 0
                    cooldown_until = now + cooldown_s
                    # Do NOT reset motion detectors here — keeps background warm so a
                    # continued flight can re-arm quickly after a short cooldown.
                    if n >= 6:
                        with publish_lock:
                            busy = publish_busy
                            if not busy:
                                publish_busy = True
                        if busy:
                            print(f"  Discarded clip ({n} frames) — still publishing prior")
                        else:
                            # Don't block LIVE preview on CIFS mp4 write
                            threading.Thread(
                                target=_publish_async,
                                args=(frames_l, frames_r, fps_ema, elapsed),
                                daemon=True,
                            ).start()
                            why = "max length" if elapsed >= max_s else f"quiet {lost_s:.1f}s"
                            print(
                                f"  … Publishing clip in background "
                                f"({n} frames ≈{elapsed:.1f}s, {why}) — LIVE continues"
                            )
                    else:
                        print(f"  Discarded short motion ({n} frames)")
            elif detect_armed and not recording:
                if motion and now >= cooldown_until:
                    recording = True
                    rec_started = now
                    last_motion_t = now
                    how = (
                        f"both-cams×{hit_need}"
                        if both_hits >= hit_need
                        else f"one-cam×{hit_need_one}"
                    )
                    motion_hits = both_hits = one_hits = 0
                    rec_l = list(preroll_l)
                    rec_r = list(preroll_r)
                    print(
                        f"  * Motion -> REC  "
                        f"(pre-roll {len(rec_l)} frames, {how})"
                    )

            if args.preview:
                panel = np.hstack([
                    plane.fit_height(view_l, 480),
                    plane.fit_height(view_r, 480),
                ])
                if not detect_armed:
                    status = "LIVE-ONLY"
                    col = (80, 200, 80)
                elif recording:
                    status = "REC"
                    col = (0, 0, 220)
                elif now < cooldown_until:
                    status = "COOL"
                    col = (180, 180, 180)
                else:
                    status = "WATCH"
                    col = (180, 180, 180)
                cv2.putText(
                    panel,
                    f"EDGE {status}  pub={published}  fps={fps_ema:.0f}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA,
                )
                cv2.imshow(WINDOW, panel)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
            else:
                time.sleep(0.001)

    except KeyboardInterrupt:
        print("\n  Stopped.")
    finally:
        cap_l.release()
        cap_r.release()
        if args.preview:
            cv2.destroyAllWindows()

    print(f"  Done. Saved {published} clip(s) → {events_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
