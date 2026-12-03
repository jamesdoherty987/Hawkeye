"""
Pi capture — watch cams, on motion save a short L/R clip for the laptop.

No YOLO here. Laptop runs YOLO with --from-pi on the same shared folder.

Usage
─────
  # Default shared folder: exports/stereo/pi_events
  Pi:     python -m hawkeye.edge
  Laptop: python hawkeye.py --from-pi

  # Custom Ethernet share:
  Pi:     python -m hawkeye.edge --out /mnt/share/pi_events --preview
  Laptop: python hawkeye.py --from-pi /mnt/share/pi_events
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from hawkeye import event_package as pkg
from hawkeye import stereo_config as cfg
from hawkeye import stereo_plane_calib as plane
from hawkeye.settings import apply_settings, get_settings
from hawkeye.sky_motion import SkyMotionDetector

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
        description="Hawkeye Pi capture — motion → save clips for laptop --from-pi",
    )
    parser.add_argument("--left", type=int, default=None)
    parser.add_argument("--right", type=int, default=None)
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
    parser.add_argument("--preview", action="store_true", help="Show OpenCV preview")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    if args.config:
        settings = get_settings(Path(args.config), reload=True)
    else:
        apply_settings(settings)

    if args.list:
        found = plane.list_cameras()
        if not found:
            print("  (none)")
            return 1
        for i, sz in found:
            print(f"  → {i} OK  {sz}")
        return 0

    events_dir = pkg.ensure_events_dir(Path(args.out))
    rotate_deg = int(args.rotate) if args.rotate is not None else int(cfg.SIDEWAYS_ROTATE_DEG)
    if rotate_deg not in (0, 90, 270):
        rotate_deg = 90
    pre_roll_s = max(0.3, float(args.pre_roll))
    lost_s = max(0.3, float(args.lost_s))
    max_s = max(2.0, float(args.max_s))
    cooldown_s = max(0.2, float(args.cooldown_s))
    process_every = max(1, int(args.process_every))

    try:
        cam_l, cam_r = plane.resolve_camera_pair(args.left, args.right)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    cap_l = plane.open_camera(cam_l)
    cap_r = plane.open_camera(cam_r)
    plane.save_cameras(cam_l, cam_r)

    motion_l = SkyMotionDetector(
        warmup_frames=settings.motion_warmup_frames,
        min_blob_area=settings.motion_min_blob_area,
        max_blob_area=settings.motion_max_blob_area,
        diff_threshold=settings.motion_diff_threshold,
    )
    motion_r = SkyMotionDetector(
        warmup_frames=settings.motion_warmup_frames,
        min_blob_area=settings.motion_min_blob_area,
        max_blob_area=settings.motion_max_blob_area,
        diff_threshold=settings.motion_diff_threshold,
    )

    # Pre-roll of raw (unrotated) frames for encoding without double-rotate issues
    preroll_n = 36
    preroll_l: deque[np.ndarray] = deque(maxlen=preroll_n)
    preroll_r: deque[np.ndarray] = deque(maxlen=preroll_n)

    recording = False
    rec_l: list[np.ndarray] = []
    rec_r: list[np.ndarray] = []
    last_motion_t = -1e9
    cooldown_until = 0.0
    frame_i = 0
    fps_ema = 25.0
    t_prev = time.time()
    published = 0

    print(
        f"\n  Hawkeye Pi capture — motion only (no YOLO)\n"
        f"  Cams     L={cam_l}  R={cam_r}  rotate={rotate_deg}\n"
        f"  Saving to {events_dir}\n"
        f"  Motion every {process_every} frame(s)  "
        f"pre-roll={pre_roll_s:.1f}s  lost={lost_s:.1f}s  max={max_s:.1f}s\n"
        f"  Laptop:  python hawkeye.py --from-pi"
        + (f" {events_dir}" if Path(args.out).resolve() != pkg.DEFAULT_PI_EVENTS.resolve() else "")
        + "\n"
        f"  (same folder + matching --gaa-goal / hawkeye.toml)\n"
        f"  Stop: Ctrl+C"
        + ("  ·  preview: Q quit" if args.preview else "")
        + "\n"
    )

    if args.preview:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 720)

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

            motion = False
            if frame_i % process_every == 0:
                # Half-res motion like live
                scale = float(settings.motion_scale)
                if scale < 0.99:
                    small_l = cv2.resize(view_l, None, fx=scale, fy=scale)
                    small_r = cv2.resize(view_r, None, fx=scale, fy=scale)
                else:
                    small_l, small_r = view_l, view_r
                res_l = motion_l.process(small_l)
                res_r = motion_r.process(small_r)
                motion = bool(
                    (res_l.ready and res_l.blobs) or (res_r.ready and res_r.blobs)
                )
            frame_i += 1

            if recording:
                rec_l.append(raw_l.copy())
                rec_r.append(raw_r.copy())
                if motion:
                    last_motion_t = now
                elapsed = now - rec_started
                quiet = (now - last_motion_t) >= lost_s
                if quiet or elapsed >= max_s:
                    n = min(len(rec_l), len(rec_r))
                    rec_l, rec_r = rec_l[:n], rec_r[:n]
                    if n >= 6:
                        try:
                            tmp = pkg.begin_package(events_dir)
                            _write_pair_mp4(
                                tmp / pkg.LEFT_NAME,
                                tmp / pkg.RIGHT_NAME,
                                rec_l,
                                rec_r,
                                fps_ema,
                            )
                            pkg.write_meta(
                                tmp,
                                left_index=cam_l,
                                right_index=cam_r,
                                rotate_deg=rotate_deg,
                                fps=round(fps_ema, 2),
                                n_frames=n,
                                duration_s=round(elapsed, 2),
                                source="edge_capture",
                            )
                            final = pkg.publish_package(tmp, events_dir)
                            published += 1
                            print(
                                f"  Saved {final.name}  "
                                f"({n} frames ≈{elapsed:.1f}s)  → {events_dir}"
                            )
                        except Exception as exc:  # noqa: BLE001
                            print(f"  ERROR publishing event: {exc}", file=sys.stderr)
                    else:
                        print(f"  Discarded short motion ({n} frames)")
                    recording = False
                    rec_l, rec_r = [], []
                    cooldown_until = now + cooldown_s
                    motion_l.reset()
                    motion_r.reset()
            else:
                if motion and now >= cooldown_until:
                    recording = True
                    rec_started = now
                    last_motion_t = now
                    rec_l = list(preroll_l)
                    rec_r = list(preroll_r)
                    print(f"  Motion → recording (pre-roll {len(rec_l)} frames)…")

            if args.preview:
                panel = np.hstack([
                    plane.fit_height(view_l, 480),
                    plane.fit_height(view_r, 480),
                ])
                status = "REC" if recording else ("COOL" if now < cooldown_until else "WATCH")
                col = (0, 0, 220) if recording else (180, 180, 180)
                cv2.putText(
                    panel, f"EDGE {status}  pub={published}  fps={fps_ema:.0f}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA,
                )
                cv2.imshow(WINDOW, panel)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
            else:
                # Headless: still allow Ctrl+C; tiny sleep keeps CPU sane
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
