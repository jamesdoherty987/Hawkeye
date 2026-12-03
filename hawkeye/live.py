"""
Hawkeye live — Align → event Play → Result / Replay.

Play pipeline (Pi-efficient):
  WATCH   motion only + pre-roll
  CHECK   YOLO only when motion wakes
  REC     buffer clip until ball lost
  decide  background thread → GOAL / WIDE / NO CROSS
  RESULT  banner; I = instant replay of that event

Usage
─────
  python hawkeye.py
  python hawkeye.py --left 2 --right 1   # optional override
  python hawkeye.py --list
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from hawkeye import event_pipeline as ev
from hawkeye import stereo_config as cfg
from hawkeye import stereo_plane_calib as plane
from hawkeye import ui
from hawkeye.auto_exposure import SoftwareAutoExposure
from hawkeye.ball_fusion import fuse_ball_detection
from hawkeye.ball_kalman import BallKalman
from hawkeye.ball_physics import BallFlightModel
from hawkeye.sky_motion import SkyMotionDetector
from hawkeye.stereo_calibrate import make_proj_matrix


WINDOW = "Hawkeye"
KALMAN_SEARCH_RADIUS = 120.0
KALMAN_MAX_MISSES = 8


class Mode(Enum):
    HELP = auto()
    ALIGN = auto()
    PLAY = auto()
    RESULT = auto()
    REPLAY = auto()


@dataclass
class CamTrackState:
    kalman: BallKalman = field(default_factory=BallKalman)
    flight: BallFlightModel = field(default_factory=BallFlightModel)
    misses: int = 0
    track_id: int | None = None
    source: str = ""

    def reset(self) -> None:
        self.kalman.reset()
        self.flight.reset()
        self.misses = 0
        self.track_id = None
        self.source = ""

    def begin_frame(self, time_s: float) -> tuple[tuple[float, float] | None, float]:
        if self.flight.can_predict():
            try:
                prediction = self.flight.predict(time_s)
            except (np.linalg.LinAlgError, ValueError):
                prediction = None
            if prediction is not None:
                return prediction, self.flight.search_radius(
                    base_radius=KALMAN_SEARCH_RADIUS
                )
        if not self.kalman.initialized:
            return None, KALMAN_SEARCH_RADIUS
        prediction = self.kalman.predict()
        return prediction, self.kalman.search_radius(base_radius=KALMAN_SEARCH_RADIUS)

    def accept(self, pick, time_s: float, fps: float):
        if pick is None:
            self.misses += 1
            self.source = ""
            if self.misses > KALMAN_MAX_MISSES:
                self.reset()
            return None

        cx, cy = float(pick.cx), float(pick.cy)
        ok, _reason = self.flight.gate(time_s, cx, cy, max(fps, 1.0))
        if not ok:
            self.misses += 1
            if self.misses > KALMAN_MAX_MISSES:
                self.reset()
            return None

        self.kalman.update(cx, cy)
        if self.flight.point_count > 0:
            last_t = self.flight._points[-1][0]
            if abs(time_s - last_t) <= 1e-6:
                self.misses = 0
                self.source = pick.source
                self.track_id = pick.track_id
                return _pick_to_det(pick)
        self.flight.add(time_s, cx, cy)
        self.misses = 0
        self.source = pick.source
        self.track_id = pick.track_id
        return _pick_to_det(pick)


def _pick_to_det(pick) -> tuple[float, float, float, np.ndarray]:
    xyxy = np.array([pick.x1, pick.y1, pick.x2, pick.y2], dtype=np.float64)
    return float(pick.cx), float(pick.cy), float(pick.conf), xyxy


def window_client_size(name: str = WINDOW) -> tuple[int, int] | None:
    try:
        rect = cv2.getWindowImageRect(name)
        if rect is not None and len(rect) >= 4 and int(rect[2]) > 16 and int(rect[3]) > 16:
            return int(rect[2]), int(rect[3])
    except cv2.error:
        pass
    return None


def print_startup_guide(
    left: int,
    right: int,
    model_path: str,
    plane_loaded: bool,
    ae_on: bool,
) -> None:
    bar = "═" * 64
    thin = "─" * 64
    print(
        f"\n{bar}\n"
        f"  HAWKEYE  —  event goal line (Pi-efficient)\n"
        f"{bar}\n"
        f"  Cameras   L={left}   R={right}\n"
        f"  Model     {model_path}\n"
        f"  Plane     {'loaded' if plane_loaded else 'Align first'}\n"
        f"  Exposure  {'sky AE on' if ae_on else 'off'}\n"
        f"{thin}\n"
        f"  PLAY FLOW\n"
        f"    WATCH → motion → CHECK ball → REC → decide GOAL/WIDE\n"
        f"    GOAL/WIDE auto-replays  ·  Space pauses  ·  Enter watches again\n"
        f"{thin}\n"
        f"  CALIBRATE\n"
        f"    Follow glowing camera — 4 clicks (BOT→TOP far post)\n"
        f"    Z undo · auto-save · Enter → Play\n"
        f"{thin}\n"
        f"  KEYS\n"
        f"    H help  A align  Enter watch/play  Space/I replay\n"
        f"    E AE    O rotate  Q quit\n"
        f"{bar}\n"
    )


def _click_to_panel(
    mx: int,
    my: int,
    layout: dict,
    view_l: np.ndarray,
    view_r: np.ndarray,
) -> tuple[str, tuple[int, int]] | None:
    nw, nh = layout["nw"], layout["nh"]
    if nw <= 0 or nh <= 0:
        return None
    x0, y0 = layout["x0"], layout["y0"]
    if not (x0 <= mx < x0 + nw and y0 <= my < y0 + nh):
        return None
    sx = (mx - x0) * layout["src_w"] / nw
    sy = (my - y0) * layout["src_h"] / nh
    pair_y0 = layout.get("pair_y0", 0)
    pair_h = layout["pair_h"]
    split_x = layout["split_x"]
    if not (pair_y0 <= sy < pair_y0 + pair_h):
        return None
    sy_pair = sy - pair_y0
    if sx < split_x and split_x > 0:
        x = max(0, min(view_l.shape[1] - 1, int(sx * view_l.shape[1] / split_x)))
        y = max(0, min(view_l.shape[0] - 1, int(sy_pair * view_l.shape[0] / pair_h)))
        return "L", (x, y)
    if layout["src_w"] > split_x:
        lx = sx - split_x
        rw = layout["src_w"] - split_x
        x = max(0, min(view_r.shape[1] - 1, int(lx * view_r.shape[1] / rw)))
        y = max(0, min(view_r.shape[0] - 1, int(sy_pair * view_r.shape[0] / pair_h)))
        return "R", (x, y)
    return None


def _try_snap(
    side: str,
    clicks: plane.ClickState,
    P1: np.ndarray,
    P2: np.ndarray,
    baseline: float,
    extend_up: float,
    snap_l: np.ndarray | None,
    snap_r: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    half = baseline / 2.0
    changed = False
    if side == "L" and len(clicks.far_l) >= 2:
        aff, _m, note = plane.overlay_snap_to_clicks(
            P1, clicks.far_l, +half, 0.0, extend_up,
        )
        if aff is None:
            print(f"  Left snap skipped — {note}")
        else:
            snap_l = aff
            changed = True
            print(f"  Left overlay locked  {note}")
    if side == "R" and len(clicks.far_r) >= 2:
        aff, _m, note = plane.overlay_snap_to_clicks(
            P2, clicks.far_r, -half, 0.0, extend_up,
        )
        if aff is None:
            print(f"  Right snap skipped — {note}")
        else:
            snap_r = aff
            changed = True
            print(f"  Right overlay locked  {note}")
    return snap_l, snap_r, changed


def _fuse_side(
    frame: np.ndarray,
    model: YOLO,
    boxes,
    motion,
    track: CamTrackState,
    time_s: float,
    fps: float,
    conf: float,
    imgsz: int,
    use_motion: bool,
    enable_crop: bool,
):
    prediction, radius = track.begin_frame(time_s)
    pred_active = track.flight.can_predict() or track.kalman.initialized
    pick = fuse_ball_detection(
        frame,
        model,
        boxes,
        motion,
        prediction,
        radius,
        track.track_id,
        pred_active,
        conf,
        imgsz,
        use_motion,
        enable_crop=enable_crop,
        crop_max=2 if enable_crop else 0,
    )
    return track.accept(pick, time_s, fps)


def run_motion(
    motion_l: SkyMotionDetector,
    motion_r: SkyMotionDetector,
    view_l: np.ndarray,
    view_r: np.ndarray,
):
    """Cheap path — always safe to call every frame."""
    return motion_l.process(view_l), motion_r.process(view_r)


def run_yolo_pair(
    model: YOLO,
    view_l: np.ndarray,
    view_r: np.ndarray,
    mr_l,
    mr_r,
    track_l: CamTrackState,
    track_r: CamTrackState,
    conf: float,
    classes: list[int] | None,
    imgsz: int,
    now: float,
    fps: float,
    enable_crop: bool,
) -> tuple:
    """YOLO + fusion — only call from CHECK / REC."""
    kw: dict = dict(conf=conf, imgsz=int(imgsz), verbose=False, iou=0.5)
    if classes:
        kw["classes"] = classes
    results = model.predict([view_l, view_r], **kw)
    boxes_l = results[0].boxes
    boxes_r = results[1].boxes
    crop = bool(enable_crop)
    det_l = _fuse_side(
        view_l, model, boxes_l, mr_l, track_l, now, fps, conf, imgsz, True, crop,
    )
    det_r = _fuse_side(
        view_r, model, boxes_r, mr_r, track_r, now, fps, conf, imgsz, True, crop,
    )
    return det_l, det_r


def _paint_det(img: np.ndarray, det, color=(0, 255, 255)) -> None:
    if det is None:
        return
    x1, y1, x2, y2 = map(int, det[3])
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.circle(img, (int(det[0]), int(det[1])), 5, color, -1)


def _start_record_from_hit(
    record: ev.RecordBuffer,
    preroll: ev.PreRoll,
    now: float,
    view_l: np.ndarray,
    view_r: np.ndarray,
    det_l,
    det_r,
) -> int:
    pre_l, pre_r = preroll.snapshot()
    if pre_l:
        bw, bh = pre_l[-1].shape[1], pre_l[-1].shape[0]
        det_l_b = ev.scale_det_to_buffer(
            det_l, (view_l.shape[1], view_l.shape[0]), (bw, bh),
        )
        det_r_b = ev.scale_det_to_buffer(
            det_r, (view_r.shape[1], view_r.shape[0]), (bw, bh),
        )
    else:
        det_l_b, det_r_b = det_l, det_r
    record.start_from_preroll(pre_l, pre_r, now, det_l_b, det_r_b)
    return len(pre_l)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Hawkeye live — Align + event Play (motion→ball→record→decide)",
    )
    parser.add_argument(
        "--left", type=int, default=None,
        help="Left camera index (default: auto-detect)",
    )
    parser.add_argument(
        "--right", type=int, default=None,
        help="Right camera index (default: auto-detect)",
    )
    parser.add_argument("--baseline", type=float, default=cfg.BASELINE_M)
    parser.add_argument("--behind", type=float, default=cfg.CAM_BEHIND_POST_M)
    parser.add_argument("--h-angle", type=float, default=cfg.H_ANGLE_DEG)
    parser.add_argument("--v-angle", type=float, default=cfg.V_ANGLE_DEG)
    parser.add_argument("--extend", type=float, default=4.0)
    parser.add_argument("--focal", type=float, default=None)
    parser.add_argument("--rotate", type=int, default=None, choices=(0, 90, 270))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--conf", type=float, default=plane.CONFIDENCE)
    parser.add_argument(
        "--imgsz", type=int, default=ev.DEFAULT_IMGSZ,
        help=f"YOLO size (default {ev.DEFAULT_IMGSZ} for Pi)",
    )
    parser.add_argument("--buffer-scale", type=float, default=ev.BUFFER_SCALE)
    parser.add_argument("--pre-roll", type=float, default=ev.PRE_ROLL_S)
    parser.add_argument("--lost-s", type=float, default=ev.LOST_S)
    parser.add_argument("--confirm-s", type=float, default=ev.CONFIRM_ARM_S)
    parser.add_argument("--crop", action="store_true", help="Enable motion-crop YOLO (heavier)")
    parser.add_argument("--no-ae", action="store_true")
    parser.add_argument("--no-help", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        print("Probing cameras:")
        found = plane.list_cameras()
        if not found:
            print("  (none)")
            return 1
        for i, sz in found:
            print(f"  → {i} OK  {sz}")
        saved = plane.load_saved_cameras()
        if saved:
            print(f"  Saved pair: L={saved[0]} R={saved[1]}")
        return 0

    try:
        cam_left, cam_right = plane.resolve_camera_pair(args.left, args.right)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    baseline = float(args.baseline)
    behind = float(args.behind)
    extend_up = float(args.extend)
    h_left = float(args.h_angle)
    h_right = -float(args.h_angle)
    v_angle = float(args.v_angle)
    rotate_deg = int(args.rotate) if args.rotate is not None else int(cfg.SIDEWAYS_ROTATE_DEG)
    if rotate_deg not in (0, 90, 270):
        rotate_deg = 90
    yolo_imgsz = max(160, int(args.imgsz))
    enable_crop = bool(args.crop)
    ae_enabled = not bool(args.no_ae)
    buf_scale = float(np.clip(args.buffer_scale, 0.25, 1.0))
    lost_s = max(0.3, float(args.lost_s))
    confirm_s = max(0.4, float(args.confirm_s))
    model_path = args.model or plane.default_ball_model()

    clicks = plane.ClickState()
    clicks.mode = "far"
    snap_l: np.ndarray | None = None
    snap_r: np.ndarray | None = None
    mode = Mode.HELP if not args.no_help else Mode.ALIGN
    return_mode = Mode.ALIGN
    show_help = mode == Mode.HELP

    model: YOLO | None = None
    ball_classes: list[int] | None = None
    motion_l = SkyMotionDetector(warmup_frames=8)
    motion_r = SkyMotionDetector(warmup_frames=8)
    track_l = CamTrackState()
    track_r = CamTrackState()

    play_phase = ev.PlayPhase.WATCH
    preroll = ev.PreRoll(float(args.pre_roll), 20.0, buf_scale)
    record = ev.RecordBuffer()
    worker = ev.DecideWorker()
    last_event: ev.EventResult | None = None
    confirm_until = 0.0
    processing_hint = False

    replay_idx = 0
    replay_auto = True
    replay_last_advance = 0.0
    raw_wh_l = (640, 480)
    raw_wh_r = (640, 480)
    fps_ema = 0.0
    last_t = time.time()
    frame_i = 0
    toast = ""
    toast_until = 0.0
    just_locked = False

    mouse = {"x": 0, "y": 0, "clicked": False}

    def _flash(msg: str, seconds: float = 2.0) -> None:
        nonlocal toast, toast_until
        toast = msg
        toast_until = time.time() + seconds

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["x"] = x
            mouse["y"] = y
            mouse["clicked"] = True

    layout = {
        "x0": 0, "y0": 0, "nw": 1, "nh": 1,
        "src_w": 1, "src_h": 1, "split_x": 0, "bar_h": 0, "pair_h": 1,
        "pair_y0": 0,
    }

    def enter_watch() -> None:
        nonlocal mode, play_phase, confirm_until, processing_hint
        mode = Mode.PLAY
        play_phase = ev.PlayPhase.WATCH
        confirm_until = 0.0
        processing_hint = worker.busy
        record.clear()
        track_l.reset()
        track_r.reset()

    def ensure_model() -> bool:
        nonlocal model, ball_classes
        if model is not None:
            return True
        model, ball_classes = plane.load_ball_model(model_path)
        return model is not None

    ae_l = ae_r = None
    cap_l = cap_r = None
    try:
        print(f"\nOpening left camera ({cam_left})...")
        cap_l = plane.open_camera(cam_left)
        time.sleep(0.4)
        print(f"Opening right camera ({cam_right})...")
        cap_r = plane.open_camera(cam_right)
        plane.save_cameras(cam_left, cam_right)

        if ae_enabled:
            print("Starting sky auto-exposure (left)...")
            ae_l = SoftwareAutoExposure(cap_l)
            print("Starting sky auto-exposure (right)...")
            ae_r = SoftwareAutoExposure(cap_r)

        ok_l, probe_l = plane.read_cam(cap_l)
        ok_r, probe_r = plane.read_cam(cap_r)
        if not ok_l or probe_l is None or not ok_r or probe_r is None:
            print("ERROR: could not read initial frames.", file=sys.stderr)
            return 1
        if ae_l is not None:
            probe_l = ae_l.process(probe_l)
        if ae_r is not None:
            probe_r = ae_r.process(probe_r)

        raw_wh_l = (probe_l.shape[1], probe_l.shape[0])
        raw_wh_r = (probe_r.shape[1], probe_r.shape[0])

        view_l = plane.orient_frame(probe_l, rotate_deg)
        view_r = plane.orient_frame(probe_r, rotate_deg)
        img_w, img_h = view_l.shape[1], view_l.shape[0]
        img_w_r, img_h_r = view_r.shape[1], view_r.shape[0]
        if args.focal is not None:
            focal_px = float(args.focal)
            focal_r = focal_px * (img_w_r / img_w) if img_w else focal_px
            focal_src = "cli"
        else:
            focal_px, focal_src = cfg.get_focal_px(img_w)
            focal_r, _ = cfg.get_focal_px(img_w_r)

        data = plane.load_plane()
        plane_loaded = data is not None
        cfg.print_summary(focal_px, focal_src, behind_m=behind)
        print_startup_guide(cam_left, cam_right, model_path, plane_loaded, ae_enabled)
        print(
            f"  Event defaults: imgsz={yolo_imgsz}  buffer×{buf_scale:.2f}  "
            f"crop={'on' if enable_crop else 'off'}\n"
        )

        xyz_l, xyz_r = cfg.camera_positions(baseline, behind)
        pos_l = np.array(xyz_l)
        pos_r = np.array(xyz_r)

        def build_projs():
            return (
                make_proj_matrix(pos_l, h_left, v_angle, focal_px, img_w, img_h),
                make_proj_matrix(pos_r, h_right, v_angle, focal_r, img_w_r, img_h_r),
            )

        if data is not None:
            h_left = float(data.get("h_left_deg", data.get("h_angle_deg", h_left)))
            h_right = float(data.get("h_right_deg", -abs(h_left)))
            v_angle = float(data.get("v_angle_deg", v_angle))
            extend_up = float(data.get("extend_up_m", extend_up))
            behind = float(data.get("cam_behind_post_m", behind))
            xyz_l, xyz_r = cfg.camera_positions(baseline, behind)
            pos_l = np.array(xyz_l)
            pos_r = np.array(xyz_r)
            rd = int(data.get("rotate_deg", rotate_deg))
            if rd in (0, 90, 270):
                rotate_deg = rd
            clicks.load_dict(data.get("clicks", {}))
            sl = data.get("overlay_snap_left")
            sr = data.get("overlay_snap_right")
            snap_l = None if sl is None else np.array(sl, dtype=np.float64)
            snap_r = None if sr is None else np.array(sr, dtype=np.float64)
            if snap_l is not None and snap_r is not None:
                return_mode = Mode.PLAY
                if args.no_help:
                    enter_watch()
                print(f"  Loaded snaps → ready for PLAY  ({plane.PLANE_PATH.name})")
            else:
                print(f"  Loaded {plane.PLANE_PATH.name} — finish Align")

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1400, 900)
        cv2.setMouseCallback(WINDOW, on_mouse)

        while True:
            worker.pump()
            done = worker.pop_result()
            if done is not None:
                last_event = done
                processing_hint = False
                mode = Mode.RESULT
                if done.call == ev.EventCall.GOAL:
                    banner_flash = "GOAL"
                elif done.call == ev.EventCall.WIDE:
                    banner_flash = "WIDE"
                elif done.call == ev.EventCall.SHORT:
                    banner_flash = "TOO SHORT"
                else:
                    banner_flash = "NO CROSS"
                _flash(f"{banner_flash}  ·  Space/I replay  ·  Enter watch", 3.5)
                print(
                    f"  Event → {done.call.value.upper()}  "
                    f"({done.message})  saved={done.saved_path}"
                )
                # Instant replay for decisive calls feels like broadcast Hawkeye
                if done.call in (ev.EventCall.GOAL, ev.EventCall.WIDE) and done.frames_l:
                    mode = Mode.REPLAY
                    replay_idx = 0
                    replay_auto = True
                    replay_last_advance = time.time()

            ring_call = ""
            if mode != Mode.REPLAY:
                ok_l, next_l = plane.read_cam(cap_l)
                ok_r, next_r = plane.read_cam(cap_r)
                if not ok_l or next_l is None or not ok_r or next_r is None:
                    time.sleep(0.02)
                    continue
                if ae_l is not None and ae_enabled:
                    next_l = ae_l.process(next_l)
                if ae_r is not None and ae_enabled:
                    next_r = ae_r.process(next_r)
                frame_l, frame_r = next_l, next_r
                raw_wh_l = (frame_l.shape[1], frame_l.shape[0])
                raw_wh_r = (frame_r.shape[1], frame_r.shape[0])
                view_l = plane.orient_frame(frame_l, rotate_deg)
                view_r = plane.orient_frame(frame_r, rotate_deg)
            else:
                if last_event is None or not last_event.frames_l:
                    enter_watch()
                    print("  Replay empty → WATCH")
                    continue
                n_rep = len(last_event.frames_l)
                replay_idx = int(np.clip(replay_idx, 0, n_rep - 1))
                # Gentle autoplay (~12 fps display)
                if replay_auto and (time.time() - replay_last_advance) >= (1.0 / 12.0):
                    replay_last_advance = time.time()
                    if replay_idx < n_rep - 1:
                        replay_idx += 1
                    else:
                        replay_auto = False
                        mode = Mode.RESULT
                frame_l = last_event.frames_l[replay_idx]
                frame_r = last_event.frames_r[replay_idx]
                ring_call = last_event.call.value
                view_l, view_r = frame_l, frame_r

            img_w, img_h = view_l.shape[1], view_l.shape[0]
            img_w_r, img_h_r = view_r.shape[1], view_r.shape[0]
            if args.focal is not None:
                focal_px = float(args.focal)
                focal_r = focal_px * (img_w_r / img_w) if img_w else focal_px
            else:
                focal_px, _ = cfg.get_focal_px(img_w)
                focal_r, _ = cfg.get_focal_px(img_w_r)
            P1, P2 = build_projs()

            now = time.time()
            dt = max(now - last_t, 1e-6)
            last_t = now
            fps_ema = (1.0 / dt) if frame_i == 0 else (0.9 * fps_ema + 0.1 / dt)
            frame_i += 1
            if frame_i % 15 == 0:
                preroll.resize_for_fps(fps_ema)

            disp_l = view_l.copy()
            disp_r = view_r.copy()
            _, y_vis, _ = cfg.lowest_visible_on_far_post(baseline, behind, v_angle)
            y_vis = max(0.0, float(y_vis))
            compact = mode not in (Mode.ALIGN, Mode.HELP)
            # Skip heavy plane draw on replay buffers; keep it for live/align/result
            if mode != Mode.REPLAY:
                plane.draw_goal_plane(
                    disp_l, P1, baseline, extend_up, pos_l, pos_r, "L",
                    show_point_labels=False, y_vis_min=y_vis, affine=snap_l, compact=compact,
                )
                plane.draw_goal_plane(
                    disp_r, P2, baseline, extend_up, pos_l, pos_r, "R",
                    show_point_labels=False, y_vis_min=y_vis, affine=snap_r, compact=compact,
                )

            aligned = snap_l is not None and snap_r is not None
            calib = ui.get_calib_step(
                len(clicks.far_l), len(clicks.far_r),
                snap_l is not None, snap_r is not None,
            )
            if mode == Mode.ALIGN:
                clicks.draw_on(disp_l, disp_r)
                live_toast = toast if now < toast_until else ""
                ui.draw_calib_coach(disp_l, disp_r, calib, now, live_toast)

            ball_call = "none"
            banner = ""
            color = (80, 80, 80)
            det_l = det_r = None
            phase_name = "PLAY"
            rec_frames_ui = None

            if mode == Mode.PLAY and aligned:
                mr_l, mr_r = run_motion(motion_l, motion_r, view_l, view_r)
                has_motion = bool(mr_l.blobs) or bool(mr_r.blobs)

                if play_phase == ev.PlayPhase.WATCH:
                    preroll.push(view_l, view_r)
                    phase_name = "WATCH"
                    if has_motion and ensure_model() and model is not None:
                        play_phase = ev.PlayPhase.CONFIRM
                        confirm_until = now + confirm_s
                        print("  motion → CHECK")
                        det_l, det_r = run_yolo_pair(
                            model, view_l, view_r, mr_l, mr_r, track_l, track_r,
                            args.conf, ball_classes, yolo_imgsz, now, fps_ema, enable_crop,
                        )
                        if det_l is not None or det_r is not None:
                            n_pre = _start_record_from_hit(
                                record, preroll, now, view_l, view_r, det_l, det_r,
                            )
                            play_phase = ev.PlayPhase.RECORD
                            phase_name = "REC"
                            print(f"  ball → REC  (preroll={n_pre})")

                elif play_phase == ev.PlayPhase.CONFIRM:
                    preroll.push(view_l, view_r)
                    phase_name = "CHECK"
                    if ensure_model() and model is not None:
                        det_l, det_r = run_yolo_pair(
                            model, view_l, view_r, mr_l, mr_r, track_l, track_r,
                            args.conf, ball_classes, yolo_imgsz, now, fps_ema, enable_crop,
                        )
                    if det_l is not None or det_r is not None:
                        n_pre = _start_record_from_hit(
                            record, preroll, now, view_l, view_r, det_l, det_r,
                        )
                        play_phase = ev.PlayPhase.RECORD
                        phase_name = "REC"
                        print(f"  ball → REC  (preroll={n_pre})")
                    elif now > confirm_until:
                        play_phase = ev.PlayPhase.WATCH
                        track_l.reset()
                        track_r.reset()
                        print("  CHECK timeout → WATCH")

                elif play_phase == ev.PlayPhase.RECORD:
                    phase_name = "REC"
                    max_frames = max(
                        ev.MIN_TRACK_FRAMES + 1,
                        int(ev.MAX_BUFFER_S * max(fps_ema, 12.0)),
                    )
                    if ensure_model() and model is not None:
                        det_l, det_r = run_yolo_pair(
                            model, view_l, view_r, mr_l, mr_r, track_l, track_r,
                            args.conf, ball_classes, yolo_imgsz, now, fps_ema, enable_crop,
                        )
                    small_l = ev.shrink(view_l, buf_scale)
                    small_r = ev.shrink(view_r, buf_scale)
                    det_l_b = ev.scale_det_to_buffer(
                        det_l,
                        (view_l.shape[1], view_l.shape[0]),
                        (small_l.shape[1], small_l.shape[0]),
                    )
                    det_r_b = ev.scale_det_to_buffer(
                        det_r,
                        (view_r.shape[1], view_r.shape[0]),
                        (small_r.shape[1], small_r.shape[0]),
                    )
                    if len(record.frames_l) < max_frames:
                        record.frames_l.append(small_l)
                        record.frames_r.append(small_r)
                        record.dets.append(ev.FrameDet(det_l=det_l_b, det_r=det_r_b))
                        if det_l is not None:
                            record.last_det_l = now
                        if det_r is not None:
                            record.last_det_r = now
                    rec_frames_ui = len(record.frames_l)
                    _paint_det(disp_l, det_l)
                    _paint_det(disp_r, det_r)

                    if record.both_lost(now, lost_s) or len(record.frames_l) >= max_frames:
                        n = len(record.frames_l)
                        if n >= ev.MIN_TRACK_FRAMES and record.frames_l:
                            bw = record.frames_l[0].shape[1]
                            bh = record.frames_l[0].shape[0]
                            br = record.frames_r[0].shape[1]
                            bhr = record.frames_r[0].shape[0]
                            fx_l, _ = cfg.get_focal_px(bw)
                            fx_r, _ = cfg.get_focal_px(br)
                            Pb1 = make_proj_matrix(pos_l, h_left, v_angle, fx_l, bw, bh)
                            Pb2 = make_proj_matrix(pos_r, h_right, v_angle, fx_r, br, bhr)
                            ok = worker.submit(
                                record.dets, record.frames_l, record.frames_r,
                                Pb1, Pb2, pos_l, pos_r, baseline, fps_ema,
                            )
                            processing_hint = True
                            if ok:
                                print(f"  REC end → decide ({n} frames)")
                            else:
                                _flash("Queued — finishing previous decide", 2.0)
                                print(f"  REC end → queued ({n} frames)")
                        else:
                            print(f"  REC discarded (short: {n})")
                        record.clear()
                        preroll.clear()
                        track_l.reset()
                        track_r.reset()
                        play_phase = ev.PlayPhase.WATCH
                        phase_name = "WATCH"

                processing_hint = processing_hint or worker.busy

            elif mode == Mode.RESULT and last_event is not None:
                phase_name = "RESULT"
                if last_event.call == ev.EventCall.GOAL:
                    ball_call, banner, color = "goal", "GOAL", plane.COL_CALL_GREEN
                elif last_event.call == ev.EventCall.WIDE:
                    ball_call, banner, color = "wide", "WIDE", plane.COL_CALL_RED
                else:
                    ball_call, banner, color = "none", last_event.banner, ui.WARN

            elif mode == Mode.REPLAY and last_event is not None:
                phase_name = "REPLAY"
                if last_event.call == ev.EventCall.GOAL:
                    ball_call, banner, color = "goal", "GOAL", plane.COL_CALL_GREEN
                elif last_event.call == ev.EventCall.WIDE:
                    ball_call, banner, color = "wide", "WIDE", plane.COL_CALL_RED
                else:
                    ball_call, banner, color = ring_call, last_event.banner, ui.WARN
                if last_event.dets and replay_idx < len(last_event.dets):
                    fd = last_event.dets[replay_idx]
                    _paint_det(disp_l, fd.det_l)
                    _paint_det(disp_r, fd.det_r)

            if mode not in (Mode.ALIGN, Mode.HELP, Mode.REPLAY):
                plane.draw_camera_hud(disp_l, "L", rotate_deg, show_north=False)
                plane.draw_camera_hud(disp_r, "R", rotate_deg, show_north=False)

            combo, panel_split_x = plane.side_by_side_full(disp_l, disp_r)
            if banner and mode in (Mode.RESULT, Mode.REPLAY):
                plane.draw_flash_border(combo, color, now, False)

            event_label = ""
            if last_event is not None:
                event_label = last_event.call.value

            play_phase_ui = phase_name if mode == Mode.PLAY else mode.name
            primary, key_chips, dock_accent = ui.dock_for_mode(
                mode.name if mode != Mode.PLAY else "PLAY",
                aligned=aligned,
                far_l=len(clicks.far_l),
                far_r=len(clicks.far_r),
                ball_status=ev.phase_label(play_phase) if mode == Mode.PLAY else "",
                ae_on=ae_enabled,
                replay_idx=replay_idx,
                replay_n=len(last_event.frames_l) if last_event else 0,
                event=event_label,
                snap_l=snap_l is not None,
                snap_r=snap_r is not None,
                play_phase=play_phase_ui if mode == Mode.PLAY else "WATCH",
                rec_frames=len(record.frames_l),
                processing=processing_hint and mode == Mode.PLAY,
            )

            checklist = None
            if show_help or mode == Mode.HELP:
                checklist = [
                    (f"Cameras L={cam_left} R={cam_right}", True),
                    ("Sky auto-exposure", ae_enabled and ae_l is not None),
                    (f"Model {Path(model_path).name}", True),
                    ("Watch → Check → Rec → Decide", True),
                    ("Plane overlay snapped (both cams)", aligned),
                    (f"Saved {plane.PLANE_PATH.name}", plane.PLANE_PATH.exists()),
                ]

            top_mode = phase_name if mode == Mode.PLAY else mode.name
            packed, pair_y0, pair_h = ui.compose_chrome(
                combo,
                top_mode,
                fps_ema,
                primary,
                key_chips,
                dock_accent if mode != Mode.PLAY else (
                    color if banner else (ui.BAD if play_phase == ev.PlayPhase.RECORD else ui.PLAY)
                ),
                align_progress=(
                    len(clicks.far_l), len(clicks.far_r),
                    snap_l is not None, snap_r is not None,
                ),
                call_banner=(ball_call, banner, color) if banner else None,
                help_checklist=checklist,
                help_aligned=aligned,
                subtitle="event" if mode == Mode.PLAY else "",
                rec_frames=rec_frames_ui,
                processing=processing_hint and mode == Mode.PLAY,
                processing_busy=True,
                now=now,
            )

            win = window_client_size() or (1400, 900)
            canvas, x0, y0, nw, nh = plane.letterbox(packed, win[0], win[1])
            layout.update({
                "x0": x0, "y0": y0, "nw": nw, "nh": nh,
                "src_w": packed.shape[1], "src_h": packed.shape[0],
                "split_x": panel_split_x, "bar_h": 0,
                "pair_h": pair_h, "pair_y0": pair_y0,
            })
            cv2.imshow(WINDOW, canvas)

            if mouse["clicked"]:
                mouse["clicked"] = False
                if mode == Mode.ALIGN and not show_help and not calib.done:
                    hit = _click_to_panel(mouse["x"], mouse["y"], layout, view_l, view_r)
                    if hit is not None:
                        side, xy = hit
                        if side != calib.side:
                            want = "LEFT" if calib.side == "L" else "RIGHT"
                            _flash(f"Use the {want} camera for this step")
                        else:
                            n = clicks.add(side, xy)
                            _flash(f"{side} {calib.point} marked", 1.2)
                            if n >= 2:
                                snap_l, snap_r, _ = _try_snap(
                                    side, clicks, P1, P2, baseline, extend_up, snap_l, snap_r,
                                )
                                if side == "L" and snap_l is not None and snap_r is None:
                                    _flash("Left locked — now the RIGHT camera", 2.0)
                                if snap_l is not None and snap_r is not None and not just_locked:
                                    just_locked = True
                                    plane.save_plane(
                                        baseline, behind, abs(h_left), v_angle, extend_up,
                                        focal_px, img_w, img_h, clicks, rotate_deg,
                                        h_left=h_left, h_right=h_right,
                                        v_left=v_angle, v_right=v_angle,
                                        snap_l=snap_l, snap_r=snap_r,
                                        left_index=cam_left, right_index=cam_right,
                                    )
                                    _flash("Saved — press Enter to Play", 3.0)
                                    print("  Both cams locked + auto-saved — press Enter for PLAY")

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (ord("h"), ord("H")):
                if mode == Mode.HELP or show_help:
                    show_help = False
                    if aligned and return_mode == Mode.PLAY:
                        enter_watch()
                    else:
                        mode = Mode.ALIGN
                    print(f"  → {mode.name}")
                else:
                    return_mode = Mode.PLAY if mode in (Mode.PLAY, Mode.RESULT, Mode.REPLAY) else mode
                    show_help = True
                    mode = Mode.HELP
                    print("  → HELP")
                continue

            if mode == Mode.REPLAY and key in (ord("a"), ord("A"), 81, 2):
                replay_auto = False
                step = max(1, int(round(max(fps_ema, 12.0) * 0.2)))
                replay_idx = max(0, replay_idx - step)
            elif mode == Mode.REPLAY and key in (ord("d"), ord("D"), 83, 3):
                replay_auto = False
                step = max(1, int(round(max(fps_ema, 12.0) * 0.2)))
                n = len(last_event.frames_l) if last_event else 1
                replay_idx = min(n - 1, replay_idx + step)
            elif key in (ord("a"), ord("A")) and mode not in (Mode.HELP, Mode.REPLAY):
                show_help = False
                mode = Mode.ALIGN
                print("  → ALIGN")
            elif key in (13, ord("p"), ord("P")):
                if mode == Mode.HELP:
                    show_help = False
                    if aligned:
                        enter_watch()
                    else:
                        mode = Mode.ALIGN
                    print(f"  → {mode.name}")
                elif mode == Mode.ALIGN and not aligned:
                    print("  Lock BOTH cameras first (or L load plane.json)")
                elif mode in (Mode.RESULT, Mode.REPLAY, Mode.ALIGN, Mode.PLAY):
                    show_help = False
                    enter_watch()
                    print("  → WATCH")
            elif key in (ord("i"), ord("I"), ord(" ")) and mode != Mode.HELP:
                if mode == Mode.REPLAY and key == ord(" "):
                    replay_auto = not replay_auto
                    replay_last_advance = time.time()
                    _flash("Replay " + ("play" if replay_auto else "pause"), 1.0)
                elif mode == Mode.REPLAY:
                    mode = Mode.RESULT if last_event else Mode.PLAY
                    if mode == Mode.PLAY:
                        enter_watch()
                    print(f"  → {mode.name}")
                elif last_event is not None and last_event.frames_l:
                    mode = Mode.REPLAY
                    replay_idx = 0
                    replay_auto = True
                    replay_last_advance = time.time()
                    print(f"  → EVENT REPLAY  ({len(last_event.frames_l)} frames)")
                else:
                    _flash("No event to replay yet")
            elif key in (ord("e"), ord("E")):
                ae_enabled = not ae_enabled
                print(f"  Auto-exposure {'ON' if ae_enabled else 'OFF'}")
            elif key in (ord("z"), ord("Z"), 8) and mode == Mode.ALIGN:
                undone = clicks.undo_far()
                if undone == "L":
                    snap_l = None
                    just_locked = False
                elif undone == "R":
                    snap_r = None
                    just_locked = False
                _flash(f"Undid {undone} click" if undone else "Nothing to undo", 1.5)
            elif key in (ord("c"), ord("C")) and mode == Mode.ALIGN:
                clicks.clear()
                snap_l = snap_r = None
                just_locked = False
                _flash("Calibration restarted", 1.5)
            elif key in (ord("k"), ord("K")) and mode == Mode.ALIGN:
                if len(clicks.far_l) >= 2:
                    snap_l, snap_r, _ = _try_snap(
                        "L", clicks, P1, P2, baseline, extend_up, snap_l, snap_r,
                    )
                if len(clicks.far_r) >= 2:
                    snap_l, snap_r, _ = _try_snap(
                        "R", clicks, P1, P2, baseline, extend_up, snap_l, snap_r,
                    )
                if snap_l is not None and snap_r is not None:
                    just_locked = True
                    _flash("Re-snapped — press Enter to Play", 2.0)
            elif key in (ord("o"), ord("O")):
                rotate_deg = {90: 270, 270: 0, 0: 90}.get(rotate_deg, 90)
                clicks.clear()
                snap_l = snap_r = None
                just_locked = False
                motion_l.reset()
                motion_r.reset()
                track_l.reset()
                track_r.reset()
                show_help = False
                mode = Mode.ALIGN
                print(f"  {plane.rotate_label(rotate_deg)} → ALIGN")
            elif key in (ord("r"), ord("R")) and mode == Mode.ALIGN:
                h_left = float(cfg.H_ANGLE_DEG)
                h_right = -float(cfg.H_ANGLE_DEG)
                v_angle = float(cfg.V_ANGLE_DEG)
                snap_l = snap_r = None
                clicks.clear()
                just_locked = False
                _flash("Angles reset", 1.5)
            elif key in (ord("s"), ord("S")):
                plane.save_plane(
                    baseline, behind, abs(h_left), v_angle, extend_up,
                    focal_px, img_w, img_h, clicks, rotate_deg,
                    h_left=h_left, h_right=h_right,
                    v_left=v_angle, v_right=v_angle,
                    snap_l=snap_l, snap_r=snap_r,
                    left_index=cam_left, right_index=cam_right,
                )
            elif key in (ord("l"), ord("L")):
                data = plane.load_plane()
                if data is None:
                    print("  No plane.json")
                else:
                    h_left = float(data.get("h_left_deg", data.get("h_angle_deg", h_left)))
                    h_right = float(data.get("h_right_deg", -abs(h_left)))
                    v_angle = float(data.get("v_angle_deg", v_angle))
                    extend_up = float(data.get("extend_up_m", extend_up))
                    behind = float(data.get("cam_behind_post_m", behind))
                    xyz_l, xyz_r = cfg.camera_positions(baseline, behind)
                    pos_l = np.array(xyz_l)
                    pos_r = np.array(xyz_r)
                    rd = int(data.get("rotate_deg", rotate_deg))
                    if rd in (0, 90, 270):
                        rotate_deg = rd
                    clicks.load_dict(data.get("clicks", {}))
                    sl = data.get("overlay_snap_left")
                    sr = data.get("overlay_snap_right")
                    snap_l = None if sl is None else np.array(sl, dtype=np.float64)
                    snap_r = None if sr is None else np.array(sr, dtype=np.float64)
                    print(f"  Loaded {plane.PLANE_PATH.name}")

    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    finally:
        worker.shutdown()
        if cap_l is not None:
            cap_l.release()
        if cap_r is not None:
            cap_r.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
