"""
Laptop “from Pi” mode — receive clips the Pi recorded, YOLO + decide + replay.

  # Same shared folder on both machines (default: exports/stereo/pi_events)
  Pi:     python -m hawkeye.edge
  Laptop: python hawkeye.py --from-pi

  # Custom shared path (Ethernet mount):
  Pi:     python -m hawkeye.edge --out /mnt/share/pi_events
  Laptop: python hawkeye.py --from-pi /mnt/share/pi_events
"""

from __future__ import annotations

import time
from enum import Enum, auto
from pathlib import Path

import cv2
import numpy as np

from hawkeye import event_package as pkg
from hawkeye import event_pipeline as ev
from hawkeye import stereo_config as cfg
from hawkeye import stereo_plane_calib as plane
from hawkeye import ui
from hawkeye.app_common import (
    WINDOW,
    Mode,
    click_to_panel,
    nudge_click_pts,
    pin_from_clicks,
    print_mode_banner,
    try_snap,
    window_client_size,
)
from hawkeye.settings import AppSettings, goal_label
from hawkeye.stereo_calibrate import make_proj_matrix


class FromPiPhase(Enum):
    WAIT = auto()
    ALIGN_EVENT = auto()
    PROCESS = auto()
    RESULT = auto()
    REPLAY = auto()


def run_from_pi(
    *,
    events_dir: Path,
    settings: AppSettings,
    baseline: float,
    behind: float,
    gaa_mode: bool,
    goal_txt: str,
    h_angle: float,
    v_angle: float,
    extend_up: float,
    rotate_deg: int,
    yolo_imgsz: int,
    model_path: str,
    conf: float,
    no_help: bool,
) -> int:
    events_dir = pkg.ensure_events_dir(events_dir)
    goal_txt = goal_txt or goal_label(gaa_mode, baseline, behind)

    clicks = plane.ClickState()
    clicks.mode = "far"
    snap_l: np.ndarray | None = None
    snap_r: np.ndarray | None = None
    h_left = float(h_angle)
    h_right = -abs(h_left)
    v_ang = float(v_angle)

    model = None
    ball_classes = None

    def ensure_model():
        nonlocal model, ball_classes
        if model is None:
            model, ball_classes = plane.load_ball_model(model_path)
        return model, ball_classes

    data = plane.load_plane()
    if data is not None:
        h_left = float(data.get("h_left_deg", data.get("h_angle_deg", h_left)))
        h_right = float(data.get("h_right_deg", -abs(h_left)))
        v_ang = float(data.get("v_angle_deg", v_ang))
        extend_up = float(data.get("extend_up_m", extend_up))
        rd = int(data.get("rotate_deg", rotate_deg))
        if rd in (0, 90, 270):
            rotate_deg = rd
        clicks.load_dict(data.get("clicks", {}))
        sl = data.get("overlay_snap_left")
        sr = data.get("overlay_snap_right")
        snap_l = None if sl is None else np.array(sl, dtype=np.float64)
        snap_r = None if sr is None else np.array(sr, dtype=np.float64)

    aligned = snap_l is not None and snap_r is not None
    # Always idle-wait until an event arrives (Align opens on that clip if needed)
    mode = Mode.START if not no_help else Mode.PLAY
    phase = FromPiPhase.WAIT
    show_help = False
    started = no_help
    event_rotate = rotate_deg

    last_event: ev.EventResult | None = None
    current_pkg: pkg.EventPackage | None = None
    result_until = 0.0
    replay_idx = 0
    replay_auto = True
    replay_last_advance = 0.0
    toast = ""
    toast_until = 0.0
    fps_ema = 30.0
    t_prev = time.time()
    processing = False

    # Geometry placeholders until we know frame size from an event / plane.json
    img_w = int(data.get("image_width", 480)) if data else 480
    img_h = int(data.get("image_height", 640)) if data else 640
    focal_px, _ = cfg.get_focal_px(img_w)
    focal_r = focal_px

    xyz_l, xyz_r = cfg.camera_positions(baseline, behind)
    pos_l = np.array(xyz_l)
    pos_r = np.array(xyz_r)
    # Overlay uses behind=0 (same as live Align)
    xyz_ol, xyz_or = cfg.camera_positions(baseline, 0.0)
    pos_ol = np.array(xyz_ol)
    pos_or = np.array(xyz_or)

    def build_projs(w: int, h: int, wr: int, hr: int):
        fx, _ = cfg.get_focal_px(w)
        fr, _ = cfg.get_focal_px(wr)
        return (
            make_proj_matrix(pos_l, h_left, v_ang, fx, w, h),
            make_proj_matrix(pos_r, h_right, v_ang, fr, wr, hr),
            make_proj_matrix(pos_ol, h_left, v_ang, fx, w, h),
            make_proj_matrix(pos_or, h_right, v_ang, fr, wr, hr),
            fx,
            fr,
        )

    P1, P2, Po1, Po2, focal_px, focal_r = build_projs(img_w, img_h, img_w, img_h)

    # Align-on-event video caps
    align_cap_l = align_cap_r = None
    align_n = 0
    view_l = view_r = None

    mouse = {
        "x": 0, "y": 0, "down": False, "released": False,
        "dragging": False, "dragged": False,
        "last_x": 0, "last_y": 0, "down_x": 0, "down_y": 0,
    }
    layout = {
        "x0": 0, "y0": 0, "nw": 1, "nh": 1,
        "src_w": 1, "src_h": 1, "split_x": 0, "bar_h": 0, "pair_h": 1,
    }

    def on_mouse(event, x, y, flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["x"] = mouse["last_x"] = mouse["down_x"] = x
            mouse["y"] = mouse["last_y"] = mouse["down_y"] = y
            mouse["down"] = True
            mouse["dragging"] = mouse["dragged"] = False
        elif event == cv2.EVENT_MOUSEMOVE and mouse["down"]:
            mouse["x"], mouse["y"] = x, y
            if abs(x - mouse["down_x"]) + abs(y - mouse["down_y"]) >= 4:
                mouse["dragging"] = mouse["dragged"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            mouse["x"], mouse["y"] = x, y
            mouse["down"] = False
            mouse["released"] = True
            mouse["dragging"] = False

    def _flash(msg: str, hold: float = 1.5) -> None:
        nonlocal toast, toast_until
        toast, toast_until = msg, time.time() + hold

    def close_align_caps() -> None:
        nonlocal align_cap_l, align_cap_r, align_n
        if align_cap_l is not None:
            align_cap_l.release()
        if align_cap_r is not None:
            align_cap_r.release()
        align_cap_l = align_cap_r = None
        align_n = 0

    def open_align_from_pkg(package: pkg.EventPackage) -> bool:
        nonlocal align_cap_l, align_cap_r, align_n
        nonlocal img_w, img_h, P1, P2, Po1, Po2, focal_px, focal_r
        nonlocal event_rotate, snap_l, snap_r, aligned, clicks
        close_align_caps()
        event_rotate = int(package.meta.get("rotate_deg", rotate_deg))
        if event_rotate not in (0, 90, 270):
            event_rotate = rotate_deg
        align_cap_l = plane.open_video(package.left)
        align_cap_r = plane.open_video(package.right)
        align_n = min(plane.video_frame_count(align_cap_l), plane.video_frame_count(align_cap_r))
        plane.seek_videos(align_cap_l, align_cap_r, 0, align_n)
        ok_l, fr_l = plane.read_cam(align_cap_l)
        ok_r, fr_r = plane.read_cam(align_cap_r)
        if not ok_l or fr_l is None or not ok_r or fr_r is None:
            close_align_caps()
            return False
        vl = plane.orient_frame(fr_l, event_rotate)
        vr = plane.orient_frame(fr_r, event_rotate)
        img_w, img_h = vl.shape[1], vl.shape[0]
        wr, hr = vr.shape[1], vr.shape[0]
        # Saved snaps are resolution-specific — force re-Align if size changed
        saved_w = int(data.get("image_width", img_w)) if data else img_w
        saved_h = int(data.get("image_height", img_h)) if data else img_h
        if snap_l is not None and (saved_w != img_w or saved_h != img_h):
            print("  Event resolution ≠ plane.json — re-Align required")
            snap_l = snap_r = None
            clicks.clear()
            aligned = False
        P1, P2, Po1, Po2, focal_px, focal_r = build_projs(img_w, img_h, wr, hr)
        plane.seek_videos(align_cap_l, align_cap_r, 0, align_n)
        return True

    def process_package(package: pkg.EventPackage) -> ev.EventResult:
        nonlocal img_w, img_h, P1, P2, Po1, Po2, focal_px, focal_r, event_rotate
        ensure_model()
        event_rotate = int(package.meta.get("rotate_deg", rotate_deg))
        if event_rotate not in (0, 90, 270):
            event_rotate = rotate_deg
        cap_l = cv2.VideoCapture(str(package.left))
        cap_r = cv2.VideoCapture(str(package.right))
        ok_l, fr_l = cap_l.read()
        ok_r, fr_r = cap_r.read()
        cap_l.release()
        cap_r.release()
        if ok_l and fr_l is not None and ok_r and fr_r is not None:
            vl = plane.orient_frame(fr_l, event_rotate)
            vr = plane.orient_frame(fr_r, event_rotate)
            img_w, img_h = vl.shape[1], vl.shape[0]
            wr, hr = vr.shape[1], vr.shape[0]
            P1, P2, Po1, Po2, focal_px, focal_r = build_projs(img_w, img_h, wr, hr)
        return ev.decide_from_video_files(
            package.left,
            package.right,
            model=model,
            ball_classes=ball_classes,
            P1=P1,
            P2=P2,
            pos_l=pos_l,
            pos_r=pos_r,
            baseline=baseline,
            imgsz=yolo_imgsz,
            conf=conf,
            yolo_stride=1,
            rotate_deg=event_rotate,
        )

    def enter_result(result: ev.EventResult) -> None:
        nonlocal mode, phase, result_until, last_event
        nonlocal replay_idx, replay_auto, replay_last_advance
        last_event = result
        hold = {
            ev.EventCall.GOAL: settings.hold_goal_s,
            ev.EventCall.WIDE: settings.hold_wide_s,
            ev.EventCall.POST: settings.hold_post_s,
            ev.EventCall.NO_CROSS: settings.hold_no_cross_s,
            ev.EventCall.SHORT: settings.hold_short_s,
        }.get(result.call, settings.hold_no_3d_s)
        # Auto-replay goals/wide/post briefly via REPLAY first
        if result.call in (ev.EventCall.GOAL, ev.EventCall.WIDE, ev.EventCall.POST) and result.frames_l:
            mode = Mode.REPLAY
            phase = FromPiPhase.REPLAY
            replay_idx = 0
            replay_auto = True
            replay_last_advance = time.time()
            result_until = 0.0
        else:
            mode = Mode.RESULT
            phase = FromPiPhase.RESULT
            result_until = time.time() + hold

    def enter_wait() -> None:
        nonlocal mode, phase, processing, current_pkg
        mode = Mode.PLAY
        phase = FromPiPhase.WAIT
        processing = False
        current_pkg = None
        close_align_caps()

    print_mode_banner("FROM PI (laptop)", str(events_dir))
    print(
        f"  Goal      {goal_txt}\n"
        f"  Plane     {'ready' if aligned else 'Align on first clip from Pi'}\n"
        f"  Pi runs:  python -m hawkeye.edge --out {events_dir}\n"
        f"  Stuck?    Delete CLAIMED/FAILED inside an event folder to retry\n"
    )
    if Path(model_path).exists():
        print(f"  Preloading {Path(model_path).name}…")
        ensure_model()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, int(settings.window_width), int(settings.window_height))
    cv2.setMouseCallback(WINDOW, on_mouse)

    try:
        while True:
            now = time.time()
            dt = max(1e-3, now - t_prev)
            t_prev = now
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            # Start splash
            if mode == Mode.START and not started:
                win = window_client_size() or (1400, 900)
                splash = ui.draw_start_screen(
                    win[0], win[1],
                    ui.StartInfo(
                        source_l="from Pi",
                        source_r=str(events_dir.name),
                        model_name=Path(model_path).name,
                        plane_ready=aligned,
                        video_mode=True,
                        ae_on=False,
                        imgsz=yolo_imgsz,
                        goal_txt=goal_txt,
                        mode_label="From Pi",
                        hint=(
                            "Enter waits for clips from the Pi  ·  Q quit"
                            if aligned
                            else "Enter waits for Pi  ·  first clip opens Align  ·  Q quit"
                        ),
                    ),
                    now,
                )
                cv2.imshow(WINDOW, splash)
                key = cv2.waitKey(16) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (13, ord(" "), ord("p"), ord("P")):
                    started = True
                    enter_wait() if aligned else None
                    if not aligned:
                        mode = Mode.PLAY
                        phase = FromPiPhase.WAIT
                        _flash("Waiting for a clip from the Pi", 2.5)
                    print("  → waiting for Pi")
                continue

            # Poll shared folder while waiting
            if phase == FromPiPhase.WAIT and not processing:
                nxt = pkg.poll_next(events_dir)
                if nxt is not None:
                    current_pkg = nxt
                    print(f"  Claimed {nxt.event_id}")
                    if open_align_from_pkg(nxt):
                        if not aligned:
                            mode = Mode.ALIGN
                            phase = FromPiPhase.ALIGN_EVENT
                            _flash("Align posts — BOT→TOP on the bright camera", 3.0)
                            print("  → ALIGN on clip")
                        else:
                            close_align_caps()
                            phase = FromPiPhase.PROCESS
                            processing = True
                    else:
                        pkg.mark_failed(nxt.path, "could not open videos")
                        _flash(f"Bad video — see {nxt.path.name}/FAILED", 3.0)
                        current_pkg = None

            # Process claimed package
            if phase == FromPiPhase.PROCESS and current_pkg is not None and processing:
                _flash(f"Processing {current_pkg.event_id}…", 2.0)
                blank = np.zeros((720, 1280, 3), dtype=np.uint8)
                blank[:] = ui.BG
                ui._text(blank, "Processing clip from Pi…", (40, 360), 0.9, ui.TEXT, 2)
                cv2.imshow(WINDOW, blank)
                cv2.waitKey(1)
                try:
                    result = process_package(current_pkg)
                    pkg.mark_done(
                        current_pkg.path,
                        call=result.call.value,
                        message=result.message,
                    )
                    print(
                        f"  → {result.banner}  ({result.message})  "
                        f"[{current_pkg.event_id}]"
                    )
                    enter_result(result)
                except Exception as exc:  # noqa: BLE001
                    pkg.mark_failed(current_pkg.path, str(exc))
                    print(f"  ERROR {current_pkg.event_id}: {exc}")
                    _flash(f"Failed — see {current_pkg.event_id}/FAILED", 3.0)
                    enter_wait()
                processing = False
                continue

            # Frames for display
            distance_xyz = None
            distance_side = ""
            banner = ""
            color = ui.MUTED
            ball_call = "none"
            disp_l = disp_r = None

            if phase == FromPiPhase.ALIGN_EVENT and align_cap_l is not None:
                ok_l, fr_l = plane.read_cam(align_cap_l)
                ok_r, fr_r = plane.read_cam(align_cap_r)
                if not ok_l or fr_l is None or not ok_r or fr_r is None:
                    plane.seek_videos(align_cap_l, align_cap_r, 0, align_n)
                    ok_l, fr_l = plane.read_cam(align_cap_l)
                    ok_r, fr_r = plane.read_cam(align_cap_r)
                if ok_l and fr_l is not None and ok_r and fr_r is not None:
                    view_l = plane.orient_frame(fr_l, event_rotate)
                    view_r = plane.orient_frame(fr_r, event_rotate)
                    disp_l, disp_r = view_l.copy(), view_r.copy()
                    half = baseline / 2.0
                    if snap_l is not None:
                        pin_l, pin_xl = pin_from_clicks(
                            Po1, clicks.far_l, baseline, extend_up, +half,
                        ) if len(clicks.far_l) >= 2 else (None, None)
                        ov = plane.build_plane_overlay(
                            disp_l.shape[:2], Po1, baseline, extend_up,
                            pos_ol, pos_or, "L", affine=snap_l, posts_only=True,
                            pin_uv=pin_l, pin_post_x=pin_xl,
                        )
                        plane.stamp_plane_overlay(disp_l, ov)
                    if snap_r is not None:
                        pin_r, pin_xr = pin_from_clicks(
                            Po2, clicks.far_r, baseline, extend_up, -half,
                        ) if len(clicks.far_r) >= 2 else (None, None)
                        ov = plane.build_plane_overlay(
                            disp_r.shape[:2], Po2, baseline, extend_up,
                            pos_ol, pos_or, "R", affine=snap_r, posts_only=True,
                            pin_uv=pin_r, pin_post_x=pin_xr,
                        )
                        plane.stamp_plane_overlay(disp_r, ov)
                    calib = ui.get_calib_step(
                        len(clicks.far_l), len(clicks.far_r),
                        snap_l is not None, snap_r is not None,
                    )
                    clicks.draw_on(disp_l, disp_r)
                    ui.draw_calib_coach(
                        disp_l, disp_r, calib, now,
                        toast if now < toast_until else "",
                    )
                    aligned = snap_l is not None and snap_r is not None

            elif phase == FromPiPhase.REPLAY and last_event and last_event.frames_l:
                n = len(last_event.frames_l)
                replay_idx = int(np.clip(replay_idx, 0, n - 1))
                disp_l = last_event.frames_l[replay_idx].copy()
                disp_r = last_event.frames_r[replay_idx].copy()
                if last_event.frame_xyz and replay_idx < len(last_event.frame_xyz):
                    distance_xyz = last_event.frame_xyz[replay_idx]
                    if distance_xyz:
                        distance_side = plane.plane_side_label(distance_xyz[2])
                if last_event.call == ev.EventCall.GOAL:
                    ball_call, banner, color = "goal", "GOAL", plane.COL_CALL_GREEN
                elif last_event.call == ev.EventCall.WIDE:
                    ball_call, banner, color = "wide", "WIDE", plane.COL_CALL_RED
                elif last_event.call == ev.EventCall.POST:
                    ball_call, banner, color = "post", "ON POST", plane.COL_CALL_BLUE
                if replay_auto and now - replay_last_advance > 1.0 / 25.0:
                    replay_idx += 1
                    replay_last_advance = now
                    if replay_idx >= n:
                        mode = Mode.RESULT
                        phase = FromPiPhase.RESULT
                        result_until = now + {
                            ev.EventCall.GOAL: settings.hold_goal_s,
                            ev.EventCall.WIDE: settings.hold_wide_s,
                            ev.EventCall.POST: settings.hold_post_s,
                        }.get(last_event.call, 1.6)

            elif phase == FromPiPhase.RESULT and last_event is not None:
                if last_event.frames_l:
                    disp_l = last_event.frames_l[-1].copy()
                    disp_r = last_event.frames_r[-1].copy()
                if last_event.call == ev.EventCall.GOAL:
                    ball_call, banner, color = "goal", "GOAL", plane.COL_CALL_GREEN
                elif last_event.call == ev.EventCall.WIDE:
                    ball_call, banner, color = "wide", "WIDE", plane.COL_CALL_RED
                elif last_event.call == ev.EventCall.POST:
                    ball_call, banner, color = "post", "ON POST", plane.COL_CALL_BLUE
                else:
                    ball_call, banner, color = "none", last_event.banner, ui.WARN
                if last_event.crossing_xyz:
                    distance_xyz = last_event.crossing_xyz
                    distance_side = "crossing"
                if result_until > 0 and now >= result_until:
                    enter_wait()
                    _flash("Waiting for Pi", 1.0)
                    continue

            else:
                # WAIT idle canvas
                win = window_client_size() or (1400, 900)
                idle = np.zeros((max(640, win[1] - 140), max(960, win[0]), 3), dtype=np.uint8)
                idle[:] = ui.BG
                msg = "Waiting for clips from the Pi…"
                sub = str(events_dir)
                hint = "Posts aligned — ready" if aligned else "First clip will open Align"
                tw, _ = ui._text_size(msg, 0.85, 2)
                ui._text(idle, msg, ((idle.shape[1] - tw) // 2, idle.shape[0] // 2 - 20), 0.85, ui.TEXT, 2)
                tw, _ = ui._text_size(sub, 0.42, 1)
                ui._text(idle, sub, ((idle.shape[1] - tw) // 2, idle.shape[0] // 2 + 20), 0.42, ui.MUTED, 1)
                tw, _ = ui._text_size(hint, 0.40, 1)
                ui._text(idle, hint, ((idle.shape[1] - tw) // 2, idle.shape[0] // 2 + 48), 0.40, ui.ACCENT, 1)
                live_toast = toast if now < toast_until else ""
                if live_toast:
                    ui.draw_toast(idle, live_toast)
                # Fake pair for chrome
                half = idle.shape[1] // 2
                disp_l, disp_r = idle[:, :half].copy(), idle[:, half:].copy()

            if disp_l is None or disp_r is None:
                cv2.waitKey(16)
                continue

            # Toasts on result/replay panels too
            if mode in (Mode.RESULT, Mode.REPLAY) and now < toast_until and toast:
                ui.draw_toast(disp_l, toast)
                ui.draw_toast(disp_r, toast)

            combo, panel_split_x = plane.side_by_side_full(disp_l, disp_r)
            if banner and mode in (Mode.RESULT, Mode.REPLAY):
                plane.draw_flash_border(combo, color, now, False)

            primary, keys, accent = ui.dock_for_mode(
                mode.name if mode != Mode.PLAY else "PLAY",
                aligned=aligned,
                far_l=len(clicks.far_l),
                far_r=len(clicks.far_r),
                ball_status="FROM PI",
                ae_on=False,
                replay_idx=replay_idx,
                replay_n=len(last_event.frames_l) if last_event else 0,
                event=(last_event.banner if last_event else ""),
                snap_l=snap_l is not None,
                snap_r=snap_r is not None,
                play_phase="WATCH" if phase == FromPiPhase.WAIT else mode.name,
                result_eta=f"{max(0.0, result_until - now):.1f}s" if result_until > now else "",
                processing=processing,
            )
            if phase == FromPiPhase.WAIT:
                primary = f"From Pi  ·  waiting for clips  ·  {events_dir.name}"
                keys = ["Auto process", "I last replay", "A re-align next", "Q quit"]
                accent = ui.PLAY
            elif mode == Mode.ALIGN:
                if aligned:
                    primary = "Posts locked — drag to fine-tune, then Enter"
                    keys = ["Drag nudge", "Z undo", "Enter process", "Q quit"]
                    accent = ui.PLAY
                else:
                    primary = "Mark far post BOT→TOP on the bright camera"
                    keys = ["Click mark", "Z undo", "C restart", "Q quit"]
                    accent = ui.ACCENT
            elif mode == Mode.RESULT:
                primary = f"{(last_event.banner if last_event else '—')}  ·  back to waiting soon"
                keys = ["Enter wait", "I replay", "Q quit"]
                accent = accent or ui.WARN
            elif mode == Mode.REPLAY:
                primary = f"Replay  {replay_idx + 1}/{max(len(last_event.frames_l) if last_event else 1, 1)}"
                keys = ["Space pause", "Enter wait", "Q quit"]
                accent = ui.REPLAY

            hud = ui.HudInfo(
                mode_name="FROM PI" if mode == Mode.PLAY else mode.name,
                fps=fps_ema,
                source_l="from Pi",
                source_r=events_dir.name,
                phase=phase.name,
                imgsz=yolo_imgsz,
                ae_on=False,
                aligned=aligned,
                video_mode=True,
                frame_note=current_pkg.event_id if current_pkg else "",
                buffer_scale=1.0,
                extra_chips=[goal_txt],
            )
            packed, pair_y0, pair_h = ui.compose_chrome(
                combo, hud, primary, keys, accent,
                align_progress=(
                    len(clicks.far_l), len(clicks.far_r),
                    snap_l is not None, snap_r is not None,
                ) if mode == Mode.ALIGN else None,
                call_banner=(ball_call, banner, color) if banner else None,
                now=now,
                distance_xyz=distance_xyz,
                distance_pos_l=pos_l if distance_xyz else None,
                distance_pos_r=pos_r if distance_xyz else None,
                distance_side=distance_side,
                processing=processing,
            )
            win = window_client_size() or (1400, 900)
            canvas, x0, y0, nw, nh = plane.letterbox(packed, win[0], win[1])
            layout.update({
                "x0": x0, "y0": y0, "nw": nw, "nh": nh,
                "src_w": packed.shape[1], "src_h": packed.shape[0],
                "split_x": panel_split_x,
                "pair_h": pair_h, "pair_y0": pair_y0, "bar_h": pair_y0,
            })
            cv2.imshow(WINDOW, canvas)

            # Align mouse (same mapping as local live)
            if mode == Mode.ALIGN and view_l is not None and view_r is not None:
                if mouse["down"] and mouse["dragging"] and (snap_l is not None or snap_r is not None):
                    hit = click_to_panel(mouse["x"], mouse["y"], layout, view_l, view_r)
                    if hit is not None:
                        side, _ = hit
                        dx = mouse["x"] - mouse["last_x"]
                        dy = mouse["y"] - mouse["last_y"]
                        sx = layout["src_w"] / max(layout["nw"], 1)
                        sy = layout["pair_h"] / max(layout["nh"], 1)
                        idx, idy = dx * sx, dy * sy
                        if side == "L":
                            snap_l = plane.nudge_affine(snap_l, idx, idy)
                            clicks.far_l = nudge_click_pts(clicks.far_l, idx, idy)
                        else:
                            snap_r = plane.nudge_affine(snap_r, idx, idy)
                            clicks.far_r = nudge_click_pts(clicks.far_r, idx, idy)
                    mouse["last_x"], mouse["last_y"] = mouse["x"], mouse["y"]
                if mouse["released"]:
                    mouse["released"] = False
                    was_drag = mouse["dragged"]
                    mouse["dragged"] = False
                    if was_drag:
                        if aligned and current_pkg is not None:
                            plane.save_plane(
                                baseline, behind, abs(h_left), v_ang, extend_up,
                                focal_px, img_w, img_h, clicks, event_rotate,
                                h_left=h_left, h_right=h_right,
                                v_left=v_ang, v_right=v_ang,
                                snap_l=snap_l, snap_r=snap_r,
                            )
                    else:
                        hit = click_to_panel(mouse["x"], mouse["y"], layout, view_l, view_r)
                        if hit is not None:
                            side, xy = hit
                            if aligned:
                                if side == "L":
                                    clicks.far_l.clear()
                                    snap_l = None
                                else:
                                    clicks.far_r.clear()
                                    snap_r = None
                                aligned = False
                            calib_now = ui.get_calib_step(
                                len(clicks.far_l), len(clicks.far_r),
                                snap_l is not None, snap_r is not None,
                            )
                            if calib_now.done:
                                pass
                            elif calib_now.side and side != calib_now.side:
                                want = "LEFT" if calib_now.side == "L" else "RIGHT"
                                _flash(f"Use the {want} camera for this step")
                            else:
                                n = clicks.add(side, xy)
                                if n >= 2:
                                    snap_l, snap_r, _ = try_snap(
                                        side, clicks, Po1, Po2, baseline, extend_up,
                                        snap_l, snap_r,
                                    )
                                    aligned = snap_l is not None and snap_r is not None
                                    if aligned:
                                        plane.save_plane(
                                            baseline, behind, abs(h_left), v_ang, extend_up,
                                            focal_px, img_w, img_h, clicks, event_rotate,
                                            h_left=h_left, h_right=h_right,
                                            v_left=v_ang, v_right=v_ang,
                                            snap_l=snap_l, snap_r=snap_r,
                                        )
                                        _flash("Locked — drag to fine-tune, Enter to process", 3.0)
                                        print("  Align locked — Enter to process")

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (13, ord("p"), ord("P")):
                if mode == Mode.ALIGN and aligned and current_pkg is not None:
                    close_align_caps()
                    phase = FromPiPhase.PROCESS
                    processing = True
                    mode = Mode.PLAY
                    _flash("Processing clip…", 2.0)
                elif mode in (Mode.RESULT, Mode.REPLAY):
                    enter_wait()
            if key in (ord("z"), ord("Z"), 8) and mode == Mode.ALIGN:
                undone = clicks.undo_far()
                if undone == "L":
                    snap_l = None
                    aligned = False
                elif undone == "R":
                    snap_r = None
                    aligned = False
                _flash(f"Undid {undone}" if undone else "Nothing to undo", 1.2)
            if key in (ord("c"), ord("C")) and mode == Mode.ALIGN:
                clicks.clear()
                snap_l = snap_r = None
                aligned = False
                _flash("Calibration restarted", 1.2)
            if key in (ord("a"), ord("A")):
                # Next clip (or current wait) will force Align
                snap_l = snap_r = None
                clicks.clear()
                aligned = False
                _flash("Re-Align on the next Pi clip", 2.5)
                print("  Re-Align armed — waiting for next clip")
                if phase != FromPiPhase.ALIGN_EVENT:
                    enter_wait()
            if key in (ord("i"), ord("I"), ord(" ")) and last_event and last_event.frames_l:
                if mode == Mode.REPLAY and key == ord(" "):
                    replay_auto = not replay_auto
                else:
                    mode = Mode.REPLAY
                    phase = FromPiPhase.REPLAY
                    replay_idx = 0
                    replay_auto = True
                    replay_last_advance = now

    finally:
        if current_pkg is not None and not (current_pkg.path / pkg.DONE_NAME).is_file():
            if not (current_pkg.path / pkg.FAILED_NAME).is_file():
                pkg.mark_failed(current_pkg.path, "laptop quit before finish")
                print(f"  Released {current_pkg.event_id} (FAILED — retry later)")
        close_align_caps()
        cv2.destroyAllWindows()

    return 0
