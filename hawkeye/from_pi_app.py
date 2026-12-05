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

import threading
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
    open_main_window,
    pin_from_clicks,
    print_mode_banner,
    try_snap,
    window_client_size,
)
from hawkeye.settings import AppSettings, goal_label
from hawkeye.stereo_calibrate import make_proj_matrix

CALL_WINDOW = "Hawkeye Call"


class FromPiPhase(Enum):
    WAIT = auto()
    ALIGN_EVENT = auto()
    PROCESS = auto()
    RESULT = auto()
    REPLAY = auto()


def _call_style(result: ev.EventResult | None) -> tuple[str, str, tuple[int, int, int]]:
    """ball_call, raw banner, color — use ui.explain_call() for operator text."""
    if result is None:
        return "none", "", ui.MUTED
    if result.call == ev.EventCall.GOAL:
        return "goal", "GOAL", plane.COL_CALL_GREEN
    if result.call == ev.EventCall.WIDE:
        return "wide", "WIDE", plane.COL_CALL_RED
    if result.call == ev.EventCall.POST:
        return "post", "ON POST", plane.COL_CALL_BLUE
    if result.call == ev.EventCall.SHORT:
        return "none", result.banner or "TOO SHORT", ui.WARN
    banner = result.banner or "NO CROSS"
    return "none", banner, ui.WARN


def _explain(result: ev.EventResult | None) -> ui.CallCopy:
    if result is None:
        return ui.explain_call("")
    return ui.explain_call(
        result.banner,
        call_value=result.call.value,
        tech_note=result.message or "",
    )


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
    # Always idle-wait until an event arrives (Align opens on LIVE if needed — no D)
    mode = Mode.START if not no_help else Mode.PLAY
    phase = FromPiPhase.WAIT
    show_help = False
    started = no_help
    event_rotate = rotate_deg
    align_from_live = False  # True = Align on LIVE JPEGs (no clip / no D)

    last_event: ev.EventResult | None = None
    current_pkg: pkg.EventPackage | None = None
    result_until = 0.0
    popup_until = 0.0  # big Call decision card; clears when expired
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
        nonlocal align_cap_l, align_cap_r, align_n, align_from_live
        if align_cap_l is not None:
            align_cap_l.release()
        if align_cap_r is not None:
            align_cap_r.release()
        align_cap_l = align_cap_r = None
        align_n = 0
        align_from_live = False

    def close_call_window() -> None:
        nonlocal call_window_open, popup_until
        popup_until = 0.0
        if not call_window_open:
            return
        try:
            cv2.destroyWindow(CALL_WINDOW)
        except cv2.error:
            pass
        call_window_open = False

    def _apply_align_size(vl: np.ndarray, vr: np.ndarray) -> None:
        nonlocal img_w, img_h, P1, P2, Po1, Po2, focal_px, focal_r
        nonlocal snap_l, snap_r, aligned, clicks
        img_w, img_h = vl.shape[1], vl.shape[0]
        wr, hr = vr.shape[1], vr.shape[0]
        saved_w = int(data.get("image_width", img_w)) if data else img_w
        saved_h = int(data.get("image_height", img_h)) if data else img_h
        if snap_l is not None and (saved_w != img_w or saved_h != img_h):
            print("  Preview/event size != plane.json — re-Align required")
            snap_l = snap_r = None
            clicks.clear()
            aligned = False
        P1, P2, Po1, Po2, focal_px, focal_r = build_projs(img_w, img_h, wr, hr)

    def open_align_from_live() -> bool:
        """Align on LIVE dual preview — no Pi clip and no D required."""
        nonlocal align_from_live, mode, phase, view_l, view_r
        if preview_cache_l is None or preview_cache_r is None:
            return False
        close_align_caps()
        align_from_live = True
        view_l = preview_cache_l.copy()
        view_r = preview_cache_r.copy()
        _apply_align_size(view_l, view_r)
        mode = Mode.ALIGN
        phase = FromPiPhase.ALIGN_EVENT
        return True

    def open_align_from_pkg(package: pkg.EventPackage) -> bool:
        nonlocal align_cap_l, align_cap_r, align_n, align_from_live
        nonlocal event_rotate, view_l, view_r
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
        view_l, view_r = vl, vr
        _apply_align_size(vl, vr)
        plane.seek_videos(align_cap_l, align_cap_r, 0, align_n)
        align_from_live = False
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

    def _hold_for(result: ev.EventResult) -> float:
        return {
            ev.EventCall.GOAL: settings.hold_goal_s,
            ev.EventCall.WIDE: settings.hold_wide_s,
            ev.EventCall.POST: settings.hold_post_s,
            ev.EventCall.NO_CROSS: settings.hold_no_cross_s,
            ev.EventCall.SHORT: settings.hold_short_s,
        }.get(result.call, settings.hold_no_3d_s)

    def enter_result(result: ev.EventResult) -> None:
        nonlocal mode, phase, result_until, popup_until, last_event
        nonlocal replay_idx, replay_auto, replay_last_advance
        last_event = result
        hold = _hold_for(result)
        # Replay first (thin banner); big popup only on RESULT hold, then auto-close
        if result.frames_l:
            mode = Mode.REPLAY
            phase = FromPiPhase.REPLAY
            replay_idx = 0
            replay_auto = True
            replay_last_advance = time.time()
            result_until = 0.0
            popup_until = 0.0
            copy = _explain(result)
            print(
                f"  * DECISION  {copy.short}  - Call window replay  "
                f"({len(result.frames_l)} frames)  [{result.message}]"
            )
            _flash(f"{copy.short} - {copy.meaning}", 3.5)
        else:
            mode = Mode.RESULT
            phase = FromPiPhase.RESULT
            result_until = time.time() + hold
            popup_until = result_until
            copy = _explain(result)
            print(f"  * DECISION  {copy.short}  - {result.message}")
            _flash(f"{copy.short} - {copy.meaning}", 3.5)

    def enter_wait() -> None:
        nonlocal mode, phase, processing, current_pkg
        mode = Mode.PLAY
        phase = FromPiPhase.WAIT
        processing = False
        current_pkg = None
        close_align_caps()
        close_call_window()
        print("  -> LIVE watch  (waiting for next Pi clip)")

    # Last good preview (keeps UI stable if one JPEG read fails)
    preview_cache_l: np.ndarray | None = None
    preview_cache_r: np.ndarray | None = None
    preview_decode: dict = {}
    preview_ok = False
    preview_lost_logged = False
    preview_hz = 0.0
    preview_last_mt = 0.0
    # Detect starts OFF — LIVE only until D arms Pi motion + laptop YOLO
    detect_armed = False
    pkg.set_detect_armed(events_dir, False)
    last_poll_t = 0.0
    poll_every_s = 0.45
    # After Enter: show LIVE first; ignore backlog clips from earlier sessions
    accept_clips_after = 0.0
    live_grace_until = 0.0
    # Non-blocking YOLO job (main window stays on LIVE)
    process_outcome: dict = {"result": None, "error": None, "done": False, "started": False}
    process_t0 = 0.0
    call_window_open = False

    print_mode_banner("FROM PI (laptop)", str(events_dir))
    print(
        f"  Goal      {goal_txt}\n"
        f"  Plane     {'ready' if aligned else 'Align on LIVE feed (no D needed)'}\n"
        f"  Live      main window = LIVE dual feed (preview JPEGs from Pi)\n"
        f"  Detect    OFF until you press D  (writes DETECT_ON -> Pi motion/REC)\n"
        f"  Call      Hawkeye Call window for analyze / replay / decision (auto-closes)\n"
        f"  Keys      A align  ·  D detect  ·  I replay  ·  Q quit\n"
        f"  Pi runs:  python -m hawkeye.edge --out /mnt/share/pi_events\n"
        f"  Folder    {events_dir}\n"
        f"  Stuck?    Delete CLAIMED/FAILED inside an event folder to retry\n"
    )
    if Path(model_path).exists():
        print(f"  Preloading {Path(model_path).name}…")
        ensure_model()

    open_main_window(int(settings.window_width), int(settings.window_height))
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
                            "Enter = live cameras  |  D = watch for shots  |  Q quit"
                            if aligned
                            else "Enter = line up posts on live view  |  D later = detect  |  Q quit"
                        ),
                        baseline_m=baseline,
                        behind_m=behind,
                        h_angle_deg=h_left,
                        v_angle_deg=v_ang,
                        rotate_deg=event_rotate,
                        gaa_mode=gaa_mode,
                    ),
                    now,
                )
                cv2.imshow(WINDOW, splash)
                key = cv2.waitKey(16) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (13, ord(" "), ord("p"), ord("P")):
                    started = True
                    mode = Mode.PLAY
                    phase = FromPiPhase.WAIT
                    accept_clips_after = time.time()
                    live_grace_until = accept_clips_after + 1.0
                    skipped = pkg.skip_ready_before(events_dir, accept_clips_after)
                    if skipped:
                        print(
                            f"  Skipped {skipped} older clip(s) from before this session"
                        )
                    if aligned:
                        _flash(
                            "Live view on - press D when ready to watch for shots",
                            3.0,
                        )
                        print("  -> LIVE watch  (detect OFF - press D to arm)")
                    else:
                        _flash(
                            "Waiting for live cameras so you can line up the posts",
                            3.0,
                        )
                        print("  -> will Align on LIVE as soon as preview arrives")
                    print("     A = re-line posts anytime   |   D = detect shots")
                continue

            # Poll shared folder only when detect is armed (throttled — CIFS list is costly)
            if (
                detect_armed
                and phase == FromPiPhase.WAIT
                and not processing
                and now >= live_grace_until
                and now - last_poll_t >= poll_every_s
            ):
                last_poll_t = now
                nxt = pkg.poll_next(
                    events_dir,
                    settle_s=0.04,
                    min_mtime=accept_clips_after or None,
                )
                if nxt is not None:
                    current_pkg = nxt
                    print(f"  ◆ New clip from Pi  {nxt.event_id}")
                    if not aligned:
                        # Only open mp4s on the UI thread when Align needs scrub frames
                        if open_align_from_pkg(nxt):
                            mode = Mode.ALIGN
                            phase = FromPiPhase.ALIGN_EVENT
                            _flash("Align posts — BOT→TOP on the bright camera", 3.0)
                            print("  → ALIGN  (mark far post on each camera)")
                        else:
                            pkg.mark_failed(nxt.path, "could not open videos")
                            _flash(f"Bad video — see {nxt.path.name}/FAILED", 3.0)
                            print(f"  ✗ Bad video package  {nxt.event_id}")
                            current_pkg = None
                    else:
                        # Skip VideoCapture open here — YOLO thread opens the files
                        phase = FromPiPhase.PROCESS
                        processing = True
                        print("  → ANALYZING clip on this laptop (YOLO)…")

            # Start YOLO in background — LIVE window keeps updating
            if (
                phase == FromPiPhase.PROCESS
                and current_pkg is not None
                and processing
                and not process_outcome["started"]
            ):
                pkg_ref = current_pkg
                process_outcome = {
                    "result": None, "error": None, "done": False, "started": True,
                }
                process_t0 = time.time()
                _flash("Checking the shot in the Call window - live view stays here", 4.0)
                print(
                    f"  Analyzing {pkg_ref.event_id} (YOLO) in Hawkeye Call window\n"
                    f"     Main window stays on LIVE dual feed"
                )

                def _worker(pkg_local: pkg.EventPackage = pkg_ref) -> None:
                    try:
                        process_outcome["result"] = process_package(pkg_local)
                    except Exception as exc:  # noqa: BLE001
                        process_outcome["error"] = exc
                    finally:
                        process_outcome["done"] = True

                threading.Thread(target=_worker, daemon=True).start()

            if (
                phase == FromPiPhase.PROCESS
                and processing
                and process_outcome["started"]
                and process_outcome["done"]
            ):
                if process_outcome["error"] is not None:
                    exc = process_outcome["error"]
                    if current_pkg is not None:
                        pkg.mark_failed(current_pkg.path, str(exc))
                        print(f"  ✗ ERROR {current_pkg.event_id}: {exc}")
                        _flash(f"Failed — see {current_pkg.event_id}/FAILED", 3.0)
                    enter_wait()
                else:
                    result = process_outcome["result"]
                    if current_pkg is not None and result is not None:
                        pkg.mark_done(
                            current_pkg.path,
                            call=result.call.value,
                            message=result.message,
                        )
                        enter_result(result)
                processing = False
                process_outcome = {
                    "result": None, "error": None, "done": False, "started": False,
                }

            # ── Always refresh LIVE dual feed for the main window ─────────────
            distance_xyz = None
            distance_side = ""
            banner = ""
            color = ui.MUTED
            ball_call = "none"
            call_l = call_r = None  # optional second-window content
            pulse = 0.55 + 0.45 * abs((now * 2.0) % 2.0 - 1.0)

            prev_mt = preview_decode.get("mt_l")
            preview = pkg.read_live_preview(
                events_dir, max_age_s=8.0, cache=preview_decode,
            )
            if preview is not None:
                preview_cache_l, preview_cache_r = preview[0], preview[1]
                mt_now = float(preview_decode.get("mt_l") or 0.0)
                if mt_now and mt_now != prev_mt:
                    # Real new JPEG from Pi — track preview Hz (not UI redraw Hz)
                    if preview_last_mt > 0:
                        dt_prev = max(1e-3, now - preview_last_mt)
                        preview_hz = 0.7 * preview_hz + 0.3 * (1.0 / dt_prev)
                    preview_last_mt = now
                if not preview_ok:
                    print("  OK Live preview connected  (main window = LIVE 24/7)")
                    preview_ok = True
                    preview_lost_logged = False
                    # Stale plane.json at a different resolution → force re-Align
                    if (
                        aligned
                        and preview_cache_l is not None
                        and data is not None
                    ):
                        pw = int(preview_cache_l.shape[1])
                        ph = int(preview_cache_l.shape[0])
                        sw = int(data.get("image_width", pw))
                        sh = int(data.get("image_height", ph))
                        if sw != pw or sh != ph:
                            print("  Preview size != plane.json — re-Align required")
                            snap_l = snap_r = None
                            clicks.clear()
                            aligned = False
                    if not aligned and phase == FromPiPhase.WAIT and started:
                        if open_align_from_live():
                            _flash(
                                "Line up posts - click BOTTOM then TOP on the bright camera",
                                3.0,
                            )
                            print("  -> ALIGN on LIVE (no D needed)")
                        else:
                            _flash("Live cameras on - A re-lines posts, D watches shots", 2.5)
                    elif aligned:
                        _flash("Live cameras on - press D when ready to watch for shots", 2.5)
            elif preview_ok and not preview_lost_logged:
                print("  ! Live preview stale - is Pi edge still running / mounted?")
                preview_lost_logged = True
                preview_ok = False

            def _live_pair() -> tuple[np.ndarray, np.ndarray]:
                if preview_cache_l is not None and preview_cache_r is not None:
                    a = preview_cache_l.copy()
                    b = preview_cache_r.copy()
                    plane.draw_camera_hud(a, "L", event_rotate, show_north=False)
                    plane.draw_camera_hud(b, "R", event_rotate, show_north=False)
                    if detect_armed:
                        badge = (
                            f"WATCHING FOR SHOTS  -  {preview_hz:.1f} Hz"
                            if preview_ok
                            else "CAMERA FEED STALE  -  detect still on"
                        )
                        badge_col = ui.PLAY if preview_ok else ui.WARN
                    else:
                        badge = (
                            f"LIVE VIEW ONLY  -  press D to watch shots  -  {preview_hz:.1f} Hz"
                            if preview_ok
                            else "NO LIVE FEED  -  is the Pi edge running?"
                        )
                        badge_col = ui.ACCENT if preview_ok else ui.WARN
                    ui.draw_live_badge(a, badge, badge_col, pulse=pulse)
                    # Posts overlay is expensive — only while detect/align needs it
                    if detect_armed or mode == Mode.ALIGN:
                        if snap_l is not None:
                            ov = plane.build_plane_overlay(
                                a.shape[:2], Po1, baseline, extend_up,
                                pos_ol, pos_or, "L", affine=snap_l, posts_only=True,
                            )
                            plane.stamp_plane_overlay(a, ov)
                        if snap_r is not None:
                            ov = plane.build_plane_overlay(
                                b.shape[:2], Po2, baseline, extend_up,
                                pos_ol, pos_or, "R", affine=snap_r, posts_only=True,
                            )
                            plane.stamp_plane_overlay(b, ov)
                    return a, b
                win = window_client_size() or (1400, 900)
                idle = np.zeros(
                    (max(480, win[1] - 160), max(960, win[0]), 3), dtype=np.uint8,
                )
                idle[:] = ui.BG
                msg = "Waiting for live cameras from the Pi..."
                sub = f"Folder {events_dir.name}  -  need preview_left.jpg updating"
                tw, _ = ui._text_size(msg, 0.75, 2)
                ui._text(
                    idle, msg,
                    ((idle.shape[1] - tw) // 2, idle.shape[0] // 2 - 20),
                    0.75, ui.TEXT, 2,
                )
                tw, _ = ui._text_size(sub, 0.40, 1)
                ui._text(
                    idle, sub,
                    ((idle.shape[1] - tw) // 2, idle.shape[0] // 2 + 20),
                    0.40, ui.MUTED, 1,
                )
                half = idle.shape[1] // 2
                return idle[:, :half].copy(), idle[:, half:].copy()

            # Main window: Align (LIVE or clip) OR always-on LIVE feed
            aligning = phase == FromPiPhase.ALIGN_EVENT and (
                align_from_live or align_cap_l is not None
            )
            if aligning:
                got_pair = False
                if align_from_live:
                    if preview_cache_l is not None and preview_cache_r is not None:
                        view_l = preview_cache_l.copy()
                        view_r = preview_cache_r.copy()
                        got_pair = True
                else:
                    ok_l, fr_l = plane.read_cam(align_cap_l)
                    ok_r, fr_r = plane.read_cam(align_cap_r)
                    if not ok_l or fr_l is None or not ok_r or fr_r is None:
                        plane.seek_videos(align_cap_l, align_cap_r, 0, align_n)
                        ok_l, fr_l = plane.read_cam(align_cap_l)
                        ok_r, fr_r = plane.read_cam(align_cap_r)
                    if ok_l and fr_l is not None and ok_r and fr_r is not None:
                        view_l = plane.orient_frame(fr_l, event_rotate)
                        view_r = plane.orient_frame(fr_r, event_rotate)
                        got_pair = True
                if got_pair and view_l is not None and view_r is not None:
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
                    # Compact per-cam cues; full instructions on chrome strip
                    ui.draw_calib_coach(disp_l, disp_r, calib, now, toast="")
                    aligned = snap_l is not None and snap_r is not None
                else:
                    disp_l, disp_r = _live_pair()
            else:
                disp_l, disp_r = _live_pair()
                if now < toast_until and toast:
                    ui.draw_toast(disp_l, toast)
                    ui.draw_toast(disp_r, toast)

            # Call popup window: analyze / replay / result (does NOT replace LIVE)
            if phase == FromPiPhase.PROCESS and processing and current_pkg is not None:
                elapsed = time.time() - process_t0
                call_l, call_r = _live_pair()
                call_combo = plane.side_by_side_full(call_l, call_r)[0]
                ui.draw_decision_popup(
                    call_combo,
                    "CHECKING SHOT",
                    "Looking for the ball in both cameras",
                    ui.WARN,
                    now,
                    lines=[
                        current_pkg.event_id,
                        f"Elapsed {elapsed:.0f}s  -  often 20-90s on this laptop",
                        "Main window keeps the live cameras",
                        "This window will show GOAL / WIDE / NO DEPTH / ...",
                    ],
                    footer="Not frozen - please wait for the call",
                )
                call_l = call_combo  # single canvas shown in call window
                call_r = None

            elif phase == FromPiPhase.REPLAY and last_event and last_event.frames_l:
                n = len(last_event.frames_l)
                replay_idx = int(np.clip(replay_idx, 0, n - 1))
                call_l = last_event.frames_l[replay_idx].copy()
                call_r = last_event.frames_r[replay_idx].copy()
                if last_event.dets and replay_idx < len(last_event.dets):
                    fd = last_event.dets[replay_idx]
                    ui.paint_ball_det(call_l, fd.det_l)
                    ui.paint_ball_det(call_r, fd.det_r)
                if last_event.frame_xyz and replay_idx < len(last_event.frame_xyz):
                    distance_xyz = last_event.frame_xyz[replay_idx]
                    if distance_xyz:
                        distance_side = plane.plane_side_label(distance_xyz[2])
                ball_call, banner, color = _call_style(last_event)
                if last_event.banner == "NO 3D":
                    banner = "NO 3D"
                if replay_auto and now - replay_last_advance > 1.0 / 25.0:
                    replay_idx += 1
                    replay_last_advance = now
                    if replay_idx >= n:
                        mode = Mode.RESULT
                        phase = FromPiPhase.RESULT
                        hold = _hold_for(last_event)
                        result_until = now + hold
                        popup_until = result_until
                        print(f"  -> Call hold  {last_event.banner}  ({hold:.1f}s)")

            elif phase == FromPiPhase.RESULT and last_event is not None:
                if last_event.frames_l:
                    call_l = last_event.frames_l[-1].copy()
                    call_r = last_event.frames_r[-1].copy()
                    if last_event.dets:
                        fd = last_event.dets[-1]
                        ui.paint_ball_det(call_l, fd.det_l)
                        ui.paint_ball_det(call_r, fd.det_r)
                else:
                    call_l, call_r = _live_pair()
                ball_call, banner, color = _call_style(last_event)
                if last_event.crossing_xyz:
                    distance_xyz = last_event.crossing_xyz
                    distance_side = "crossing"
                if result_until > 0 and now >= result_until:
                    enter_wait()
                    _flash("Call closed - LIVE continues", 1.5)
                    continue

            if disp_l is None or disp_r is None:
                cv2.waitKey(16)
                continue

            combo, panel_split_x = plane.side_by_side_full(disp_l, disp_r)

            # Build optional Call window canvas (separate from LIVE)
            call_canvas = None
            if phase == FromPiPhase.PROCESS and call_l is not None and call_r is None:
                call_canvas = call_l
            elif call_l is not None and call_r is not None and phase in (
                FromPiPhase.REPLAY, FromPiPhase.RESULT,
            ):
                call_canvas = plane.side_by_side_full(call_l, call_r)[0]
                if banner:
                    plane.draw_flash_border(call_canvas, color, now, False)
                    copy = _explain(last_event)
                    # Big dimming popup only during RESULT hold; replay stays watchable
                    show_popup = (
                        phase == FromPiPhase.RESULT
                        and popup_until > 0
                        and now < popup_until
                    )
                    if show_popup:
                        eta = max(0.0, result_until - now)
                        ui.draw_decision_popup(
                            call_canvas,
                            copy.title,
                            copy.meaning,
                            copy.color,
                            now,
                            lines=ui.call_popup_lines(copy, eta_s=eta),
                            footer="Enter closes now  -  I replays",
                        )
                    else:
                        ui.draw_call_banner(
                            call_canvas, ball_call, copy.short, copy.color,
                            subtitle=copy.meaning,
                        )
                        if phase == FromPiPhase.REPLAY:
                            tip = "Space pause  -  Enter closes Call"
                            tw, _ = ui._text_size(tip, 0.40, 1)
                            ui._text(
                                call_canvas, tip,
                                ((call_canvas.shape[1] - tw) // 2, call_canvas.shape[0] - 18),
                                0.40, ui.MUTED, 1,
                            )
                if distance_xyz is not None:
                    ui.draw_distance_chip(
                        call_canvas, distance_xyz, pos_l, pos_r,
                        side_label=distance_side,
                    )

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
                if now < live_grace_until:
                    primary = "Starting live view - press D later to watch for shots"
                    accent = ui.ACCENT
                else:
                    if not preview_ok:
                        live_state = (
                            "Feed stale" if preview_cache_l is not None else "No live feed"
                        )
                    else:
                        live_state = "Live cameras"
                    if detect_armed:
                        primary = (
                            f"{live_state}  -  watching for shots  -  "
                            f"{preview_hz:.1f} Hz  -  Call window on a clip"
                        )
                        accent = ui.PLAY if preview_ok else ui.WARN
                    else:
                        primary = (
                            f"{live_state}  -  view only  -  "
                            f"{preview_hz:.1f} Hz  -  press D to watch for shots"
                        )
                        accent = ui.ACCENT if preview_ok else ui.WARN
                keys = [
                    "D watch shots" if not detect_armed else "D stop watching",
                    "I last replay", "A re-line posts", "Q quit",
                ]
            elif mode == Mode.ALIGN:
                if aligned:
                    primary = (
                        "Yellow posts locked - drag to nudge, Enter to check this clip"
                        if current_pkg is not None and not align_from_live
                        else "Yellow posts locked - drag to nudge, Enter back to live view"
                    )
                    keys = (
                        ["Drag nudge", "Z undo", "Enter check clip", "Q quit"]
                        if current_pkg is not None and not align_from_live
                        else ["Drag nudge", "Z undo", "Enter live", "Q quit"]
                    )
                    accent = ui.PLAY
                else:
                    primary = "Click BOTTOM then TOP of the far post on the bright camera"
                    keys = ["Click mark", "Z undo", "C restart", "Q quit"]
                    accent = ui.ACCENT
            elif phase == FromPiPhase.PROCESS:
                primary = "Live cameras stay here - Call window is checking the shot"
                keys = ["Q quit"]
                accent = ui.WARN
            elif mode == Mode.RESULT:
                eta = max(0.0, result_until - now) if result_until > now else 0.0
                copy = _explain(last_event)
                primary = (
                    f"{copy.short}  -  {copy.meaning}  -  closes in {eta:.1f}s"
                )
                keys = ["Enter close now", "I replay", "Q quit"]
                accent = copy.color
            elif mode == Mode.REPLAY:
                nrep = max(len(last_event.frames_l) if last_event else 1, 1)
                copy = _explain(last_event)
                primary = (
                    f"Replay {replay_idx + 1}/{nrep}  -  {copy.short}  -  {copy.meaning}"
                )
                keys = ["Space pause", "Enter close Call", "Q quit"]
                accent = copy.color

            phase_chip = {
                FromPiPhase.WAIT: ("WATCHING" if detect_armed else "VIEW ONLY"),
                FromPiPhase.ALIGN_EVENT: "LINE UP",
                FromPiPhase.PROCESS: "CHECKING",
                FromPiPhase.REPLAY: "REPLAY",
                FromPiPhase.RESULT: "CALL",
            }.get(phase, phase.name)
            hud = ui.HudInfo(
                mode_name="LIVE",
                fps=preview_hz if preview_hz > 0.05 else fps_ema,
                source_l="from Pi",
                source_r=events_dir.name,
                phase=phase_chip,
                imgsz=yolo_imgsz,
                ae_on=False,
                aligned=aligned,
                video_mode=True,
                frame_note=(
                    current_pkg.event_id if current_pkg
                    else (
                        f"prev {preview_hz:.1f}Hz"
                        if preview_ok else "no preview"
                    )
                ),
                buffer_scale=1.0,
                extra_chips=[
                    goal_txt,
                    "WATCHING SHOTS" if detect_armed else "VIEW ONLY",
                ],
            )
            align_ctx = None
            align_toast = ""
            if mode == Mode.ALIGN:
                align_ctx = ui.AlignContext(
                    baseline_m=baseline,
                    behind_m=behind,
                    h_left_deg=h_left,
                    h_right_deg=h_right,
                    v_angle_deg=v_ang,
                    rotate_deg=event_rotate,
                    goal_txt=goal_txt,
                    gaa_mode=gaa_mode,
                )
                if now < toast_until and toast:
                    align_toast = toast
            # hud.mode_name must be ALIGN for the full-width progress strip
            if mode == Mode.ALIGN:
                hud = ui.HudInfo(
                    mode_name="ALIGN",
                    fps=preview_hz if preview_hz > 0.05 else fps_ema,
                    source_l="from Pi",
                    source_r=events_dir.name,
                    phase="ALIGN",
                    imgsz=yolo_imgsz,
                    ae_on=False,
                    aligned=aligned,
                    video_mode=True,
                    frame_note=(
                        "LIVE align" if align_from_live
                        else (current_pkg.event_id if current_pkg else "align")
                    ),
                    buffer_scale=1.0,
                    extra_chips=[goal_txt, "LIVE ALIGN" if align_from_live else "CLIP ALIGN"],
                )
            packed, pair_y0, pair_h = ui.compose_chrome(
                combo, hud, primary, keys, accent,
                align_progress=(
                    len(clicks.far_l), len(clicks.far_r),
                    snap_l is not None, snap_r is not None,
                ) if mode == Mode.ALIGN else None,
                align_ctx=align_ctx,
                align_toast=align_toast,
                call_banner=None,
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

            # Second window for analyze / replay / call (LIVE stays on main)
            if call_canvas is not None:
                if not call_window_open:
                    cv2.namedWindow(CALL_WINDOW, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(CALL_WINDOW, 1100, 620)
                    # Place above / overlapping main so it isn't buried behind
                    main_pos = None
                    try:
                        main_pos = cv2.getWindowImageRect(WINDOW)
                    except cv2.error:
                        main_pos = None
                    if main_pos and len(main_pos) >= 2:
                        cv2.moveWindow(CALL_WINDOW, int(main_pos[0]) + 40, int(main_pos[1]) + 40)
                    else:
                        cv2.moveWindow(CALL_WINDOW, 80, 60)
                    try:
                        cv2.setWindowProperty(
                            CALL_WINDOW, cv2.WND_PROP_TOPMOST, 1,
                        )
                    except cv2.error:
                        pass
                    call_window_open = True
                    print("  -> opened Hawkeye Call window (on top)")
                cv2.imshow(CALL_WINDOW, call_canvas)
                # Re-assert topmost so Windows doesn't bury it under LIVE
                try:
                    cv2.setWindowProperty(CALL_WINDOW, cv2.WND_PROP_TOPMOST, 1)
                except cv2.error:
                    pass
            elif call_window_open and phase == FromPiPhase.WAIT:
                close_call_window()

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
                                        finish = (
                                            "Locked - drag, Enter to process clip"
                                            if current_pkg is not None and not align_from_live
                                            else "Locked - drag, Enter to return to LIVE"
                                        )
                                        _flash(finish, 3.0)
                                        print(f"  Align locked - {finish}")

            # Pace UI ~60Hz when LIVE-only; don't spin waitKey(1) burning CPU
            key = cv2.waitKey(16 if phase == FromPiPhase.WAIT else 1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("d"), ord("D")) and mode not in (Mode.ALIGN,):
                detect_armed = not detect_armed
                pkg.set_detect_armed(events_dir, detect_armed)
                if detect_armed:
                    accept_clips_after = time.time()
                    live_grace_until = accept_clips_after + 0.4
                    skipped = pkg.skip_ready_before(events_dir, accept_clips_after)
                    msg = "Watching for shots - Pi will record motion, laptop decides"
                    if skipped:
                        msg = f"Watching for shots - skipped {skipped} old clip(s)"
                    _flash(msg, 3.0)
                    print(f"  -> {msg}  ({pkg.DETECT_ON_NAME} on share)")
                else:
                    if phase in (FromPiPhase.PROCESS, FromPiPhase.REPLAY, FromPiPhase.RESULT):
                        pass
                    elif phase != FromPiPhase.ALIGN_EVENT:
                        enter_wait()
                    _flash("View only - Pi stops recording shots (live cameras keep running)", 2.5)
                    print(
                        f"  -> DETECT OFF  (removed {pkg.DETECT_ON_NAME} - "
                        "Pi should stop REC; LIVE preview only)"
                    )
            if key in (13, ord("p"), ord("P")):
                if mode == Mode.ALIGN and aligned:
                    if current_pkg is not None and not align_from_live:
                        close_align_caps()
                        phase = FromPiPhase.PROCESS
                        processing = True
                        mode = Mode.PLAY
                        detect_armed = True
                        pkg.set_detect_armed(events_dir, True)
                        _flash("Checking this shot...", 2.0)
                    else:
                        # LIVE Align done — stay detect-OFF until user presses D
                        close_align_caps()
                        mode = Mode.PLAY
                        phase = FromPiPhase.WAIT
                        _flash("Posts saved - live view on  |  press D to watch for shots", 3.0)
                        print("  -> Align saved from LIVE - detect still OFF")
                elif mode in (Mode.RESULT, Mode.REPLAY):
                    enter_wait()
                    _flash("Call closed - live cameras continue", 1.5)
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
                snap_l = snap_r = None
                clicks.clear()
                aligned = False
                if phase in (FromPiPhase.PROCESS, FromPiPhase.REPLAY, FromPiPhase.RESULT):
                    enter_wait()
                if open_align_from_live():
                    _flash("Re-line posts - click BOTTOM then TOP on the bright camera", 2.5)
                    print("  -> ALIGN on LIVE (A)")
                else:
                    _flash("Waiting for live cameras before re-lining posts", 2.5)
                    print("  Re-Align armed - waiting for LIVE preview")
                    if phase != FromPiPhase.ALIGN_EVENT:
                        enter_wait()
            if key in (ord("i"), ord("I"), ord(" ")) and last_event and last_event.frames_l:
                if mode == Mode.REPLAY and key == ord(" "):
                    replay_auto = not replay_auto
                else:
                    mode = Mode.REPLAY
                    phase = FromPiPhase.REPLAY
                    popup_until = 0.0
                    replay_idx = 0
                    replay_auto = True
                    replay_last_advance = now

    finally:
        if current_pkg is not None and not (current_pkg.path / pkg.DONE_NAME).is_file():
            if not (current_pkg.path / pkg.FAILED_NAME).is_file():
                pkg.mark_failed(current_pkg.path, "laptop quit before finish")
                print(f"  Released {current_pkg.event_id} (FAILED - retry later)")
        close_align_caps()
        cv2.destroyAllWindows()

    return 0
