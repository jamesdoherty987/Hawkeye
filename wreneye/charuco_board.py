"""
ChArUco board — checkerboard with ArUco marker squares for unique orientation.

Uses OpenCV 4.7+ CharucoDetector / matchImagePoints APIs (4.10-compatible).
Generate a printable board, detect it in frames, and feed poses into lens calib.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from wreneye.lens_calib import (
    DEFAULT_CALIB_PATH,
    DEFAULT_COLS,
    DEFAULT_ROWS,
    DEFAULT_SQUARE_M,
    MIN_CAPTURES,
    CamIntrinsics,
    LensStore,
    save_lens_calib,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BOARD_DIR = PROJECT_ROOT / "exports" / "stereo" / "charuco"
DEFAULT_DICT_NAME = "DICT_4X4_50"
DEFAULT_MARKER_M = 0.018  # marker side inside each white square


def _aruco_dict(name: str = DEFAULT_DICT_NAME):
    attr = getattr(cv2.aruco, name, None)
    if attr is None:
        attr = cv2.aruco.DICT_4X4_50
    return cv2.aruco.getPredefinedDictionary(attr)


def _board(
    cols: int = DEFAULT_COLS,
    rows: int = DEFAULT_ROWS,
    square_m: float = DEFAULT_SQUARE_M,
    marker_m: float = DEFAULT_MARKER_M,
    dict_name: str = DEFAULT_DICT_NAME,
):
    """
    OpenCV ChArUco uses chessboard *squares* (cols × rows).
    Our lens_calib defaults are inner corners 9×6 → squares 10×7.
    """
    sq_cols = int(cols) + 1
    sq_rows = int(rows) + 1
    dictionary = _aruco_dict(dict_name)
    board = cv2.aruco.CharucoBoard(
        (sq_cols, sq_rows),
        float(square_m),
        float(min(marker_m, square_m * 0.75)),
        dictionary,
    )
    return board, dictionary, sq_cols, sq_rows


def _detector(board) -> Any:
    return cv2.aruco.CharucoDetector(board)


@dataclass
class BoardConfig:
    cols: int = DEFAULT_COLS  # inner corners (legacy lens_calib)
    rows: int = DEFAULT_ROWS
    square_m: float = DEFAULT_SQUARE_M
    marker_m: float = DEFAULT_MARKER_M
    dict_name: str = DEFAULT_DICT_NAME

    def to_dict(self) -> dict[str, Any]:
        return {
            "cols": self.cols,
            "rows": self.rows,
            "square_m": self.square_m,
            "marker_m": self.marker_m,
            "dict_name": self.dict_name,
            "square_cols": self.cols + 1,
            "square_rows": self.rows + 1,
            "note": "ChArUco: checkerboard + ArUco markers for unique orientation.",
        }


@dataclass
class DetectResult:
    found: bool
    n_corners: int = 0
    n_markers: int = 0
    overlay_bgr: np.ndarray | None = None
    charuco_corners: np.ndarray | None = None
    charuco_ids: np.ndarray | None = None
    rvec: np.ndarray | None = None
    tvec: np.ndarray | None = None
    orientation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "found": self.found,
            "n_corners": self.n_corners,
            "n_markers": self.n_markers,
            "orientation": self.orientation,
        }


def generate_board_image(
    cfg: BoardConfig | None = None,
    *,
    px_per_square: int = 120,
) -> np.ndarray:
    """Return a printable BGR image of the ChArUco board."""
    cfg = cfg or BoardConfig()
    board, _dictionary, sq_cols, sq_rows = _board(
        cfg.cols, cfg.rows, cfg.square_m, cfg.marker_m, cfg.dict_name,
    )
    w = int(sq_cols * px_per_square)
    h = int(sq_rows * px_per_square)
    img = board.generateImage((w, h), marginSize=24, borderBits=1)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    # Orientation cue — keep this edge “up” when mounting / filming
    cv2.rectangle(img, (0, 0), (w - 1, 48), (245, 245, 245), -1)
    cv2.putText(
        img,
        "WRENEYE  TOP  —  keep this edge up",
        (28, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (30, 60, 180),
        2,
        cv2.LINE_AA,
    )
    return img


def save_board_png(
    path: Path | str | None = None,
    cfg: BoardConfig | None = None,
) -> Path:
    cfg = cfg or BoardConfig()
    out = Path(path) if path else BOARD_DIR / "charuco_board.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img = generate_board_image(cfg)
    cv2.imwrite(str(out), img)
    meta = out.with_suffix(".json")
    meta.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    return out


def _approx_K(width: int, height: int) -> np.ndarray:
    """Rough pinhole for drawing axes when no lens calib yet."""
    f = 0.9 * float(max(width, height))
    return np.array(
        [[f, 0.0, width * 0.5], [0.0, f, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def detect_board(
    frame_bgr: np.ndarray,
    cfg: BoardConfig | None = None,
    *,
    draw: bool = True,
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
) -> DetectResult:
    """Detect ChArUco corners + optional pose / orientation axes."""
    if frame_bgr is None or frame_bgr.size == 0:
        return DetectResult(found=False)
    cfg = cfg or BoardConfig()
    board, _dictionary, _sc, _sr = _board(
        cfg.cols, cfg.rows, cfg.square_m, cfg.marker_m, cfg.dict_name,
    )
    detector = _detector(board)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)

    overlay = frame_bgr.copy() if draw else None
    n_markers = 0 if marker_ids is None else int(len(marker_ids))
    if overlay is not None and marker_ids is not None and len(marker_ids):
        cv2.aruco.drawDetectedMarkers(overlay, marker_corners, marker_ids)

    n_corners = 0 if charuco_corners is None else int(len(charuco_corners))
    if overlay is not None and charuco_corners is not None and charuco_ids is not None:
        cv2.aruco.drawDetectedCornersCharuco(overlay, charuco_corners, charuco_ids, (80, 220, 120))

    found = n_corners >= 6 and charuco_ids is not None
    rvec = tvec = None
    orientation = ""
    if found:
        try:
            obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
        except cv2.error:
            obj_pts = img_pts = None
        if obj_pts is not None and img_pts is not None and len(obj_pts) >= 4:
            h, w = gray.shape[:2]
            K = camera_matrix if camera_matrix is not None else _approx_K(w, h)
            dist = dist_coeffs if dist_coeffs is not None else np.zeros((1, 5), dtype=np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok and overlay is not None:
                cv2.drawFrameAxes(overlay, K, dist, rvec, tvec, float(cfg.square_m) * 2.5)
                R, _ = cv2.Rodrigues(rvec)
                # Board normal ≈ camera-facing when |R[:,2] · cam_forward| is high
                z = float(R[2, 2])
                orientation = "facing" if abs(z) > 0.55 else "angled"
                cv2.putText(
                    overlay,
                    f"board OK  corners={n_corners}  {orientation}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (90, 220, 130),
                    2,
                    cv2.LINE_AA,
                )

    return DetectResult(
        found=found,
        n_corners=n_corners,
        n_markers=n_markers,
        overlay_bgr=overlay,
        charuco_corners=charuco_corners,
        charuco_ids=charuco_ids,
        rvec=rvec,
        tvec=tvec,
        orientation=orientation,
    )


def solve_intrinsics_charuco(
    frames: list[np.ndarray],
    *,
    side: str,
    cfg: BoardConfig | None = None,
) -> CamIntrinsics:
    """Calibrate intrinsics from ChArUco detections (OpenCV 4.10-safe)."""
    cfg = cfg or BoardConfig()
    if len(frames) < MIN_CAPTURES:
        raise RuntimeError(f"Need ≥{MIN_CAPTURES} board captures, got {len(frames)}")

    board, _dictionary, _sc, _sr = _board(
        cfg.cols, cfg.rows, cfg.square_m, cfg.marker_m, cfg.dict_name,
    )
    detector = _detector(board)
    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    wh: tuple[int, int] | None = None

    for fr in frames:
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        wh = (gray.shape[1], gray.shape[0])
        corners, ids, _mc, _mi = detector.detectBoard(gray)
        if corners is None or ids is None or len(ids) < 6:
            continue
        try:
            obj, im = board.matchImagePoints(corners, ids)
        except cv2.error:
            continue
        if obj is None or im is None or len(obj) < 6:
            continue
        obj_points.append(obj)
        img_points.append(im)

    if len(obj_points) < MIN_CAPTURES:
        raise RuntimeError(
            f"Only {len(obj_points)} frames had a clear ChArUco board "
            f"(need ≥{MIN_CAPTURES}). Hold steady, fill the frame, flatten lighting."
        )
    assert wh is not None

    rms, K, dist, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points, img_points, wh, None, None,
    )
    if float(rms) > 2.5:
        raise RuntimeError(
            f"Calibration RMS too high ({float(rms):.2f} px). "
            "Recapture with the board flatter / sharper / more of the frame filled."
        )
    return CamIntrinsics(
        side=side,
        image_width=wh[0],
        image_height=wh[1],
        camera_matrix=np.asarray(K, dtype=np.float64),
        dist_coeffs=np.asarray(dist, dtype=np.float64).reshape(1, -1),
        rms=float(rms),
    )


def save_side_to_store(
    intrinsics: CamIntrinsics,
    *,
    path: Path | str | None = None,
) -> Path:
    store = LensStore()
    existing = Path(path) if path else DEFAULT_CALIB_PATH
    if existing.is_file():
        try:
            data = json.loads(existing.read_text(encoding="utf-8"))
            if data.get("left"):
                store.left = CamIntrinsics.from_dict(data["left"])
            if data.get("right"):
                store.right = CamIntrinsics.from_dict(data["right"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass
    side = intrinsics.side.strip().lower()
    if side in ("l", "left"):
        store.left = intrinsics
    else:
        store.right = intrinsics
    return save_lens_calib(store, path)
