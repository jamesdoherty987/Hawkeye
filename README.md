# Hawkeye

Final year project — stereo goal-line system for a football (sliotar later).
Arducam UC-844 USB cameras + YOLOv8, OpenCV (Mac / Windows / Raspberry Pi).

## Setup

Use **Python 3.11** (3.14 cannot install the pinned torch build).

```bash
git clone https://github.com/jamesdoherty987/Hawkeye.git
cd Hawkeye
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copy `models/football_yolov8n.pt` onto the machine if you already trained.

## Main app

```bash
python hawkeye.py              # auto-finds two cameras
python hawkeye.py --list       # probe indexes
python hawkeye.py --left 2 --right 1   # optional override
```

Camera pick order: CLI → last saved pair → first two devices that open.

### Flow

1. **Align** — guided 4-click far-post calibrate (auto-saves `exports/stereo/plane.json`)
2. **Play (event pipeline)** — Pi-efficient:
   - **WATCH** — motion only + pre-roll buffer (no YOLO)
   - **CHECK** — YOLO only after motion
   - **REC** — record clip until ball leaves both cams
   - **Decide** — background thread → **GOAL / WIDE / NO CROSS** (plane crossing)
   - **RESULT / REPLAY** — GOAL/WIDE auto-replays; **Space** pauses; **Enter** = watch again

### Pi-friendly flags

Defaults are already Pi-oriented:

```bash
python hawkeye.py --left 2 --right 1 --imgsz 320 --buffer-scale 0.5
python hawkeye.py --left 2 --right 1 --crop          # optional heavier motion-crop YOLO
python hawkeye.py --left 2 --right 1 --no-ae
```

| Flag | Default | Role |
|------|---------|------|
| `--imgsz` | `320` | YOLO input size |
| `--buffer-scale` | `0.5` | Downscale recorded frames |
| `--pre-roll` | `1.2` | Seconds kept before ball confirm |
| `--lost-s` | `0.8` | Both cams miss ball → end REC |
| `--confirm-s` | `1.4` | Motion without ball → back to WATCH |
| `--crop` | off | Motion-crop YOLO (more CPU) |

Events save under `exports/stereo/events/` (MP4 + JSON).

Edit rig geometry in `hawkeye/stereo_config.py` when the mount changes.

## Layout

| Folder | Purpose |
|--------|---------|
| `hawkeye/` | Product code — live app, event pipeline, stereo, UI |
| `tools/` | Technique tests & offline utilities |
| `training/` | Model training |
| `dataset/` | Images / videos / YOLO export |
| `models/` | Weights |
| `exports/` | Plane JSON, event clips, recordings |

## Tools (optional)

```bash
python tools/record_video.py
python tools/review_video.py dataset/football/videos/football_000003.mp4
python tools/extract_frames.py
python tools/test_detect.py
python tools/track_video.py dataset/football/videos/football_000003.mp4
python tools/stereo_record.py --left 0 --right 1
python tools/plane_overlay.py --left 0 --right 1
python training/train_football.py
```
