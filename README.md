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

## Main app — three ways to run

### 1) Local live (cams on this machine)

```bash
python hawkeye.py              # start screen → auto-finds two cameras
python hawkeye.py --gaa-goal   # 6.5 m GAA posts, behind 5 cm
python hawkeye.py --list
python hawkeye.py --left 2 --right 1
python hawkeye.py --fast
```

Motion → YOLO → decide all happen on this PC.

### 2) Offline video pair (no cameras)

```bash
python hawkeye.py --video-left exports/stereo/pairs/pair_…_left.mp4 --video-right exports/stereo/pairs/pair_…_right.mp4
```

### 3) Pi → laptop (Ethernet)

Pi watches cams and saves a short clip when something moves. Laptop runs YOLO and shows GOAL/WIDE.

```bash
# Both use the same shared folder (default: exports/stereo/pi_events)

# On the Pi:
python -m hawkeye.edge
python -m hawkeye.edge --out /mnt/share/pi_events --preview

# On the laptop:
python hawkeye.py --from-pi
python hawkeye.py --from-pi /mnt/share/pi_events --gaa-goal
```

### Config (`hawkeye.toml`)

Edit **`hawkeye.toml`** for rig geometry (`gaa_goal`, baseline, behind), FOV, YOLO, motion, etc. Alignment snaps save to `exports/stereo/plane.json`. CLI overrides toml.

Camera pick order (local live): CLI → last saved pair → first two devices that open.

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
python hawkeye.py --left 2 --right 1 --imgsz 256 --buffer-scale 0.5
python hawkeye.py --left 2 --right 1 --crop          # optional heavier motion-crop YOLO
python hawkeye.py --left 2 --right 1 --no-ae
```

| Flag | Default | Role |
|------|---------|------|
| `--imgsz` | `256` | YOLO input size |
| `--buffer-scale` | `0.5` | Downscale recorded frames |
| `--pre-roll` | `1.2` | Seconds kept before ball confirm |
| `--lost-s` | `0.8` | Both cams miss ball → end REC |
| `--confirm-s` | `1.4` | Motion without ball → back to WATCH |
| `--crop` | off | Motion-crop YOLO (more CPU) |

Call results also save under `exports/stereo/events/`. Pi clips land in `exports/stereo/pi_events/`.

### Pi → laptop checklist

1. Share one folder both can see (Ethernet SMB/NFS), or use the repo’s `exports/stereo/pi_events`.
2. Pi: `python -m hawkeye.edge` (or `--out` that shared folder).
3. Laptop: `python hawkeye.py --from-pi` (same folder; add `--gaa-goal` for a full GAA goal).
4. Align once if needed (first clip can open Align).
5. If a clip gets stuck: delete `CLAIMED` or `FAILED` inside that event folder to retry.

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
