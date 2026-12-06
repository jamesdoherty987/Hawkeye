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

### 3) Pi → laptop (Ethernet) — **usual day-to-day run**

Pi captures motion clips into a shared folder. Laptop runs YOLO and shows GOAL/WIDE.

**Share:** Windows `C:\HawkeyeShare` → Pi `/mnt/share`  
**Cams on this Pi:** capture nodes are usually **`--left 0 --right 2`** (not `1` — that is metadata).

#### Every session — Pi (SSH)

```bash
cd ~/Hawkeye
source .venv/bin/activate

# Mount Windows share (needed after every Pi reboot)
sudo mkdir -p /mnt/share
sudo mount -t cifs //192.168.137.1/HawkeyeShare /mnt/share \
  -o credentials=/etc/hawkeye-smb.cred,uid=$(id -u),gid=$(id -g),file_mode=0666,dir_mode=0777,vers=3.0,sec=ntlmssp

ls /mnt/share   # expect: hawkeye_sync  pi_events

# Optional: pull latest code from the laptop share
bash /mnt/share/hawkeye_sync/apply_on_pi.sh

# Run edge (leave this running)
python -m hawkeye.edge --out /mnt/share/pi_events --left 0 --right 2 --preview-fps 15
```

If the cred file is missing (one-time):

```bash
printf '%s\n' 'username=hawkeye' 'password=SharePass123!' 'domain=JAMES_LAPTOP' \
  | sudo tee /etc/hawkeye-smb.cred
sudo chmod 600 /etc/hawkeye-smb.cred
```

If a cam won’t open: `sudo fuser -k /dev/video0 /dev/video2` then retry.  
Confirm devices: `v4l2-ctl --list-devices` (each Arducam has two nodes; use the even ones, e.g. 0 and 2).

#### Every session — Windows (PowerShell)

```powershell
cd C:\Users\jkdoh\VSCodeProjects\Hawkeye
.\.venv\Scripts\Activate.ps1
python hawkeye.py --from-pi
```

Laptop reads `C:\HawkeyeShare\pi_events` (same folder the Pi writes).

**Per-camera rotate / flip:** In the live UI use **L ⟳** / **R ⟳** (cycles 90° / flip / 270°…). Saves `exports/stereo/cam_orient.json` and `C:\HawkeyeShare\cam_orient.json` so the Pi LIVE stream follows within ~1s. Re-Align after you change orientation.

#### In the app

1. **Start** → live dual preview from the Pi  
2. **Align** once if needed (saves `exports/stereo/plane.json`)  
3. Press **D** on the laptop to arm detect on the Pi  
4. Motion → clip → GOAL / WIDE / NO CROSS → replay  

Stop Pi with **Ctrl+C**.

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
   - **RESULT / REPLAY** — GOAL/WIDE auto-replays; **Space** / Close ends replay

### Local-live Pi-friendly flags (optional)

```bash
python hawkeye.py --left 0 --right 2 --imgsz 256 --buffer-scale 0.5
```

| Flag | Role |
|------|------|
| `--imgsz` | YOLO input size |
| `--buffer-scale` | Downscale recorded frames |
| `--pre-roll` | Seconds kept before ball confirm |
| `--lost-s` | Both cams miss ball → end REC |

Call results also save under `exports/stereo/events/`. Shared Pi clips: `C:\HawkeyeShare\pi_events`.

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
