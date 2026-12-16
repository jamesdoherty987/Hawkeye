# Wreneye

Final year project — stereo goal-line system for a football (sliotar later).
Arducam UC-844 USB cameras + YOLOv8, OpenCV (Mac / Windows / Raspberry Pi).

## Setup

Use **Python 3.11** (3.14 cannot install the pinned torch build).

```bash
git clone https://github.com/jamesdoherty987/Wreneye.git
cd Wreneye
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copy `models/football_yolov8n.pt` onto the machine if you already trained.

## Web UI (primary)

React operator console — Live / Label / Calibrate / Settings, demo switching, Keep replay, ChArUco lens board.

```bash
# backend (API + WebSocket on :8787)
pip install -r requirements.txt
python -m wreneye.web

# frontend (dev — proxies to the API)
cd web
npm install
npm run dev
# open http://127.0.0.1:5173
```

Production: `cd web && npm run build`, then `python -m wreneye.web` also serves `web/dist`.

**Day-to-day testing:** Live → **Demo** → pick clip → **Play demo** → **Keep replay** or Discard → Next demo.  
**Match day:** Live → **From Pi** or **Local cams** → Align → Arm → Keep interesting replays → Label tab for ground truth.

The Qt shell (`python wreneye.py`) remains available as a fallback.

## Main app — three ways to run (Qt / CLI)

### 1) Local live (cams on this machine)

```bash
python wreneye.py              # start screen → auto-finds two cameras
python wreneye.py --gaa-goal   # 6.5 m GAA posts, behind 5 cm
python wreneye.py --list
python wreneye.py --left 2 --right 1
python wreneye.py --fast
```

Motion → YOLO → decide all happen on this PC.

### 2) Offline video pair (no cameras)

```bash
python tools/run_demo.py --list     # demo_goal, demo_goal_2, demo_no_cross
python tools/run_demo.py            # first sample (GOAL)
python tools/run_demo.py goal_2     # second GOAL
python tools/run_demo.py no_goal    # NO GOAL (alias: no_cross)
# or any pair:
python wreneye.py --video-left exports/stereo/pairs/pair_…_left.mp4 --video-right exports/stereo/pairs/pair_…_right.mp4
```

From the Start screen: **Demo clip** (picker). **Home** / Esc returns to Start (Q still quits). See `samples/README.md`.

### 3) Pi → laptop (Ethernet) — **usual day-to-day run**

**TCP-first:** LIVE preview + D arm/disarm + motion-clip upload all go over Ethernet.
The Windows share is an optional fallback (and handy for syncing code).

| Path | Port / place |
|------|----------------|
| LIVE dual JPEG + arm | TCP `:8765` (HKPV / HKCT) |
| Clip upload Pi → laptop | TCP `:8767` (HKCL) |
| Share fallback | `C:\WreneyeShare\pi_events` ↔ `/mnt/share/pi_events` |

Set Pi IP in `wreneye.toml`: `preview_host = "192.168.137.147"`.  
**Cams:** usually **`--left 0 --right 2`** (odd nodes are often metadata).  
**Capture:** `1280×800` full FOV (`[lens] capture_width/height` in toml). VGA `640×480` is a center crop — only use it if USB stalls. Re-Align after changing size.

**IR / light (NOIR cams):** If a fast ball looks like a black smear in the clip, add a cheap IR flood (or more room light) aimed at the goal mouth. Edge also biases a short shutter at open (LIVE rate unchanged). Daylight outdoors usually needs none.

**Decide reliability:** From-Pi YOLO uses imgsz 800 / conf 0.08, cross-frame stereo (±2), and stronger dark CLAHE — analyze/replay can take longer; LIVE preview is unchanged.

#### Every session — Pi (SSH)

```bash
cd ~/Wreneye
# One command: optional share mount + edge (TCP works even if mount fails)
bash scripts/pi_session.sh --left 0 --right 2 --preview-fps 15
```

Or step-by-step:

```bash
cd ~/Wreneye
source .venv/bin/activate

# Optional — share for code sync / clip fallback (after every reboot)
sudo mkdir -p /mnt/share
sudo mount -t cifs //192.168.137.1/WreneyeShare /mnt/share \
  -o credentials=/etc/wreneye-smb.cred,uid=$(id -u),gid=$(id -g),file_mode=0666,dir_mode=0777,vers=3.0,sec=ntlmssp
bash /mnt/share/wreneye_sync/apply_on_pi.sh   # optional code sync

python -m wreneye.edge --out /mnt/share/pi_events --left 0 --right 2 --preview-fps 15
```

If the cred file is missing (one-time):

```bash
printf '%s\n' 'username=wreneye' 'password=SharePass123!' 'domain=JAMES_LAPTOP' \
  | sudo tee /etc/wreneye-smb.cred
sudo chmod 600 /etc/wreneye-smb.cred
```

If a cam won’t open: `sudo fuser -k /dev/video0 /dev/video2` then retry.  
Confirm devices: `v4l2-ctl --list-devices` (each Arducam has two nodes; use the even ones, e.g. 0 and 2).

#### Every session — Windows (PowerShell)

```powershell
cd C:\Users\jkdoh\VSCodeProjects\Wreneye
.\.venv\Scripts\Activate.ps1
python wreneye.py --from-pi
```

Laptop dials the Pi LIVE port and listens for clip uploads on `:8767` into `pi_events_dir`.

**Keep laptop + Pi on the same git checkout** (or sync with `scripts/sync_to_pi.ps1`). Call/Align/decide run on the laptop — pull the latest Wreneye code there. The Pi only needs a re-sync when `wreneye/edge_capture.py` (or shared config) changes; UI-only laptop changes do not require a Pi reboot.

**Per-camera rotate / flip:** In the live UI use **L ⟳** / **R ⟳** (cycles 90° / flip / 270°…). Saves `exports/stereo/cam_orient.json` and `C:\WreneyeShare\cam_orient.json` so the Pi LIVE stream follows within ~1s. Re-Align after you change orientation.

#### In the app

1. **Start** → live dual preview from the Pi  
2. **Align** once if needed (saves `exports/stereo/plane.json`)  
3. Press **D** on the laptop to arm detect on the Pi (sticky over TCP; re-synced if LIVE reconnects)  
4. Motion → clip → GOAL / WIDE / NO GOAL → replay  
5. During replay: **K** / **Save recording** keeps a copy under `exports/stereo/saved/`  

Stop Pi with **Ctrl+C**.

### Config (`wreneye.toml`)

Edit **`wreneye.toml`** for rig geometry (`gaa_goal`, baseline, behind), FOV, YOLO, motion, etc. Alignment snaps save to `exports/stereo/plane.json`. CLI overrides toml.

Camera pick order (local live): CLI → last saved pair → first two devices that open.

### Stereo geometry (do not “fix” in software)

World frame used by triangulation:

- **Posts / green mouth** at **Z = 0**
- **Cameras** at **Z = −behind** (a few cm behind the wood), looking into the field (**+Z**)
- Ball path for a shot: **+Z (field) → 0 (plane) → −Z (through)**

Mount cams **behind the goal**, not on the field side. Wrong-side mounts make Call Z look “behind” the green plane; do **not** add ad-hoc Z offsets (`+radius`, `z_plane=−behind`, etc.) to paper over that.

Align draws the green overlay with a convenience `behind=0` model so the posts don’t slide when you change lens offset — triangulation still uses the real camera poses.

### Flow

1. **Align** — guided 4-click far-post calibrate (auto-saves `exports/stereo/plane.json`)
2. **Play (event pipeline)** — Pi-efficient:
   - **WATCH** — motion only + pre-roll buffer (no YOLO)
   - **CHECK** — YOLO only after motion
   - **REC** — record clip until ball leaves both cams
   - **Decide** — background thread → **GOAL / WIDE / NO GOAL** (plane crossing)
   - **RESULT / REPLAY** — GOAL/WIDE auto-replays; **Space** / Close ends replay

### Local-live Pi-friendly flags (optional)

```bash
python wreneye.py --left 0 --right 2 --imgsz 256 --buffer-scale 0.5
```

| Flag | Role |
|------|------|
| `--imgsz` | YOLO input size |
| `--buffer-scale` | Downscale recorded frames |
| `--pre-roll` | Seconds kept before ball confirm |
| `--lost-s` | Both cams miss ball → end REC |

Local-live Call results auto-save under `exports/stereo/events/`.  
From-Pi clips land in `pi_events` (TCP inbox / share); keep a replay with **K** → `exports/stereo/saved/`.

## Layout

| Folder | Purpose |
|--------|---------|
| `wreneye/` | Product code — live app, event pipeline, stereo, web API |
| `web/` | React UI (Vite + TypeScript + Tailwind) |
| `tools/` | Technique tests & offline utilities |
| `training/` | Model training |
| `dataset/` | Images / videos / YOLO export |
| `models/` | Weights |
| `exports/` | Plane JSON, event clips, recordings, labels, ChArUco board |

## Tools (optional)

```bash
python tools/record_video.py
python tools/review_video.py dataset/football/videos/football_000003.mp4
python tools/extract_frames.py
python tools/test_detect.py
python tools/run_demo.py        # bundled demos (also Start → Demo clip)
python tools/validate_shots.py  # known-shot Call check (samples/validation)
python tools/track_video.py dataset/football/videos/football_000003.mp4
python tools/stereo_record.py --left 0 --right 1
python tools/plane_overlay.py --left 0 --right 1
python training/train_football.py
```
