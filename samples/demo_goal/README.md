# Demo goal clip

Bundled stereo pair from a Pi event that resolves to **GOAL** with the trained football model.

| File | Role |
|------|------|
| `left.mp4` / `right.mp4` | Synced L/R cameras (~93 frames) |
| `meta.json` | Capture metadata (fps, rotate/flip) |

## Run

```bash
python tools/run_demo_goal.py
# or
python hawkeye.py --video-left samples/demo_goal/left.mp4 --video-right samples/demo_goal/right.mp4
```

From the Start screen: **Demo clip**.
