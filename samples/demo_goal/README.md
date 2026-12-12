# Demo goal clip

Bundled stereo pair intended to resolve to **GOAL** with the trained football model.

| File | Role |
|------|------|
| `left.mp4` / `right.mp4` | Synced L/R cameras (~93 frames) |
| `meta.json` | Capture metadata (fps, rotate/flip) + placement |

## Camera placement (required)

Hawkeye triangulation assumes:

- cameras **behind** the goal (lens at `Z = −behind`)
- looking **into the field** (`+Z`)
- left cam on the left post, right cam on the right post (from behind the goal)

**Do not** mount cams on the field side looking at the goal. That inverts / breaks stereo Z vs the green plane — no software nudge can fix it.

If you re-record this demo, keep the same L/R convention and update `meta.json` (`placement`, `expected_call`).

## Run

```bash
python tools/run_demo_goal.py
# or
python hawkeye.py --video-left samples/demo_goal/left.mp4 --video-right samples/demo_goal/right.mp4
```

From the Start screen: **Demo clip**.

## Note on the current bundle

The original Pi capture for this folder may have been shot from the **field side**. Treat Call Z on this clip as untrustworthy until replaced with a behind-goal recording. Detection / trail / UX can still be exercised.
