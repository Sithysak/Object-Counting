# Real-Time Webcam Object Counting — Implementation Plan

## Goal
Pixel-based webcam pipeline that segments objects from white or green backgrounds,
tracks them across frames, and increments a unique running total **once per object**
crossing the counting zone. No ML models required — controlled setup, CPU-only.

---

## Runtime Semantics (Phase 1 Contract)

| Term | Definition |
|---|---|
| `frame_count` | Number of active tracks visible in the current frame |
| `running_unique_count` | Objects counted once over the full session; never decrements |
| Track state | `new` → `confirmed` → `counted` (or `lost` if missed too long) |
| Counting event | Track crosses from outside the zone → inside the zone for the first time |

**No double count on re-entry:** Once a track is `counted`, re-entering the zone
has no effect. Re-appearing after being `lost` gets a fresh track ID and can be
counted again (new object).

---

## Files

| File | Role |
|---|---|
| `webcam_counter.py` | Main pipeline: segmentation, tracking, UI, CSV logging |
| `utils.py` | Shared helpers: FPSCounter, CSVLogger, draw_hud, draw_counting_zone |
| `test_webcam_counter.py` | Acceptance tests (synthetic frames, no hardware) |
| `pixel_count.py` | Unchanged — image/batch mode (regression must pass) |
| `pixel_count_usage.md` | Updated with webcam counter section |

---

## Phase 2 — Background Segmentation

### White mode
- Convert to grayscale → `THRESH_BINARY_INV + THRESH_OTSU` (or fixed threshold)
- Foreground = dark pixels on a bright background

### Green mode  
- Convert to HSV → `inRange(lower_green, upper_green)` → invert mask
- Default HSV bounds: H∈[35,85], S>40, V>40

### Auto mode (corner sampling)
- Sample 5% corner regions of the frame
- High V, low S → white mode
- H in green range, high S → green mode
- Fallback: try both, pick the one with reasonable foreground ratio (1%–70%)

### Morphology cleanup (both modes)
- `MORPH_OPEN` (removes noise/shadow specks)
- `MORPH_CLOSE` (fills holes inside objects)
- Configurable kernel sizes via CLI

---

## Phase 3 — Tracking + Unique Counting

### Detection
- `connectedComponentsWithStats` on cleaned binary mask
- Filter by `min_area` and `max_area`
- Output: list of `{centroid, area, bbox}`

### Track lifecycle
```
new ──(age >= confirm_frames)──► confirmed ──(zone crossing)──► counted
 │                                   │
 └──(missed >= lost_frames)──► [removed]
```

### Association
- Greedy nearest-neighbor matching sorted by centroid distance
- Skip pairs where distance > `max_dist`
- Unmatched detections → new tracks
- Unmatched tracks → increment `missed` counter

### Counting zone logic
```
Frame vertical zones:
  ┌──────────────────────┐
  │   above zone         │  prev_zone = "above"
  ├──────────────────────┤  ← count_zone_top (default 40% of height)
  │   COUNT ZONE  ░░░░░  │  → first entry from above/below triggers count
  ├──────────────────────┤  ← count_zone_bot (default 60% of height)
  │   below zone         │  prev_zone = "below"
  └──────────────────────┘
```
- Tracking zone position per track: `prev_zone ∈ {None, "above", "in", "below"}`
- Count fires when `prev_zone in ("above", "below") AND zone == "in"` AND state == `confirmed`
- Mark track as `counted` — no further counts regardless of re-entry

---

## Phase 4 — Live UI and Logging

### HUD overlay (top banner)
```
FPS: 28.4   Visible: 3        TOTAL: 12      Mode: AUTO
```

### Track annotation
- Gray box = `new`
- Blue/yellow box = `confirmed`
- Green box = `counted`

### Counting zone visualization
- Semi-transparent cyan band across the frame
- Top and bottom edge lines

### CSV event log (count_log.csv)
```
timestamp,track_id,event,cx,cy,running_count
14:32:01,0,created,310,95,0
14:32:02,0,confirmed,312,97,0
14:32:03,0,counted,315,240,1
14:32:05,0,lost,320,420,1
```

### Keyboard controls (live)
| Key | Action |
|---|---|
| Q / ESC | Quit |
| R | Reset running count to 0 |
| D | Toggle debug windows (raw mask \| clean mask) |
| W | Switch to white mode |
| G | Switch to green mode |
| A | Switch to auto mode |

---

## Phase 5 — Calibration and Acceptance Tests

### Test scenarios (synthetic frames, no webcam needed)

| Test | Description | Pass Condition |
|---|---|---|
| `test_white_segmentation` | White frame + dark object | center=fg, corner=bg, fg ratio <5% |
| `test_green_segmentation` | Green frame + red object | center=fg, corner=bg, fg ratio <5% |
| `test_auto_picks_white` | Auto mode on white frame | returns "white" |
| `test_auto_picks_green` | Auto mode on green frame | returns "green" |
| `test_detect_single_object` | 1 object in clean mask | len(detections)==1, centroid ±20px |
| `test_area_filter` | min_area set very high | len(detections)==0 |
| `test_track_new_to_confirmed` | Track lifecycle over 4 frames | state=new→new→new→confirmed |
| `test_no_double_count` | Object crosses zone, re-enters | running_count stays at 1 |
| `test_lost_and_reappear` | Miss 4 frames, reappear | new track ID assigned |
| `test_two_objects_count` | 2 objects cross zone | running_count==2 |
| `test_performance` | 100 frames simulated | simulated FPS >= 20 |
| `test_pixel_count_regression` | pixel_count.py still works | count >= 1 |

### 30-object pass-through acceptance target
- Error ≤ 1 object (≥ 96.7% accuracy)
- No double-count on same pass
- Re-entry after reset counts again correctly

---

## Phase 6 — Documentation Updates

Updated files:
- `pixel_count_usage.md` — webcam counter quick-start, parameter guide, calibration flow
- This plan file — lock defaults after threshold tuning

---

## CLI Quick Reference

```bash
# Install dependencies
pip install opencv-python numpy

# Run with auto-detect background
python webcam_counter.py

# Force white background mode
python webcam_counter.py --mode white

# Force green background mode
python webcam_counter.py --mode green

# Tune for slow objects (wider zone, fewer frames to confirm)
python webcam_counter.py --zone-top 0.3 --zone-bot 0.7 --confirm-frames 2

# Show debug mask windows
python webcam_counter.py --debug

# Use camera index 1, disable CSV log
python webcam_counter.py --cam 1 --no-csv

# Full parameter list
python webcam_counter.py --help
```

---

## Default Configuration

| Parameter | Default | Tune When |
|---|---|---|
| `mode` | auto | Background color is known; set explicitly |
| `white_threshold` | 220 | Off-white backgrounds (lower to 180) |
| `white_use_otsu` | True | Disable only if Otsu gives wrong split |
| `green_h_low/high` | 35/85 | Different green shade; adjust hue range |
| `green_s_low` | 40 | Washed-out green (lower to 20) |
| `morph_open_kernel` | 5 | More noise (increase); over-erodes objects (decrease) |
| `morph_close_kernel` | 7 | Hollow objects (increase); merges close objects (decrease) |
| `min_area` | 500 | Too many dust detections (increase) |
| `max_area` | 200000 | Multiple objects merge (decrease) |
| `max_dist` | 80 | Fast-moving objects lost (increase) |
| `confirm_frames` | 3 | False triggers (increase); misses fast objects (decrease) |
| `lost_frames` | 10 | Jitter disappearance (increase); ghosts (decrease) |
| `count_zone_top/bot` | 0.40/0.60 | Move zone to control where objects get counted |

---

## Decisions

**Included:** real-time pixel segmentation · dual white/green modes · auto-detect ·
centroid tracking · unique zone-crossing count · CSV audit log · debug UI

**Excluded:** class-level detection (bolt/nut/screw) · model training · YOLO changes ·
uncontrolled-scene robustness · network streaming
