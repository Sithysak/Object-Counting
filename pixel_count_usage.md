# Pixel Count — Usage Guide

---

## Real-Time Webcam Counter (`webcam_counter.py`)

Tracks objects across frames and counts each unique one **once** as it crosses
a configurable zone. Works with white or green backgrounds.

### Quick start
```bash
pip install opencv-python numpy

# Auto-detect background (default)
python webcam_counter.py

# Force white or green mode
python webcam_counter.py --mode white
python webcam_counter.py --mode green
```

### Keyboard controls
| Key | Action |
|---|---|
| Q / ESC | Quit |
| R | Reset running count |
| D | Toggle debug windows (raw mask / clean mask) |
| W / G / A | Switch to white / green / auto mode |

### Common tuning recipes
```bash
# Objects are large, fast-moving → wider zone, looser matching
python webcam_counter.py --zone-top 0.3 --zone-bot 0.7 --max-dist 150

# Dusty surface, many false detections → larger min-area
python webcam_counter.py --min-area 2000

# Off-white background (cream / beige) → lower threshold
python webcam_counter.py --mode white --no-otsu --white-threshold 180

# Non-standard green screen → adjust hue range
python webcam_counter.py --mode green --green-h-low 40 --green-h-high 80

# Skip CSV logging
python webcam_counter.py --no-csv
```

### Counting semantics
- **Visible (frame_count):** active tracks visible right now
- **TOTAL (running_unique_count):** objects counted once over the session
- An object is counted when it transitions from *outside* to *inside* the counting
  zone for the first time. Re-entering the zone after being counted has no effect.
  Reappearing after being lost (track removed) starts a new track and can count again.

### Output
- Live annotated window with HUD, zone overlay, and per-track state boxes
- `count_log.csv` — audit log with timestamp, track ID, event, and running count
- Press D to show raw mask / clean mask debug windows

### Parameter reference
| Flag | Default | Effect |
|---|---|---|
| `--mode` | auto | white / green / auto background |
| `--white-threshold` | 220 | Brightness cutoff for white bg |
| `--no-otsu` | off | Disable Otsu, use fixed threshold |
| `--green-h-low/high` | 35/85 | HSV hue range for green |
| `--morph-open` | 5 | Noise removal kernel |
| `--morph-close` | 7 | Hole fill kernel |
| `--min-area` | 500 | Ignore blobs smaller than N px² |
| `--max-area` | 200000 | Ignore blobs larger than N px² |
| `--max-dist` | 80 | Track association max distance (px) |
| `--confirm-frames` | 3 | Frames before new → confirmed |
| `--lost-frames` | 10 | Missed frames before track removed |
| `--zone-top/bot` | 0.40/0.60 | Counting zone (fraction of height) |
| `--cam` | 0 | Camera index |
| `--width/height` | 640/480 | Camera resolution |
| `--debug` | off | Show raw/clean mask windows |
| `--no-csv` | off | Disable CSV logging |
| `--csv-path` | count_log.csv | CSV output path |

### Run acceptance tests (no webcam needed)
```bash
python test_webcam_counter.py
```

---

## Install dependencies
```bash
pip install opencv-python numpy
```

## Single image
```bash
python pixel_count.py path/to/image.jpg
```

## Batch folder
```bash
python pixel_count.py path/to/folder/ --batch
```

## Headless (no window, e.g. on server)
```bash
python pixel_count.py image.jpg --no-window
```

## Tune for your objects
```bash
# If objects are far apart (no touching) — faster, skip watershed
python pixel_count.py image.jpg --no-watershed

# If too many false detections (dust/shadow) — increase min area
python pixel_count.py image.jpg --min-area 800

# If touching objects are not splitting well — lower the dist threshold
python pixel_count.py image.jpg --dist-threshold 0.3

# If background is not pure white (slightly grey) — lower threshold
python pixel_count.py image.jpg --no-otsu --threshold 180
```

## Output files saved next to input image
- `image_result.jpg`  — annotated with bounding boxes + count
- `image_debug.jpg`   — 4-panel: original | raw mask | clean mask | result

## Config values (edit DEFAULT_CONFIG in pixel_count.py)
| Key | Default | Effect |
|---|---|---|
| bg_threshold | 200 | Brightness cutoff for white background |
| use_otsu | True | Auto-compute best threshold |
| morph_open_kernel | 5 | Noise removal strength |
| morph_close_kernel | 7 | Hole filling strength |
| min_area | 300 | Ignore blobs smaller than N px² |
| max_area | 500000 | Ignore blobs larger than N px² |
| use_watershed | True | Split touching objects |
| watershed_dist_threshold | 0.4 | Aggressiveness of splitting (0.1–0.9) |
