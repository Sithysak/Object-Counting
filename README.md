# Object Counting

Pixel-based object counting for controlled industrial setups — no ML model required. Supports two modes:

- **Image / batch mode** (`pixel_count.py`) — counts objects in a still photo using background thresholding and watershed segmentation.
- **Real-time webcam mode** (`webcam_counter.py`) — tracks objects across frames and maintains a live count using centroid tracking.

Designed for fasteners (bolts, nuts, screws) and similar small objects on controlled backgrounds.

---

## Features

| Feature | Image Mode | Webcam Mode |
|---|:---:|:---:|
| White background support | ✓ | ✓ |
| Dark background (metallic parts) | — | ✓ |
| Green background support | — | ✓ |
| Color/HSV object detection | — | ✓ |
| Auto background detection | — | ✓ |
| Otsu auto-threshold | ✓ | ✓ |
| Watershed (split touching objects) | ✓ | — |
| Centroid tracking | — | ✓ |
| 4-panel live debug view | — | ✓ |
| Live threshold tuning (keyboard) | — | ✓ |
| Batch folder processing | ✓ | — |
| Headless / server mode | ✓ | — |

---

## Requirements

- Python 3.8+
- OpenCV (`opencv-python`)
- NumPy

```bash
pip install -r requirements.txt
```

---

## Quick Start

### Image mode

```bash
# Single image
python pixel_count.py path/to/image.jpg

# Batch folder
python pixel_count.py path/to/folder/ --batch

# Headless (no display window)
python pixel_count.py image.jpg --no-window
```

### Webcam mode

```bash
# Auto-detect background (default)
python webcam_counter.py

# White background — dark objects
python webcam_counter.py --mode white

# Dark background — bright/metallic objects on a black mat
python webcam_counter.py --mode dark

# Green screen background
python webcam_counter.py --mode green

# Color mode — detect objects by HSV color range
python webcam_counter.py --mode color \
    --obj-h-low 0 --obj-h-high 15 \
    --obj-s-low 100 --obj-v-low 80          # red objects

# Show 4-panel debug view, camera index 1
python webcam_counter.py --cam 1 --debug
```

---

## Segmentation Modes

| Mode | When to use | Key parameters |
|---|---|---|
| `white` | Dark objects on white/bright surface | `--white-threshold`, `--no-otsu` |
| `dark` | Bright/metallic objects on black mat | `--dark-threshold`, `--dark-no-otsu` |
| `green` | Objects on green-screen background | `--green-h-low/high`, `--green-s-low` |
| `color` | Objects of a specific HSV color (any background) | `--obj-h-low/high`, `--obj-s-low/high`, `--obj-v-low/high` |
| `auto` | Unknown background; corners sampled each frame | picks white/dark/green automatically |

### Color mode HSV presets

OpenCV uses 0–179 for hue, 0–255 for saturation and value.

| Object color | `--obj-h-low` | `--obj-h-high` | Notes |
|---|---|---|---|
| Red (low) | 0 | 15 | Use with `--obj-s-low 100` |
| Red (wrap) | 165 | 10 | `h_low > h_high` triggers wrap-around |
| Orange | 10 | 25 | |
| Yellow | 22 | 38 | |
| Green | 35 | 85 | (same as green-bg mode) |
| Cyan | 85 | 100 | |
| Blue | 100 | 130 | |
| Purple/Violet | 130 | 160 | |
| Pink/Magenta | 155 | 175 | |

---

## Keyboard Controls (webcam mode)

| Key | Action |
|---|---|
| `Q` / `ESC` | Quit |
| `D` | Toggle 4-panel debug window |
| `W` | Switch to white mode |
| `G` | Switch to green mode |
| `K` | Switch to dark mode |
| `C` | Switch to color (HSV) mode |
| `A` | Switch to auto mode |
| `Tab` | Cycle which threshold to tune with `+`/`-` |
| `+` / `=` | Increase active threshold |
| `-` | Decrease active threshold |

---

## Live Debug View

Press `D` to open the 4-panel debug window:

```
┌─────────────────┬─────────────────┐
│  Original frame │   Raw mask      │
│  (no overlay)   │  (what the      │
│                 │   segmenter     │
│                 │   produces)     │
├─────────────────┼─────────────────┤
│  Clean mask     │  Detections     │
│  (after morph   │  (boxes +       │
│   open/close)   │   centroids)    │
└─────────────────┴─────────────────┘
```

The main window HUD shows:
- Current **mode** and **threshold values** (amber row)
- Which parameter is being tuned with `+`/`-` (blue row, after pressing `Tab`)

---

## Tuning Guide

### Black object on white background
```bash
python webcam_counter.py --mode white
# If Otsu gives too many false positives, fix the threshold:
python webcam_counter.py --mode white --no-otsu --white-threshold 200
# Then press D to open debug, Tab/+/- to tune white_threshold live
```

### White/bright object on black background
```bash
python webcam_counter.py --mode dark
# Objects not showing up — lower the threshold (default 80):
python webcam_counter.py --mode dark --dark-no-otsu --dark-threshold 60
```

### Green background
```bash
python webcam_counter.py --mode green
# Non-standard green — adjust hue range (OpenCV hue 0-179):
python webcam_counter.py --mode green --green-h-low 40 --green-h-high 80
# Low-saturation green — lower the saturation floor:
python webcam_counter.py --mode green --green-s-low 30
```

### Specific object color (color mode)
```bash
# Red bolts on any background:
python webcam_counter.py --mode color \
    --obj-h-low 0 --obj-h-high 15 \
    --obj-s-low 100 --obj-v-low 80

# Blue objects:
python webcam_counter.py --mode color \
    --obj-h-low 100 --obj-h-high 130 \
    --obj-s-low 80 --obj-v-low 80

# Open debug with D, then Tab to select H_LOW / H_HIGH and +/- to tune
```

### General tips
```bash
# Many false detections (dust, shadows) — raise minimum area:
python webcam_counter.py --min-area 2000

# Small objects missed — lower minimum area:
python webcam_counter.py --min-area 200

# Fast-moving objects losing track — increase matching distance:
python webcam_counter.py --max-dist 150

# Count fluctuates on still objects — raise confirm and lost frames:
python webcam_counter.py --confirm-frames 5 --lost-frames 20
```

---

## Output

**Image mode** saves two files next to the input image:

| File | Content |
|---|---|
| `<name>_result.jpg` | Annotated image with bounding boxes and count |
| `<name>_debug.jpg` | 4-panel sheet: original / raw mask / clean mask / result |

**Webcam mode** writes `count_log.csv` (excluded from git):

```
timestamp,track_id,event,cx,cy,running_count
```

---

## Project Structure

```
Object-Counting/
├── pixel_count.py          # Image/batch counting pipeline
├── webcam_counter.py       # Real-time webcam counting pipeline
├── utils.py                # Shared helpers (FPSCounter, HUD drawing)
├── test_webcam_counter.py  # Acceptance tests (no webcam required)
├── requirements.txt
└── README.md
```

---

## Running Tests

No webcam or camera hardware required — tests use synthetic frames.

```bash
python test_webcam_counter.py
```

Expected output: `ALL 25 TESTS PASSED`

---

## Configuration Reference

### Image mode (`pixel_count.py`)

| Parameter | Default | Description |
|---|---|---|
| `bg_threshold` | 200 | Background brightness cutoff (0–255) |
| `use_otsu` | True | Auto-compute threshold |
| `morph_open_kernel` | 5 | Noise removal kernel size |
| `morph_close_kernel` | 7 | Hole fill kernel size |
| `min_area` | 300 | Minimum blob area (px²) |
| `max_area` | 500000 | Maximum blob area (px²) |
| `use_watershed` | True | Split touching objects |
| `watershed_dist_threshold` | 0.4 | Splitting aggressiveness (0.1–0.9) |

### Webcam mode (`webcam_counter.py`)

| Flag | Default | Description |
|---|---|---|
| `--mode` | auto | `white` / `dark` / `green` / `color` / `auto` |
| `--cam` | 0 | Camera index |
| `--width/height` | 640/480 | Capture resolution |
| `--debug` | off | Show 4-panel debug window |
| **White/dark bg** | | |
| `--white-threshold` | 220 | Brightness cutoff for white-bg mode |
| `--no-otsu` | off | Use fixed `--white-threshold` instead of Otsu |
| `--dark-threshold` | 80 | Brightness cutoff for dark-bg mode |
| `--dark-no-otsu` | off | Use fixed `--dark-threshold` instead of Otsu |
| **Green bg** | | |
| `--green-h-low/high` | 35/85 | HSV hue range for green background |
| `--green-s-low` | 40 | Min saturation to classify as green bg |
| `--green-v-low` | 40 | Min brightness to classify as green bg |
| **Color mode** | | |
| `--obj-h-low/high` | 0/15 | HSV hue range of the target object |
| `--obj-s-low/high` | 80/255 | HSV saturation range of the target object |
| `--obj-v-low/high` | 60/255 | HSV value (brightness) range of target object |
| **Morphology** | | |
| `--morph-open` | 5 | Noise removal kernel size |
| `--morph-close` | 7 | Hole fill kernel size |
| `--min-area` | 500 | Minimum blob area (px²) |
| `--max-area` | 200000 | Maximum blob area (px²) |
| **Tracking** | | |
| `--max-dist` | 80 | Max centroid distance for track matching (px) |
| `--confirm-frames` | 3 | Frames visible before a track is confirmed |
| `--lost-frames` | 10 | Missed frames before a track is removed |
