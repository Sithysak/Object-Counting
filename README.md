# Object Counting

Pixel-based object counting for controlled industrial setups — no ML model required. Supports two modes:

- **Image / batch mode** (`pixel_count.py`) — counts objects in a still photo using background thresholding and watershed segmentation.
- **Real-time webcam mode** (`webcam_counter.py`) — tracks objects across frames and maintains a live count using centroid tracking.

Designed for fasteners (bolts, nuts, screws) on white, green, or dark backgrounds.

---

## Features

| Feature | Image Mode | Webcam Mode |
|---|:---:|:---:|
| White background support | ✓ | ✓ |
| Green background support | — | ✓ |
| Dark background (metallic parts) | — | ✓ |
| Auto background detection | — | ✓ |
| Otsu auto-threshold | ✓ | ✓ |
| Watershed (split touching objects) | ✓ | — |
| Centroid tracking | — | ✓ |
| Batch folder processing | ✓ | — |
| Headless / server mode | ✓ | — |
| Debug image output | ✓ | ✓ |
| CSV audit log | — | ✓ |

---

## Requirements

- Python 3.8+
- OpenCV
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
# Auto-detect background
python webcam_counter.py

# Force a specific background mode
python webcam_counter.py --mode white
python webcam_counter.py --mode green
python webcam_counter.py --mode dark

# Use a different camera, show debug windows
python webcam_counter.py --cam 1 --debug
```

**Keyboard controls (webcam mode):**

| Key | Action |
|---|---|
| Q / ESC | Quit |
| D | Toggle debug mask windows |
| W | Switch to white mode |
| G | Switch to green mode |
| K | Switch to dark mode |
| A | Switch to auto mode |

---

## Tuning

### Image mode

```bash
# Objects are not touching — skip watershed (faster)
python pixel_count.py image.jpg --no-watershed

# Many false detections (dust, shadow) — increase min area
python pixel_count.py image.jpg --min-area 800

# Touching objects not splitting well — lower distance threshold
python pixel_count.py image.jpg --dist-threshold 0.3

# Off-white / grey background — lower threshold
python pixel_count.py image.jpg --no-otsu --threshold 180
```

### Webcam mode

```bash
# Large, fast-moving objects — increase matching distance
python webcam_counter.py --max-dist 150

# Dusty surface — raise minimum area
python webcam_counter.py --min-area 2000

# Non-standard green screen — adjust hue range
python webcam_counter.py --mode green --green-h-low 40 --green-h-high 80

# Metallic / zinc parts on dark mat
python webcam_counter.py --mode dark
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

Expected output: `ALL 16 TESTS PASSED`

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
| `--mode` | auto | Background: `white` / `green` / `dark` / `auto` |
| `--cam` | 0 | Camera index |
| `--width/height` | 640/480 | Capture resolution |
| `--white-threshold` | 220 | Brightness cutoff for white bg |
| `--dark-threshold` | 80 | Brightness cutoff for dark bg |
| `--green-h-low/high` | 35/85 | HSV hue range for green bg |
| `--morph-open` | 5 | Noise removal kernel size |
| `--morph-close` | 7 | Hole fill kernel size |
| `--min-area` | 500 | Minimum blob area (px²) |
| `--max-area` | 200000 | Maximum blob area (px²) |
| `--max-dist` | 80 | Max centroid distance for track matching (px) |
| `--confirm-frames` | 3 | Frames visible before a track is confirmed |
| `--lost-frames` | 10 | Missed frames before a track is removed |
| `--debug` | off | Show raw/clean mask windows |
