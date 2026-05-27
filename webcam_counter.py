"""
Real-time webcam object counting pipeline.

Segments objects from various backgrounds using color/brightness and tracks them.
COUNT = number of confirmed objects visible right now.
  - Object appears  -> count goes up
  - Object disappears -> count goes down

Segmentation modes
------------------
  white  Dark objects on a white/bright background (Otsu or fixed threshold)
  dark   Bright/metallic objects on a black/dark background
  green  Objects on a green-screen background (HSV hue range)
  color  Objects of a specified HSV color range (any background)
  auto   Corner-sample background, then pick white/dark/green automatically

Usage:
    python webcam_counter.py                     # auto, default cam
    python webcam_counter.py --mode white        # white bg, dark objects
    python webcam_counter.py --mode dark         # dark bg, bright objects
    python webcam_counter.py --mode green        # green bg, any object
    python webcam_counter.py --mode color \\
        --obj-h-low 0 --obj-h-high 15 \\
        --obj-s-low 100 --obj-v-low 80           # red objects (any bg)
    python webcam_counter.py --cam 1 --debug

Keyboard controls while running:
    Q / ESC  quit
    D        toggle 4-panel debug window
    W        switch to white mode
    G        switch to green mode
    K        switch to dark mode
    C        switch to color (HSV) mode
    A        switch to auto mode
    Tab      cycle which threshold to tune with +/-
    + / =    increase active threshold by its step
    -        decrease active threshold by its step
"""

import cv2
import numpy as np
import argparse
import os
import sys
import time
from dataclasses import dataclass
from utils import FPSCounter, draw_hud

# Disable MSMF hardware transforms — fixes the common -2147024809 frame-grab
# error on Windows without needing to fall back to DirectShow.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

# ─── TRACK STATES ─────────────────────────────────────────────────────────────
STATE_NEW = "new"
STATE_CONFIRMED = "confirmed"

_STATE_COLORS = {
    STATE_NEW:       (160, 160, 160),  # gray  — waiting to confirm
    STATE_CONFIRMED: (  0, 230,  80),  # green — counted in live total
}

# ─── CONFIG ───────────────────────────────────────────────────────────────────
DEFAULT_CONFIG: dict = {
    "mode": "auto",   # white | dark | green | color | auto

    # White background — dark objects on a bright surface
    "white_threshold": 220,   # brightness cutoff; pixels darker = object (0-255)
    "white_use_otsu": True,   # True = Otsu auto-threshold (recommended)

    # Green background (HSV, OpenCV 0-179 hue scale)
    "green_h_low":  35,
    "green_h_high": 85,
    "green_s_low":  40,
    "green_v_low":  40,

    # Dark background — bright/metallic objects on black mat
    "dark_threshold": 80,     # brightness cutoff; pixels brighter = object (0-255)
    "dark_use_otsu": True,    # True = Otsu auto-threshold (recommended)

    # Color mode — detect objects by their HSV color (OpenCV 0-179 hue scale)
    # Example presets:
    #   Red:    h_low=0  h_high=15  (or use wrap-around: h_low=165 h_high=179 + h_low=0 h_high=10)
    #   Orange: h_low=10 h_high=25
    #   Yellow: h_low=22 h_high=38
    #   Green:  h_low=35 h_high=85  (overlaps green bg mode)
    #   Blue:   h_low=100 h_high=130
    #   Purple: h_low=130 h_high=160
    "obj_h_low":  0,
    "obj_h_high": 15,
    "obj_s_low":  80,    # minimum saturation — filters out grays/whites
    "obj_s_high": 255,
    "obj_v_low":  60,    # minimum brightness — filters out very dark pixels
    "obj_v_high": 255,

    # Morphology
    "morph_open_kernel":  5,
    "morph_close_kernel": 7,
    "morph_iterations":   1,   # keep at 1 for small objects; 2 removes more noise but kills tiny blobs

    # Object area filter
    "min_area":    500,
    "max_area": 200_000,

    # Tracking
    "max_dist":      80,   # max centroid-to-centroid px distance for matching
    "confirm_frames": 3,   # frames visible before counted
    "lost_frames":   10,   # missed frames before track removed

    # I/O
    "cam": 0,
    "resolution": (640, 480),
    "show_debug": False,
    "show_bw": False,    # B key — grayscale live view (easier to spot objects)
}

# ─── THRESHOLD TUNING ─────────────────────────────────────────────────────────
# Ordered list of (cfg_key, step, lo_clamp, hi_clamp) per mode.
# Tab cycles through these; +/- adjusts the active one.
_TUNE_PARAMS: dict[str, list[tuple]] = {
    "white": [
        ("white_threshold", 10, 0, 255),
    ],
    "dark": [
        ("dark_threshold",  10, 0, 255),
    ],
    "green": [
        ("green_s_low",  5, 0, 254),
        ("green_h_low",  3, 0, 89),
        ("green_h_high", 3, 36, 179),
        ("green_v_low",  5, 0, 254),
    ],
    "color": [
        ("obj_h_low",  3, 0,  179),
        ("obj_h_high", 3, 1,  179),
        ("obj_s_low",  5, 0,  254),
        ("obj_s_high", 5, 1,  255),
        ("obj_v_low",  5, 0,  254),
        ("obj_v_high", 5, 1,  255),
    ],
    "auto": [],
}


# ─── TRACK ────────────────────────────────────────────────────────────────────
@dataclass
class Track:
    track_id: int
    centroid: tuple
    bbox: tuple = (0, 0, 0, 0)
    state: str = STATE_NEW
    age: int = 0
    missed: int = 0


# ─── CENTROID TRACKER ─────────────────────────────────────────────────────────
class CentroidTracker:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.tracks: dict[int, Track] = {}
        self._next_id = 0

    @property
    def live_count(self) -> int:
        return sum(1 for t in self.tracks.values() if t.state == STATE_CONFIRMED)

    def update(self, detections: list[dict], frame_h: int) -> list[Track]:
        active_ids = list(self.tracks.keys())
        det_centroids = [d["centroid"] for d in detections]
        det_bboxes    = [d["bbox"]     for d in detections]

        matched_tracks: set[int] = set()
        matched_dets:   set[int] = set()

        if active_ids and det_centroids:
            pairs = []
            for tid in active_ids:
                tc = self.tracks[tid].centroid
                for di, dc in enumerate(det_centroids):
                    dist = float(np.hypot(tc[0] - dc[0], tc[1] - dc[1]))
                    pairs.append((dist, tid, di))
            pairs.sort(key=lambda x: x[0])

            for dist, tid, di in pairs:
                if tid in matched_tracks or di in matched_dets:
                    continue
                if dist > self.cfg["max_dist"]:
                    break
                matched_tracks.add(tid)
                matched_dets.add(di)
                t = self.tracks[tid]
                t.centroid = det_centroids[di]
                t.bbox     = det_bboxes[di]
                t.age     += 1
                t.missed   = 0

        for tid in active_ids:
            if tid not in matched_tracks:
                self.tracks[tid].missed += 1

        for di, dc in enumerate(det_centroids):
            if di not in matched_dets:
                tid = self._next_id
                self._next_id += 1
                self.tracks[tid] = Track(track_id=tid, centroid=dc, bbox=det_bboxes[di])

        to_remove = [
            tid for tid, t in self.tracks.items()
            if t.missed >= self.cfg["lost_frames"]
        ]
        for tid in to_remove:
            del self.tracks[tid]

        for track in self.tracks.values():
            self._update_state(track, frame_h)

        return list(self.tracks.values())

    def _update_state(self, track: Track, frame_h: int) -> None:
        if track.state == STATE_NEW and track.age >= self.cfg["confirm_frames"]:
            track.state = STATE_CONFIRMED


# ─── BACKGROUND SEGMENTATION ──────────────────────────────────────────────────
def segment_white(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Dark objects on a white/bright surface → foreground mask."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if cfg["white_use_otsu"]:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(gray, cfg["white_threshold"], 255, cv2.THRESH_BINARY_INV)
    return mask


def segment_green(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Objects on a green-screen background → foreground mask (non-green pixels)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([cfg["green_h_low"],  cfg["green_s_low"], cfg["green_v_low"]])
    upper = np.array([cfg["green_h_high"], 255,                255            ])
    return cv2.bitwise_not(cv2.inRange(hsv, lower, upper))


def segment_dark(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Bright/metallic objects on a dark background → foreground mask."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if cfg["dark_use_otsu"]:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(gray, cfg["dark_threshold"], 255, cv2.THRESH_BINARY)
    return mask


def segment_color(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Objects matching the configured HSV color range → foreground mask.

    Handles hue wrap-around automatically when obj_h_low > obj_h_high
    (e.g. red spans hue ~170-179 and 0-10).
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h_lo, h_hi = cfg["obj_h_low"], cfg["obj_h_high"]
    s_lo, s_hi = cfg["obj_s_low"], cfg["obj_s_high"]
    v_lo, v_hi = cfg["obj_v_low"], cfg["obj_v_high"]

    if h_lo <= h_hi:
        lower = np.array([h_lo, s_lo, v_lo])
        upper = np.array([h_hi, s_hi, v_hi])
        return cv2.inRange(hsv, lower, upper)

    # Hue wrap-around: split into two sub-ranges and OR them
    mask_a = cv2.inRange(hsv,
                         np.array([0,    s_lo, v_lo]),
                         np.array([h_hi, s_hi, v_hi]))
    mask_b = cv2.inRange(hsv,
                         np.array([h_lo, s_lo, v_lo]),
                         np.array([179,  s_hi, v_hi]))
    return cv2.bitwise_or(mask_a, mask_b)


def auto_segment(frame: np.ndarray, cfg: dict) -> tuple[np.ndarray, str]:
    """Detect background type from corner samples, then apply the right segmenter."""
    h, w = frame.shape[:2]
    margin = max(int(min(h, w) * 0.05), 5)

    corners = np.vstack([
        frame[:margin,   :margin  ].reshape(-1, 3),
        frame[:margin,   -margin: ].reshape(-1, 3),
        frame[-margin:,  :margin  ].reshape(-1, 3),
        frame[-margin:,  -margin: ].reshape(-1, 3),
    ])
    hsv_c = cv2.cvtColor(corners.reshape(1, -1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    mean_h = float(np.mean(hsv_c[:, 0]))
    mean_s = float(np.mean(hsv_c[:, 1]))
    mean_v = float(np.mean(hsv_c[:, 2]))

    if cfg["green_h_low"] <= mean_h <= cfg["green_h_high"] and mean_s > 50:
        return segment_green(frame, cfg), "green"
    if mean_v > 180 and mean_s < 50:
        return segment_white(frame, cfg), "white"
    if mean_v < 80:
        return segment_dark(frame, cfg), "dark"

    # Ratio fallback: try all three and pick the one with the sanest fg ratio
    white_mask = segment_white(frame, cfg)
    green_mask = segment_green(frame, cfg)
    dark_mask  = segment_dark(frame, cfg)
    total = h * w
    ratios = {
        "white": cv2.countNonZero(white_mask) / total,
        "green": cv2.countNonZero(green_mask) / total,
        "dark":  cv2.countNonZero(dark_mask)  / total,
    }
    masks = {"white": white_mask, "green": green_mask, "dark": dark_mask}
    valid = {k: v for k, v in ratios.items() if 0.005 < v < 0.70}
    if len(valid) == 1:
        name = next(iter(valid))
        return masks[name], name
    if valid:
        name = min(valid, key=lambda k: valid[k])
        return masks[name], name
    return white_mask, "white"


def get_mask(frame: np.ndarray, cfg: dict) -> tuple[np.ndarray, str]:
    mode = cfg["mode"]
    if mode == "white":
        return segment_white(frame, cfg), "white"
    if mode == "green":
        return segment_green(frame, cfg), "green"
    if mode == "dark":
        return segment_dark(frame, cfg), "dark"
    if mode == "color":
        return segment_color(frame, cfg), "color"
    return auto_segment(frame, cfg)


def clean_mask(mask: np.ndarray, cfg: dict) -> np.ndarray:
    ok = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["morph_open_kernel"],) * 2)
    ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["morph_close_kernel"],) * 2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  ok, iterations=cfg.get("morph_iterations", 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ck, iterations=cfg.get("morph_iterations", 1))
    return mask


# ─── OBJECT DETECTION ─────────────────────────────────────────────────────────
def detect_objects(mask: np.ndarray, cfg: dict) -> list[dict]:
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if cfg["min_area"] <= area <= cfg["max_area"]:
            out.append({
                "centroid": (int(centroids[i][0]), int(centroids[i][1])),
                "area": area,
                "bbox": (
                    int(stats[i, cv2.CC_STAT_LEFT]),
                    int(stats[i, cv2.CC_STAT_TOP]),
                    int(stats[i, cv2.CC_STAT_WIDTH]),
                    int(stats[i, cv2.CC_STAT_HEIGHT]),
                ),
            })
    return out


# ─── VISUALIZATION ────────────────────────────────────────────────────────────
def draw_tracks(frame: np.ndarray, tracks: list[Track]) -> None:
    for t in tracks:
        cx, cy = t.centroid
        x, y, w, h = t.bbox
        color = _STATE_COLORS.get(t.state, (255, 255, 255))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.circle(frame, (cx, cy), 5, color, -1)
        label = f"#{t.track_id} {t.state[0].upper()}"
        cv2.putText(frame, label, (cx - 18, cy - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)


def _panel_label(img: np.ndarray, text: str) -> np.ndarray:
    """Return a copy of img with a small label in the top-left corner."""
    out = img.copy()
    tw = len(text) * 9 + 10
    cv2.rectangle(out, (0, 0), (tw, 22), (0, 0, 0), -1)
    cv2.putText(out, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 220, 60), 1)
    return out


def build_debug_panel(
    frame: np.ndarray,
    raw_mask: np.ndarray,
    clean: np.ndarray,
    tracks: list[Track],
) -> np.ndarray:
    """Return a 4-panel BGR image: original | raw mask | clean mask | detections."""
    det_frame = frame.copy()
    draw_tracks(det_frame, tracks)

    raw_bgr   = cv2.cvtColor(raw_mask, cv2.COLOR_GRAY2BGR)
    clean_bgr = cv2.cvtColor(clean,    cv2.COLOR_GRAY2BGR)

    top    = np.hstack([_panel_label(frame,     "Original"),
                        _panel_label(raw_bgr,   "Raw mask")])
    bottom = np.hstack([_panel_label(clean_bgr, "Clean mask"),
                        _panel_label(det_frame, "Detections")])
    return np.vstack([top, bottom])


# ─── THRESHOLD HUD HELPERS ────────────────────────────────────────────────────
def _threshold_text(cfg: dict, mode: str) -> str:
    """One-line summary of the active thresholds for the given mode."""
    if mode == "white":
        if cfg["white_use_otsu"]:
            return f"Otsu (auto)  fixed={cfg['white_threshold']}"
        return f"thresh={cfg['white_threshold']} (fixed)"
    if mode == "green":
        return (f"H={cfg['green_h_low']}-{cfg['green_h_high']}  "
                f"S>={cfg['green_s_low']}  V>={cfg['green_v_low']}")
    if mode == "dark":
        if cfg["dark_use_otsu"]:
            return f"Otsu (auto)  fixed={cfg['dark_threshold']}"
        return f"thresh={cfg['dark_threshold']} (fixed)"
    if mode == "color":
        return (f"H={cfg['obj_h_low']}-{cfg['obj_h_high']}  "
                f"S={cfg['obj_s_low']}-{cfg['obj_s_high']}  "
                f"V={cfg['obj_v_low']}-{cfg['obj_v_high']}")
    return ""


def _tune_text(cfg: dict, mode: str, tune_idx: int) -> str:
    """Label showing which param is selected for +/- tuning."""
    params = _TUNE_PARAMS.get(mode, [])
    if not params:
        return ""
    key, step, lo, hi = params[tune_idx % len(params)]
    val = cfg[key]
    total = len(params)
    return f"{key}={val}  (step={step}  range={lo}-{hi})  [{tune_idx % total + 1}/{total}]"


# ─── CAMERA OPEN ─────────────────────────────────────────────────────────────
# DSHOW first: MSMF's failed open can leave the device handle locked,
# which then blocks DSHOW on the next attempt.
_CAP_BACKENDS: list[tuple[int, str]] = [
    (cv2.CAP_DSHOW, "DSHOW"),
    (cv2.CAP_MSMF,  "MSMF"),
    (cv2.CAP_ANY,   "ANY"),
]


def _try_open(idx: int, w: int, h: int, backend: int) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(idx, backend)
    if not cap.isOpened():
        cap.release()
        time.sleep(0.1)   # let the OS release the handle before next attempt
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    ret, _ = cap.read()
    if ret:
        return cap
    cap.release()
    time.sleep(0.1)
    return None


def open_camera(idx: int, resolution: tuple) -> tuple[cv2.VideoCapture, int, str]:
    """Open a working camera.

    Tries each backend for the requested index, then scans indices 0-4 if the
    requested one fails entirely.  Returns (cap, actual_index, backend_name).
    Exits the process if nothing works.
    """
    w, h = resolution
    for backend, name in _CAP_BACKENDS:
        cap = _try_open(idx, w, h, backend)
        if cap:
            return cap, idx, name

    # Requested index failed — auto-scan nearby indices
    print(f"[WARN] Camera {idx} not working, scanning 0-4…")
    for scan in range(5):
        if scan == idx:
            continue
        for backend, name in _CAP_BACKENDS:
            cap = _try_open(scan, w, h, backend)
            if cap:
                print(f"[INFO] Using camera {scan} via {name}")
                return cap, scan, name

    sys.exit(
        "[ERROR] No working camera found on indices 0-4.\n"
        "        Connect a camera or specify --cam N."
    )


# ─── MAIN LOOP ────────────────────────────────────────────────────────────────
_MAX_CONSECUTIVE_FAILS = 30   # re-open camera after this many successive bad frames


def run(cfg: dict) -> None:
    cap, actual_cam, backend = open_camera(cfg["cam"], cfg["resolution"])

    tracker  = CentroidTracker(cfg)
    fps_ctr  = FPSCounter()
    tune_idx = 0
    fails    = 0

    print("[INFO] Webcam counter started.")
    print(f"       Mode: {cfg['mode'].upper()}  |  Camera: {actual_cam} ({backend})")
    print("       Press Q/ESC to quit.")
    print("       D=debug  W=white  G=green  K=dark  C=color  A=auto")
    print("       Tab=cycle tune param  + / - = adjust threshold")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                fails += 1
                if fails >= _MAX_CONSECUTIVE_FAILS:
                    print("[WARN] Too many failures — re-opening camera…")
                    cap.release()
                    cap, actual_cam, backend = open_camera(actual_cam, cfg["resolution"])
                    fails = 0
                continue
            fails = 0

            fps_ctr.tick()
            fh = frame.shape[0]

            raw_mask, active_mode = get_mask(frame, cfg)
            clean                 = clean_mask(raw_mask, cfg)
            detections            = detect_objects(clean, cfg)
            tracks                = tracker.update(detections, fh)

            t_text  = _threshold_text(cfg, active_mode)
            params  = _TUNE_PARAMS.get(active_mode, [])
            tu_text = _tune_text(cfg, active_mode, tune_idx) if params else ""

            if cfg["show_bw"]:
                gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                _, binary = cv2.threshold(gray, 0, 255,
                                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                display = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
            else:
                display = frame.copy()
            draw_tracks(display, tracks)
            draw_hud(display, fps_ctr.fps, len(tracks), tracker.live_count,
                     active_mode, t_text, tu_text)

            cv2.imshow("Webcam Counter — press Q to quit", display)

            if cfg["show_debug"]:
                panel = build_debug_panel(frame, raw_mask, clean, tracks)
                cv2.imshow("Debug view", cv2.resize(panel, None, fx=0.5, fy=0.5))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break

            elif key == ord('d'):
                cfg["show_debug"] = not cfg["show_debug"]
                if not cfg["show_debug"]:
                    cv2.destroyWindow("Debug view")

            elif key == ord('b'):
                cfg["show_bw"] = not cfg["show_bw"]
                state = "ON" if cfg["show_bw"] else "OFF"
                print(f"[INFO] B&W view {state}.")

            elif key == ord('w'):
                cfg["mode"] = "white";  tune_idx = 0
                print("[INFO] Switched to WHITE mode.")
            elif key == ord('g'):
                cfg["mode"] = "green";  tune_idx = 0
                print("[INFO] Switched to GREEN mode.")
            elif key == ord('k'):
                cfg["mode"] = "dark";   tune_idx = 0
                print("[INFO] Switched to DARK mode.")
            elif key == ord('c'):
                cfg["mode"] = "color";  tune_idx = 0
                print("[INFO] Switched to COLOR mode.")
            elif key == ord('a'):
                cfg["mode"] = "auto";   tune_idx = 0
                print("[INFO] Switched to AUTO mode.")

            elif key == ord('\t'):
                p = _TUNE_PARAMS.get(cfg["mode"], [])
                if p:
                    tune_idx = (tune_idx + 1) % len(p)
                    print(f"[TUNE] Now adjusting: {p[tune_idx % len(p)][0]}")

            elif key in (ord('+'), ord('=')):
                p = _TUNE_PARAMS.get(cfg["mode"], [])
                if p:
                    k, step, lo, hi = p[tune_idx % len(p)]
                    cfg[k] = min(hi, cfg[k] + step)
                    print(f"[TUNE] {k} = {cfg[k]}")

            elif key == ord('-'):
                p = _TUNE_PARAMS.get(cfg["mode"], [])
                if p:
                    k, step, lo, hi = p[tune_idx % len(p)]
                    cfg[k] = max(lo, cfg[k] - step)
                    print(f"[TUNE] {k} = {cfg[k]}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n[DONE] Final count: {tracker.live_count}")


# ─── CLI ──────────────────────────────────────────────────────────────────────
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Real-time webcam object counter — color/brightness segmentation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode",
                   choices=["white", "green", "dark", "color", "auto"],
                   default="auto",
                   help="Segmentation mode")
    p.add_argument("--cam", type=int, default=0, help="Camera index")

    bg = p.add_argument_group("white / dark background")
    bg.add_argument("--white-threshold",  type=int, default=220,
                    help="Brightness cutoff for white-bg mode (lower = detect darker objects)")
    bg.add_argument("--no-otsu", action="store_true",
                    help="Use fixed --white-threshold instead of Otsu")
    bg.add_argument("--dark-threshold",   type=int, default=80,
                    help="Brightness cutoff for dark-bg mode (higher = detect only brighter objects)")
    bg.add_argument("--dark-no-otsu",     action="store_true",
                    help="Use fixed --dark-threshold instead of Otsu in dark mode")

    grn = p.add_argument_group("green background (HSV, 0-179 hue scale)")
    grn.add_argument("--green-h-low",   type=int, default=35)
    grn.add_argument("--green-h-high",  type=int, default=85)
    grn.add_argument("--green-s-low",   type=int, default=40,
                     help="Minimum saturation for background green")
    grn.add_argument("--green-v-low",   type=int, default=40,
                     help="Minimum brightness for background green")

    col = p.add_argument_group("color mode — object HSV range (OpenCV 0-179 hue)")
    col.add_argument("--obj-h-low",  type=int, default=0,
                     help="Object hue lower bound (0-179). Set > obj-h-high for red wrap-around.")
    col.add_argument("--obj-h-high", type=int, default=15,
                     help="Object hue upper bound (0-179)")
    col.add_argument("--obj-s-low",  type=int, default=80,
                     help="Object saturation lower bound (filters grays/whites)")
    col.add_argument("--obj-s-high", type=int, default=255)
    col.add_argument("--obj-v-low",  type=int, default=60,
                     help="Object brightness lower bound (filters dark areas)")
    col.add_argument("--obj-v-high", type=int, default=255)

    morph = p.add_argument_group("morphology")
    morph.add_argument("--morph-open",       type=int, default=5)
    morph.add_argument("--morph-close",      type=int, default=7)
    morph.add_argument("--morph-iterations", type=int, default=1,
                       help="Morphology open/close iteration count (1=small objects, 2=more noise removal)")
    morph.add_argument("--min-area",         type=int, default=500)
    morph.add_argument("--max-area",         type=int, default=200_000)

    track = p.add_argument_group("tracking")
    track.add_argument("--max-dist",       type=int, default=80)
    track.add_argument("--confirm-frames", type=int, default=3)
    track.add_argument("--lost-frames",    type=int, default=10)

    disp = p.add_argument_group("display")
    disp.add_argument("--debug",  action="store_true",
                      help="Show 4-panel debug window (original/raw/clean/detections)")
    disp.add_argument("--width",  type=int, default=640)
    disp.add_argument("--height", type=int, default=480)
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    cfg = DEFAULT_CONFIG.copy()
    cfg.update({
        "mode":               args.mode,
        "cam":                args.cam,
        "white_threshold":    args.white_threshold,
        "white_use_otsu":     not args.no_otsu,
        "green_h_low":        args.green_h_low,
        "green_h_high":       args.green_h_high,
        "green_s_low":        args.green_s_low,
        "green_v_low":        args.green_v_low,
        "dark_threshold":     args.dark_threshold,
        "dark_use_otsu":      not args.dark_no_otsu,
        "obj_h_low":          args.obj_h_low,
        "obj_h_high":         args.obj_h_high,
        "obj_s_low":          args.obj_s_low,
        "obj_s_high":         args.obj_s_high,
        "obj_v_low":          args.obj_v_low,
        "obj_v_high":         args.obj_v_high,
        "morph_open_kernel":  args.morph_open,
        "morph_close_kernel": args.morph_close,
        "morph_iterations":   args.morph_iterations,
        "min_area":           args.min_area,
        "max_area":           args.max_area,
        "max_dist":           args.max_dist,
        "confirm_frames":     args.confirm_frames,
        "lost_frames":        args.lost_frames,
        "show_debug":         args.debug,
        "resolution":         (args.width, args.height),
    })
    run(cfg)
