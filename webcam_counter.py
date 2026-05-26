"""
Real-time webcam object counting pipeline.

Segments objects from white or green backgrounds and tracks them.
COUNT = number of confirmed objects visible right now.
  - Object appears  -> count goes up
  - Object disappears -> count goes down

Usage:
    python webcam_counter.py                     # auto background, default cam
    python webcam_counter.py --mode white        # white bg, dark objects
    python webcam_counter.py --mode green        # green bg, any object color
    python webcam_counter.py --mode dark         # dark bg, bright/metallic objects (zinc)
    python webcam_counter.py --cam 1             # camera index 1
    python webcam_counter.py --debug             # show raw/clean mask windows
    python webcam_counter.py --help              # full option list

Keyboard controls while running:
    Q / ESC  quit
    D        toggle debug windows
    W        switch to white mode
    G        switch to green mode
    A        switch to auto mode
"""

import cv2
import numpy as np
import argparse
import sys
from dataclasses import dataclass
from utils import FPSCounter, draw_hud

# ─── TRACK STATES ─────────────────────────────────────────────────────────────
STATE_NEW = "new"
STATE_CONFIRMED = "confirmed"

_STATE_COLORS = {
    STATE_NEW:       (160, 160, 160),  # gray  — waiting to confirm
    STATE_CONFIRMED: (  0, 230,  80),  # green — counted in live total
}

# ─── CONFIG ───────────────────────────────────────────────────────────────────
DEFAULT_CONFIG: dict = {
    "mode": "auto",          # white | green | dark | auto

    # White background — detects dark objects on bright surface
    "white_threshold": 220,
    "white_use_otsu": True,

    # Green background (HSV, OpenCV 0-179 hue scale)
    "green_h_low":  35,
    "green_h_high": 85,
    "green_s_low":  40,
    "green_v_low":  40,

    # Dark background — detects bright/metallic objects (white zinc, zinc flake)
    # Use a black/dark mat under your parts
    "dark_threshold": 80,    # pixels brighter than this = object (0-255)
    "dark_use_otsu": True,   # auto-compute best split (usually best)

    # Morphology
    "morph_open_kernel":  5,
    "morph_close_kernel": 7,

    # Object area filter
    "min_area":    500,
    "max_area": 200_000,

    # Tracking
    "max_dist":      80,   # max centroid-to-centroid distance for matching (px)
    "confirm_frames": 3,   # frames object must be visible before counted
    "lost_frames":   10,   # missed frames before track removed (count decrements)

    # I/O
    "cam": 0,
    "resolution": (640, 480),
    "show_debug": False,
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
        """Number of confirmed objects visible right now."""
        return sum(1 for t in self.tracks.values() if t.state == STATE_CONFIRMED)

    def update(self, detections: list[dict], frame_h: int) -> list[Track]:
        active_ids = list(self.tracks.keys())
        det_centroids = [d["centroid"] for d in detections]
        det_bboxes    = [d["bbox"]     for d in detections]

        matched_tracks: set[int] = set()
        matched_dets:   set[int] = set()

        # Greedy nearest-neighbor matching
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

        # Unmatched tracks → increment missed
        for tid in active_ids:
            if tid not in matched_tracks:
                self.tracks[tid].missed += 1

        # Unmatched detections → new tracks
        for di, dc in enumerate(det_centroids):
            if di not in matched_dets:
                tid = self._next_id
                self._next_id += 1
                self.tracks[tid] = Track(track_id=tid, centroid=dc, bbox=det_bboxes[di])

        # Update states; remove lost tracks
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
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if cfg["white_use_otsu"]:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(gray, cfg["white_threshold"], 255, cv2.THRESH_BINARY_INV)
    return mask


def segment_green(frame: np.ndarray, cfg: dict) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([cfg["green_h_low"],  cfg["green_s_low"], cfg["green_v_low"]])
    upper = np.array([cfg["green_h_high"], 255,                255            ])
    return cv2.bitwise_not(cv2.inRange(hsv, lower, upper))


def segment_dark(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Extract bright/metallic objects (white zinc, zinc flake) from a dark background.
    Use a black or dark-colored mat under the parts."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if cfg["dark_use_otsu"]:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(gray, cfg["dark_threshold"], 255, cv2.THRESH_BINARY)
    return mask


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

    # Corner-based primary detection
    if cfg["green_h_low"] <= mean_h <= cfg["green_h_high"] and mean_s > 50:
        return segment_green(frame, cfg), "green"
    if mean_v > 180 and mean_s < 50:
        return segment_white(frame, cfg), "white"
    if mean_v < 80:
        return segment_dark(frame, cfg), "dark"

    # Ratio fallback: pick whichever yields a sane foreground ratio (1%-70%)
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
        name = min(valid, key=lambda k: valid[k])  # fewest false positives
        return masks[name], name
    return white_mask, "white"  # absolute fallback


def get_mask(frame: np.ndarray, cfg: dict) -> tuple[np.ndarray, str]:
    mode = cfg["mode"]
    if mode == "white":
        return segment_white(frame, cfg), "white"
    if mode == "green":
        return segment_green(frame, cfg), "green"
    if mode == "dark":
        return segment_dark(frame, cfg), "dark"
    return auto_segment(frame, cfg)


def clean_mask(mask: np.ndarray, cfg: dict) -> np.ndarray:
    ok = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["morph_open_kernel"],) * 2)
    ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["morph_close_kernel"],) * 2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  ok, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ck, iterations=2)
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


# ─── MAIN LOOP ────────────────────────────────────────────────────────────────
def run(cfg: dict) -> None:
    cap = cv2.VideoCapture(cfg["cam"])
    w, h = cfg["resolution"]
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

    if not cap.isOpened():
        sys.exit("[ERROR] Cannot open camera. Try --cam 1 or check permissions.")

    tracker = CentroidTracker(cfg)
    fps_ctr = FPSCounter()
    active_mode = cfg["mode"]

    print("[INFO] Webcam counter started.")
    print(f"       Mode: {cfg['mode'].upper()}  |  Camera: {cfg['cam']}")
    print(f"       COUNT = confirmed visible objects (goes up/down in real time)")
    print("       Press Q/ESC to quit, D=debug, W=white, G=green, K=dark, A=auto mode.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Frame grab failed — retrying…")
                continue

            fps_ctr.tick()
            fh = frame.shape[0]

            raw_mask, active_mode = get_mask(frame, cfg)
            clean                 = clean_mask(raw_mask, cfg)
            detections            = detect_objects(clean, cfg)
            tracks                = tracker.update(detections, fh)

            display = frame.copy()
            draw_tracks(display, tracks)
            draw_hud(display, fps_ctr.fps, len(tracks), tracker.live_count, active_mode)

            cv2.imshow("Webcam Counter — press Q to quit", display)

            if cfg["show_debug"]:
                dbg = np.hstack([
                    cv2.cvtColor(raw_mask, cv2.COLOR_GRAY2BGR),
                    cv2.cvtColor(clean,    cv2.COLOR_GRAY2BGR),
                ])
                cv2.imshow("Debug: raw mask | clean mask", cv2.resize(dbg, None, fx=0.5, fy=0.5))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('d'):
                cfg["show_debug"] = not cfg["show_debug"]
                if not cfg["show_debug"]:
                    cv2.destroyWindow("Debug: raw mask | clean mask")
            elif key == ord('w'):
                cfg["mode"] = "white"
                print("[INFO] Switched to WHITE mode.")
            elif key == ord('g'):
                cfg["mode"] = "green"
                print("[INFO] Switched to GREEN mode.")
            elif key == ord('k'):
                cfg["mode"] = "dark"
                print("[INFO] Switched to DARK mode (bright/metallic objects).")
            elif key == ord('a'):
                cfg["mode"] = "auto"
                print("[INFO] Switched to AUTO mode.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n[DONE] Final count: {tracker.live_count}")


# ─── CLI ──────────────────────────────────────────────────────────────────────
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Real-time webcam object counter (pixel-based, white/green bg)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", choices=["white", "green", "dark", "auto"], default="auto")
    p.add_argument("--cam",  type=int, default=0, help="Camera index")

    bg = p.add_argument_group("background")
    bg.add_argument("--white-threshold", type=int, default=220)
    bg.add_argument("--no-otsu", action="store_true", help="Use fixed threshold instead of Otsu")
    bg.add_argument("--green-h-low",   type=int, default=35)
    bg.add_argument("--green-h-high",  type=int, default=85)
    bg.add_argument("--green-s-low",   type=int, default=40)
    bg.add_argument("--green-v-low",   type=int, default=40)
    bg.add_argument("--dark-threshold", type=int, default=80,
                    help="Brightness cutoff for dark bg mode (0-255, default 80)")
    bg.add_argument("--dark-no-otsu", action="store_true",
                    help="Use fixed dark-threshold instead of Otsu in dark mode")

    morph = p.add_argument_group("morphology")
    morph.add_argument("--morph-open",  type=int, default=5)
    morph.add_argument("--morph-close", type=int, default=7)
    morph.add_argument("--min-area",    type=int, default=500)
    morph.add_argument("--max-area",    type=int, default=200_000)

    track = p.add_argument_group("tracking")
    track.add_argument("--max-dist",       type=int, default=80)
    track.add_argument("--confirm-frames", type=int, default=3,  help="Frames visible before counted")
    track.add_argument("--lost-frames",    type=int, default=10, help="Missed frames before count decrements")

    disp = p.add_argument_group("display / logging")
    disp.add_argument("--debug",  action="store_true", help="Show debug mask windows")
    disp.add_argument("--width",  type=int, default=640)
    disp.add_argument("--height",   type=int, default=480)
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    cfg = DEFAULT_CONFIG.copy()
    cfg.update({
        "mode":             args.mode,
        "cam":              args.cam,
        "white_threshold":  args.white_threshold,
        "white_use_otsu":   not args.no_otsu,
        "green_h_low":      args.green_h_low,
        "green_h_high":     args.green_h_high,
        "green_s_low":      args.green_s_low,
        "green_v_low":      args.green_v_low,
        "dark_threshold":   args.dark_threshold,
        "dark_use_otsu":    not args.dark_no_otsu,
        "morph_open_kernel":  args.morph_open,
        "morph_close_kernel": args.morph_close,
        "min_area":         args.min_area,
        "max_area":         args.max_area,
        "max_dist":         args.max_dist,
        "confirm_frames":   args.confirm_frames,
        "lost_frames":      args.lost_frames,
        "show_debug":       args.debug,
        "resolution":       (args.width, args.height),
    })
    run(cfg)
