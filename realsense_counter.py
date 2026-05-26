"""
Real-time object counting with Intel RealSense depth camera.

Extends webcam_counter.py with a 'depth' segmentation mode that isolates objects
by their distance from the camera, using the RealSense depth stream.
All existing RGB modes (white / dark / green / color / auto) continue to work
on the color stream.

Depth mode advantages for industrial setups
-------------------------------------------
  - Objects on a conveyor or tray at a known distance are reliably separated
    from the background even when colors are similar.
  - Set near/far bounds (mm) around your counting surface.
  - Optionally fuse depth + color masks for highest accuracy.

Requirements
------------
    pip install pyrealsense2

Usage:
    python realsense_counter.py                          # auto mode
    python realsense_counter.py --mode depth \\
        --depth-near 300 --depth-far 600                 # objects 30–60 cm away
    python realsense_counter.py --mode white             # RGB mode as before
    python realsense_counter.py --mode depth \\
        --depth-near 250 --depth-far 500 --fuse white   # depth AND white-mask fusion
    python realsense_counter.py --debug                  # 4-panel debug window

Keyboard controls:
    Q / ESC  quit
    D        toggle 4-panel debug window
    Z        switch to depth mode
    W        white  G=green  K=dark  C=color  A=auto
    Tab      cycle which threshold to tune
    + / =    increase active threshold
    -        decrease active threshold
"""

import cv2
import numpy as np
import argparse
import sys

try:
    import pyrealsense2 as rs
    _RS_AVAILABLE = True
except ImportError:
    _RS_AVAILABLE = False

from utils import FPSCounter, draw_hud
from webcam_counter import (
    DEFAULT_CONFIG,
    CentroidTracker,
    get_mask,
    clean_mask,
    detect_objects,
    draw_tracks,
    _panel_label,
    _threshold_text,
    _TUNE_PARAMS,
    segment_white,
    segment_green,
    segment_dark,
    segment_color,
)

# ─── REALSENSE CONFIG ─────────────────────────────────────────────────────────
RS_DEFAULT_CONFIG: dict = {
    **DEFAULT_CONFIG,
    "mode": "depth",

    # Depth mode — distance slab (mm) that counts as foreground
    # D4xx cameras report depth in millimetres.
    "depth_near_mm": 300,   # objects closer than this are ignored (hand occlusion etc.)
    "depth_far_mm":  700,   # objects farther than this are ignored (background)

    # Optional second-pass mask to AND with depth mask.
    # Set to None to disable, or "white" / "dark" / "green" / "color".
    "depth_fuse_mode": None,

    # Align depth frame to color frame viewport (always recommended)
    "depth_align": True,
}

# Tuneable parameters — extends the RGB mode table with depth-specific params.
RS_TUNE_PARAMS: dict[str, list[tuple]] = {
    **_TUNE_PARAMS,
    "depth": [
        ("depth_near_mm", 20, 50,   3000),
        ("depth_far_mm",  20, 100,  5000),
    ],
}


# ─── DEPTH SEGMENTATION ───────────────────────────────────────────────────────
def segment_depth(depth_image: np.ndarray, cfg: dict) -> np.ndarray:
    """Objects within [depth_near_mm, depth_far_mm] → foreground mask (uint8).

    depth_image — uint16 array where each pixel is distance in mm.
                  Zero means the sensor returned no depth (invalid pixel).
    """
    near = cfg["depth_near_mm"]
    far  = cfg["depth_far_mm"]
    valid = (depth_image > near) & (depth_image < far) & (depth_image != 0)
    return valid.astype(np.uint8) * 255


def fuse_masks(mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """AND two binary masks — pixel must be foreground in both to survive."""
    return cv2.bitwise_and(mask_a, mask_b)


def colorize_depth(depth_image: np.ndarray, near_mm: int, far_mm: int) -> np.ndarray:
    """Return a BGR colorized version of the depth image.

    Only pixels inside [near_mm, far_mm] are coloured; the rest are black.
    Uses COLORMAP_TURBO: blue=near, red=far, black=outside range or invalid.
    """
    roi = np.zeros_like(depth_image, dtype=np.float32)
    valid = (depth_image > near_mm) & (depth_image < far_mm) & (depth_image != 0)
    roi[valid] = (depth_image[valid] - near_mm) / max(far_mm - near_mm, 1)
    roi_u8 = (roi * 255).clip(0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(roi_u8, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


# ─── DEBUG PANEL ──────────────────────────────────────────────────────────────
def build_rs_debug_panel(
    color_frame: np.ndarray,
    depth_image: np.ndarray,
    near_mm: int,
    far_mm: int,
    clean: np.ndarray,
    tracks: list,
) -> np.ndarray:
    """4-panel BGR image: Color | Depth colourmap | Clean mask | Detections."""
    det_frame = color_frame.copy()
    draw_tracks(det_frame, tracks)

    depth_vis = colorize_depth(depth_image, near_mm, far_mm)
    # Resize depth to match color frame if they differ
    if depth_vis.shape[:2] != color_frame.shape[:2]:
        depth_vis = cv2.resize(depth_vis, (color_frame.shape[1], color_frame.shape[0]))

    clean_bgr = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)

    top    = np.hstack([_panel_label(color_frame, "Color"),
                        _panel_label(depth_vis,   "Depth")])
    bottom = np.hstack([_panel_label(clean_bgr,   "Clean mask"),
                        _panel_label(det_frame,   "Detections")])
    return np.vstack([top, bottom])


# ─── THRESHOLD / TUNE HUD ─────────────────────────────────────────────────────
def _rs_threshold_text(cfg: dict, mode: str) -> str:
    if mode == "depth":
        fuse = cfg.get("depth_fuse_mode")
        fuse_str = f"  +fuse={fuse}" if fuse else ""
        return (f"near={cfg['depth_near_mm']}mm  "
                f"far={cfg['depth_far_mm']}mm{fuse_str}")
    return _threshold_text(cfg, mode)


def _rs_tune_text(cfg: dict, mode: str, tune_idx: int) -> str:
    params = RS_TUNE_PARAMS.get(mode, [])
    if not params:
        return ""
    key, step, lo, hi = params[tune_idx % len(params)]
    val = cfg[key]
    total = len(params)
    return f"{key}={val}  (step={step}  range={lo}-{hi})  [{tune_idx % total + 1}/{total}]"


# ─── MAIN LOOP ────────────────────────────────────────────────────────────────
def run(cfg: dict) -> None:
    if not _RS_AVAILABLE:
        sys.exit(
            "[ERROR] pyrealsense2 is not installed.\n"
            "        Run: pip install pyrealsense2\n"
            "        Intel RealSense SDK 2.0 must also be installed."
        )

    pipeline = rs.pipeline()
    rs_cfg   = rs.config()
    w, h     = cfg["resolution"]

    rs_cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, 30)
    rs_cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16,  30)

    try:
        profile = pipeline.start(rs_cfg)
    except RuntimeError as exc:
        sys.exit(f"[ERROR] Could not start RealSense pipeline: {exc}\n"
                 "        Check that the camera is connected and not used by another process.")

    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale  = depth_sensor.get_depth_scale()   # metres per unit (usually 0.001)

    align_to_color = rs.align(rs.stream.color) if cfg["depth_align"] else None

    tracker  = CentroidTracker(cfg)
    fps_ctr  = FPSCounter()
    tune_idx = 0

    print("[INFO] RealSense counter started.")
    print(f"       Mode: {cfg['mode'].upper()}  |  Depth scale: {depth_scale:.6f} m/unit")
    print(f"       Resolution: {w}×{h}")
    print("       Press Q/ESC to quit.")
    print("       D=debug  Z=depth  W=white  G=green  K=dark  C=color  A=auto")
    print("       Tab=cycle tune param  + / - = adjust threshold")

    try:
        while True:
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            if align_to_color:
                frames = align_to_color.process(frames)

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            frame       = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())  # uint16, mm
            fh          = frame.shape[0]

            fps_ctr.tick()

            active_mode = cfg["mode"]
            if active_mode == "depth":
                raw_mask = segment_depth(depth_image, cfg)
                fuse_mode = cfg.get("depth_fuse_mode")
                if fuse_mode:
                    rgb_mask, _ = get_mask(frame, {**cfg, "mode": fuse_mode})
                    raw_mask = fuse_masks(raw_mask, rgb_mask)
            else:
                raw_mask, active_mode = get_mask(frame, cfg)

            clean      = clean_mask(raw_mask, cfg)
            detections = detect_objects(clean, cfg)
            tracks     = tracker.update(detections, fh)

            t_text  = _rs_threshold_text(cfg, active_mode)
            tu_text = _rs_tune_text(cfg, active_mode, tune_idx)

            display = frame.copy()
            draw_tracks(display, tracks)
            draw_hud(display, fps_ctr.fps, len(tracks), tracker.live_count,
                     active_mode, t_text, tu_text)

            cv2.imshow("RealSense Counter — press Q to quit", display)

            if cfg["show_debug"]:
                panel = build_rs_debug_panel(
                    frame, depth_image,
                    cfg["depth_near_mm"], cfg["depth_far_mm"],
                    clean, tracks,
                )
                cv2.imshow("Debug view", cv2.resize(panel, None, fx=0.5, fy=0.5))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break

            elif key == ord('d'):
                cfg["show_debug"] = not cfg["show_debug"]
                if not cfg["show_debug"]:
                    cv2.destroyWindow("Debug view")

            elif key == ord('z'):
                cfg["mode"] = "depth"; tune_idx = 0
                print("[INFO] Switched to DEPTH mode.")
            elif key == ord('w'):
                cfg["mode"] = "white"; tune_idx = 0
                print("[INFO] Switched to WHITE mode.")
            elif key == ord('g'):
                cfg["mode"] = "green"; tune_idx = 0
                print("[INFO] Switched to GREEN mode.")
            elif key == ord('k'):
                cfg["mode"] = "dark";  tune_idx = 0
                print("[INFO] Switched to DARK mode.")
            elif key == ord('c'):
                cfg["mode"] = "color"; tune_idx = 0
                print("[INFO] Switched to COLOR mode.")
            elif key == ord('a'):
                cfg["mode"] = "auto";  tune_idx = 0
                print("[INFO] Switched to AUTO mode.")

            elif key == ord('\t'):
                p = RS_TUNE_PARAMS.get(cfg["mode"], [])
                if p:
                    tune_idx = (tune_idx + 1) % len(p)
                    print(f"[TUNE] Now adjusting: {p[tune_idx % len(p)][0]}")

            elif key in (ord('+'), ord('=')):
                p = RS_TUNE_PARAMS.get(cfg["mode"], [])
                if p:
                    k, step, lo, hi = p[tune_idx % len(p)]
                    cfg[k] = min(hi, cfg[k] + step)
                    print(f"[TUNE] {k} = {cfg[k]}")

            elif key == ord('-'):
                p = RS_TUNE_PARAMS.get(cfg["mode"], [])
                if p:
                    k, step, lo, hi = p[tune_idx % len(p)]
                    cfg[k] = max(lo, cfg[k] - step)
                    print(f"[TUNE] {k} = {cfg[k]}")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print(f"\n[DONE] Final count: {tracker.live_count}")


# ─── CLI ──────────────────────────────────────────────────────────────────────
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Real-time object counter with Intel RealSense depth camera",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode",
                   choices=["depth", "white", "dark", "green", "color", "auto"],
                   default="depth")
    p.add_argument("--cam", type=int, default=0,
                   help="RealSense device index (0 = first connected)")

    dep = p.add_argument_group("depth mode")
    dep.add_argument("--depth-near", type=int, default=300,
                     help="Near clipping distance in mm (objects closer are ignored)")
    dep.add_argument("--depth-far",  type=int, default=700,
                     help="Far clipping distance in mm (objects farther are ignored)")
    dep.add_argument("--fuse",
                     choices=["white", "dark", "green", "color"],
                     default=None,
                     help="RGB mode to AND with depth mask for higher precision")
    dep.add_argument("--no-align", action="store_true",
                     help="Skip depth-to-color alignment (faster but misaligned)")

    bg = p.add_argument_group("white / dark background")
    bg.add_argument("--white-threshold",  type=int, default=220)
    bg.add_argument("--no-otsu",          action="store_true")
    bg.add_argument("--dark-threshold",   type=int, default=80)
    bg.add_argument("--dark-no-otsu",     action="store_true")

    grn = p.add_argument_group("green background")
    grn.add_argument("--green-h-low",  type=int, default=35)
    grn.add_argument("--green-h-high", type=int, default=85)
    grn.add_argument("--green-s-low",  type=int, default=40)
    grn.add_argument("--green-v-low",  type=int, default=40)

    col = p.add_argument_group("color mode — object HSV range")
    col.add_argument("--obj-h-low",  type=int, default=0)
    col.add_argument("--obj-h-high", type=int, default=15)
    col.add_argument("--obj-s-low",  type=int, default=80)
    col.add_argument("--obj-s-high", type=int, default=255)
    col.add_argument("--obj-v-low",  type=int, default=60)
    col.add_argument("--obj-v-high", type=int, default=255)

    morph = p.add_argument_group("morphology / filtering")
    morph.add_argument("--morph-open",  type=int, default=5)
    morph.add_argument("--morph-close", type=int, default=7)
    morph.add_argument("--min-area",    type=int, default=500)
    morph.add_argument("--max-area",    type=int, default=200_000)

    track = p.add_argument_group("tracking")
    track.add_argument("--max-dist",       type=int, default=80)
    track.add_argument("--confirm-frames", type=int, default=3)
    track.add_argument("--lost-frames",    type=int, default=10)

    disp = p.add_argument_group("display")
    disp.add_argument("--debug",  action="store_true",
                      help="Show 4-panel debug window (color/depth/clean/detections)")
    disp.add_argument("--width",  type=int, default=640)
    disp.add_argument("--height", type=int, default=480)
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    cfg = RS_DEFAULT_CONFIG.copy()
    cfg.update({
        "mode":               args.mode,
        "cam":                args.cam,
        "depth_near_mm":      args.depth_near,
        "depth_far_mm":       args.depth_far,
        "depth_fuse_mode":    args.fuse,
        "depth_align":        not args.no_align,
        "white_threshold":    args.white_threshold,
        "white_use_otsu":     not args.no_otsu,
        "dark_threshold":     args.dark_threshold,
        "dark_use_otsu":      not args.dark_no_otsu,
        "green_h_low":        args.green_h_low,
        "green_h_high":       args.green_h_high,
        "green_s_low":        args.green_s_low,
        "green_v_low":        args.green_v_low,
        "obj_h_low":          args.obj_h_low,
        "obj_h_high":         args.obj_h_high,
        "obj_s_low":          args.obj_s_low,
        "obj_s_high":         args.obj_s_high,
        "obj_v_low":          args.obj_v_low,
        "obj_v_high":         args.obj_v_high,
        "morph_open_kernel":  args.morph_open,
        "morph_close_kernel": args.morph_close,
        "min_area":           args.min_area,
        "max_area":           args.max_area,
        "max_dist":           args.max_dist,
        "confirm_frames":     args.confirm_frames,
        "lost_frames":        args.lost_frames,
        "show_debug":         args.debug,
        "resolution":         (args.width, args.height),
    })
    run(cfg)
