"""
Acceptance tests for realsense_counter.py
All tests use synthetic NumPy frames — no RealSense hardware required.

Run:
    python test_realsense_counter.py

Exit code 0 = all pass, 1 = failures.

Synthetic depth images
----------------------
  - dtype  : uint16
  - units  : millimetres (same as Intel RealSense D4xx series)
  - 0      : invalid / no depth return (sensor blind spot, reflective surface, etc.)
"""

import cv2
import numpy as np
import sys
import time

from realsense_counter import (
    RS_DEFAULT_CONFIG,
    RS_TUNE_PARAMS,
    segment_depth,
    fuse_masks,
    colorize_depth,
    build_rs_debug_panel,
    _rs_threshold_text,
    _rs_tune_text,
)
from webcam_counter import (
    DEFAULT_CONFIG,
    CentroidTracker,
    segment_white,
    segment_green,
    segment_dark,
    segment_color,
    clean_mask,
    detect_objects,
)

# ── TEST HARNESS ──────────────────────────────────────────────────────────────
_errors: list[str] = []

def ok(label: str, detail: str = "") -> None:
    print(f"  [PASS] {label}" + (f"  ({detail})" if detail else ""))

def fail(label: str, detail: str = "") -> None:
    msg = f"  [FAIL] {label}" + (f"  ({detail})" if detail else "")
    print(msg)
    _errors.append(msg)

def check(label: str, cond: bool, detail: str = "") -> None:
    (ok if cond else fail)(label, detail)

def eq(label: str, got, expected) -> None:
    if got == expected:
        ok(label, f"{got!r}")
    else:
        fail(label, f"got={got!r}, expected={expected!r}")


# ── SYNTHETIC FRAME BUILDERS ──────────────────────────────────────────────────
def make_depth_frame(w=640, h=480, bg_mm=900, obj_mm=400, obj_size=60) -> np.ndarray:
    """uint16 depth image: uniform background at bg_mm, object at obj_mm in centre."""
    frame = np.full((h, w), bg_mm, dtype=np.uint16)
    cx, cy = w // 2, h // 2
    half = obj_size // 2
    frame[cy - half:cy + half, cx - half:cx + half] = obj_mm
    return frame


def make_depth_frame_with_invalid(w=640, h=480, obj_mm=400, obj_size=60) -> np.ndarray:
    """All background pixels are 0 (invalid/no return), object at obj_mm in centre."""
    frame = np.zeros((h, w), dtype=np.uint16)
    cx, cy = w // 2, h // 2
    half = obj_size // 2
    frame[cy - half:cy + half, cx - half:cx + half] = obj_mm
    return frame


def make_color_frame(w=640, h=480, bg=(240, 240, 240), obj_bgr=(50, 50, 50),
                     obj_size=60) -> np.ndarray:
    """BGR color frame with a dark object on a light background."""
    frame = np.full((h, w, 3), bg, dtype=np.uint8)
    cx, cy = w // 2, h // 2
    half = obj_size // 2
    frame[cy - half:cy + half, cx - half:cx + half] = obj_bgr
    return frame


def make_cfg(**overrides) -> dict:
    cfg = RS_DEFAULT_CONFIG.copy()
    cfg.update(overrides)
    return cfg


# ── DEPTH SEGMENTATION ────────────────────────────────────────────────────────
def test_depth_detects_object_in_range():
    print("\n-- Depth seg: object within near/far range is foreground --")
    cfg   = make_cfg(depth_near_mm=300, depth_far_mm=600)
    depth = make_depth_frame(obj_mm=450, bg_mm=900)
    mask  = segment_depth(depth, cfg)
    h, w  = depth.shape
    cx, cy = w // 2, h // 2

    check("center pixel (450mm) is foreground", int(mask[cy, cx]) > 0,
          f"depth={depth[cy,cx]} near=300 far=600")
    check("corner pixel (900mm) is background", int(mask[5, 5]) == 0,
          f"depth={depth[5,5]}")
    ratio = cv2.countNonZero(mask) / (h * w)
    check("fg ratio is sane (0%-5%)", 0 < ratio < 0.05, f"ratio={ratio:.3f}")


def test_depth_excludes_too_near():
    print("\n-- Depth seg: object closer than near_mm is background --")
    cfg   = make_cfg(depth_near_mm=300, depth_far_mm=600)
    depth = make_depth_frame(obj_mm=100, bg_mm=900)   # 10 cm — too close
    mask  = segment_depth(depth, cfg)
    h, w  = depth.shape
    cx, cy = w // 2, h // 2
    check("too-near object is background", int(mask[cy, cx]) == 0,
          f"depth={depth[cy,cx]}")


def test_depth_excludes_too_far():
    print("\n-- Depth seg: object farther than far_mm is background --")
    cfg   = make_cfg(depth_near_mm=300, depth_far_mm=600)
    depth = make_depth_frame(obj_mm=800, bg_mm=1200)  # both beyond far
    mask  = segment_depth(depth, cfg)
    total = np.prod(depth.shape)
    check("no foreground pixels beyond far", cv2.countNonZero(mask) == 0)


def test_depth_excludes_zero_pixels():
    print("\n-- Depth seg: zero-depth (invalid sensor return) is background --")
    cfg   = make_cfg(depth_near_mm=300, depth_far_mm=600)
    depth = make_depth_frame_with_invalid(obj_mm=450)
    mask  = segment_depth(depth, cfg)
    h, w  = depth.shape
    cx, cy = w // 2, h // 2
    check("valid object pixel is foreground",  int(mask[cy, cx]) > 0)
    check("zero (invalid) pixel is background", int(mask[5, 5]) == 0,
          f"raw={depth[5,5]}")


def test_depth_near_equals_far_yields_empty():
    print("\n-- Depth seg: near == far yields empty mask --")
    cfg   = make_cfg(depth_near_mm=500, depth_far_mm=500)
    depth = make_depth_frame(obj_mm=500, bg_mm=500)
    mask  = segment_depth(depth, cfg)
    check("near==far yields empty mask", cv2.countNonZero(mask) == 0)


def test_depth_full_frame_in_range():
    print("\n-- Depth seg: entire frame in range, all pixels foreground --")
    cfg   = make_cfg(depth_near_mm=300, depth_far_mm=600)
    depth = np.full((100, 100), 450, dtype=np.uint16)
    mask  = segment_depth(depth, cfg)
    total = 100 * 100
    check("all pixels foreground", cv2.countNonZero(mask) == total,
          f"nonzero={cv2.countNonZero(mask)}")


# ── MASK FUSION ───────────────────────────────────────────────────────────────
def test_fuse_masks_and_logic():
    print("\n-- Fuse masks: AND keeps only pixels in both masks --")
    a = np.zeros((100, 100), dtype=np.uint8)
    b = np.zeros((100, 100), dtype=np.uint8)
    a[20:80, 20:80] = 255  # large square
    b[40:60, 40:60] = 255  # small inner square
    result = fuse_masks(a, b)
    check("inner square is foreground", int(result[50, 50]) > 0)
    check("outer-only area is background", int(result[25, 25]) == 0)
    inner = cv2.countNonZero(result)
    expected = 20 * 20
    check("fused area equals inner square", inner == expected,
          f"got={inner}, expected={expected}")


def test_fuse_masks_no_overlap():
    print("\n-- Fuse masks: non-overlapping regions yield empty mask --")
    a = np.zeros((100, 100), dtype=np.uint8)
    b = np.zeros((100, 100), dtype=np.uint8)
    a[:50, :] = 255   # top half
    b[50:, :] = 255   # bottom half
    result = fuse_masks(a, b)
    check("no overlap yields empty mask", cv2.countNonZero(result) == 0)


def test_depth_color_fusion():
    print("\n-- Fuse masks: depth + white mask keeps object, drops background --")
    cfg   = make_cfg(depth_near_mm=300, depth_far_mm=600, min_area=100)
    # Depth: object at 450mm in centre, background at 900mm
    depth = make_depth_frame(obj_mm=450, bg_mm=900, obj_size=80)
    # Color: same position is dark (visible on white bg)
    color = make_color_frame(obj_bgr=(40, 40, 40), obj_size=80)

    depth_mask = segment_depth(depth, cfg)
    color_mask = segment_white(color, cfg)
    fused      = fuse_masks(depth_mask, color_mask)

    h, w = depth.shape
    cx, cy = w // 2, h // 2
    check("fused mask has object", int(fused[cy, cx]) > 0)

    clean = clean_mask(fused, cfg)
    dets  = detect_objects(clean, cfg)
    check("fused mask detects object", len(dets) >= 1, f"count={len(dets)}")


# ── COLORIZE DEPTH ────────────────────────────────────────────────────────────
def test_colorize_depth_shape():
    print("\n-- colorize_depth: output shape matches input --")
    depth = make_depth_frame(w=640, h=480, obj_mm=450)
    result = colorize_depth(depth, near_mm=300, far_mm=600)
    check("output is BGR (3 channels)", result.shape == (480, 640, 3),
          f"shape={result.shape}")


def test_colorize_depth_out_of_range_is_black():
    print("\n-- colorize_depth: pixels outside range are black --")
    depth = make_depth_frame(obj_mm=450, bg_mm=900)
    result = colorize_depth(depth, near_mm=300, far_mm=600)
    h, w = depth.shape
    # Background (900mm) is outside 300-600mm, should be black
    corner = result[5, 5]
    check("background pixel is black", int(np.sum(corner)) == 0,
          f"corner_pixel={corner.tolist()}")


def test_colorize_depth_in_range_not_black():
    print("\n-- colorize_depth: pixels inside range are coloured --")
    depth = make_depth_frame(obj_mm=450, bg_mm=900)
    result = colorize_depth(depth, near_mm=300, far_mm=600)
    h, w = depth.shape
    cx, cy = w // 2, h // 2
    center = result[cy, cx]
    check("object pixel is not black", int(np.sum(center)) > 0,
          f"center_pixel={center.tolist()}")


# ── DEBUG PANEL ───────────────────────────────────────────────────────────────
def test_build_rs_debug_panel_shape():
    print("\n-- build_rs_debug_panel: output is 2× height, 2× width --")
    color = make_color_frame(w=640, h=480)
    depth = make_depth_frame(w=640, h=480, obj_mm=450)
    cfg   = make_cfg(min_area=100)
    depth_mask = segment_depth(depth, cfg)
    clean      = clean_mask(depth_mask, cfg)
    panel = build_rs_debug_panel(color, depth, 300, 600, clean, [])
    eq("panel height", panel.shape[0], 480 * 2)
    eq("panel width",  panel.shape[1], 640 * 2)
    eq("panel is BGR", panel.shape[2], 3)


# ── THRESHOLD / TUNE HUD ──────────────────────────────────────────────────────
def test_rs_threshold_text_depth():
    print("\n-- _rs_threshold_text: depth mode shows near/far --")
    cfg = make_cfg(depth_near_mm=300, depth_far_mm=700)
    txt = _rs_threshold_text(cfg, "depth")
    check("contains near value", "300" in txt, f"txt={txt!r}")
    check("contains far value",  "700" in txt, f"txt={txt!r}")


def test_rs_threshold_text_fuse():
    print("\n-- _rs_threshold_text: shows fuse mode when set --")
    cfg = make_cfg(depth_near_mm=300, depth_far_mm=700, depth_fuse_mode="white")
    txt = _rs_threshold_text(cfg, "depth")
    check("fuse mode shown", "white" in txt.lower(), f"txt={txt!r}")


def test_rs_threshold_text_rgb_modes():
    print("\n-- _rs_threshold_text: non-depth modes use RGB text --")
    cfg = make_cfg()
    for mode in ("white", "dark", "green", "color"):
        txt = _rs_threshold_text(cfg, mode)
        check(f"{mode} mode text not empty", len(txt) > 0, f"txt={txt!r}")
    eq("auto mode text is empty", _rs_threshold_text(cfg, "auto"), "")


def test_rs_tune_text():
    print("\n-- _rs_tune_text: depth mode exposes near/far params --")
    cfg = make_cfg()
    txt = _rs_tune_text(cfg, "depth", 0)
    check("depth tune text (idx=0) not empty", len(txt) > 0)
    txt2 = _rs_tune_text(cfg, "depth", 1)
    check("depth tune text (idx=1) not empty", len(txt2) > 0)
    check("idx=0 and idx=1 show different params", txt != txt2,
          f"t0={txt!r}  t1={txt2!r}")


def test_rs_tune_text_empty_for_auto():
    print("\n-- _rs_tune_text: auto mode returns empty string --")
    cfg = make_cfg()
    eq("auto tune text is empty", _rs_tune_text(cfg, "auto", 0), "")


# ── FULL DEPTH PIPELINE ───────────────────────────────────────────────────────
def test_depth_detect_single_object():
    print("\n-- Pipeline: depth to clean to detect finds 1 object --")
    cfg   = make_cfg(depth_near_mm=300, depth_far_mm=600, min_area=100)
    depth = make_depth_frame(obj_mm=450, obj_size=80)
    mask  = segment_depth(depth, cfg)
    clean = clean_mask(mask, cfg)
    dets  = detect_objects(clean, cfg)
    eq("exactly 1 detection", len(dets), 1)
    if dets:
        cx, cy = 640 // 2, 480 // 2
        dcx, dcy = dets[0]["centroid"]
        check("centroid near centre", abs(dcx - cx) < 20 and abs(dcy - cy) < 20,
              f"det=({dcx},{dcy}) expected~({cx},{cy})")


def test_depth_detect_multiple_objects():
    print("\n-- Pipeline: depth segmentation detects multiple objects --")
    cfg   = make_cfg(depth_near_mm=300, depth_far_mm=600, min_area=100)
    depth = np.full((480, 640), 900, dtype=np.uint16)
    # Place three objects at different positions
    for (r, c) in [(100, 100), (100, 400), (350, 250)]:
        depth[r-30:r+30, c-30:c+30] = 450
    mask  = segment_depth(depth, cfg)
    clean = clean_mask(mask, cfg)
    dets  = detect_objects(clean, cfg)
    check("three objects detected", len(dets) == 3, f"count={len(dets)}")


def test_depth_area_filter():
    print("\n-- Pipeline: depth area filter excludes tiny blob --")
    cfg   = make_cfg(depth_near_mm=300, depth_far_mm=600, min_area=5000)
    depth = make_depth_frame(obj_mm=450, obj_size=30)  # 30px = 900px² area
    mask  = segment_depth(depth, cfg)
    clean = clean_mask(mask, cfg)
    dets  = detect_objects(clean, cfg)
    eq("tiny object filtered out", len(dets), 0)


def test_depth_tracking():
    print("\n-- Pipeline: depth segmentation feeds centroid tracker --")
    FRAME_H = 480
    cfg     = make_cfg(depth_near_mm=300, depth_far_mm=600,
                       min_area=100, confirm_frames=2, lost_frames=5, max_dist=200)
    tracker = CentroidTracker(cfg)
    depth   = make_depth_frame(obj_mm=450, obj_size=80)

    for _ in range(3):
        mask  = segment_depth(depth, cfg)
        clean = clean_mask(mask, cfg)
        dets  = detect_objects(clean, cfg)
        tracker.update(dets, FRAME_H)

    eq("live_count=1 after confirm", tracker.live_count, 1)

    for _ in range(6):
        tracker.update([], FRAME_H)
    eq("live_count=0 after object disappears", tracker.live_count, 0)


# ── EXISTING RGB MODES UNAFFECTED ─────────────────────────────────────────────
def test_rgb_modes_still_work():
    print("\n-- Regression: RGB segmentation modes work via RealSense config --")
    white_frame = np.full((480, 640, 3), 255, dtype=np.uint8)
    white_frame[220:260, 300:340] = 40   # dark object

    green_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    green_frame[:] = (0, 200, 0)
    green_frame[220:260, 300:340] = (0, 0, 200)  # red object on green

    cfg = make_cfg(min_area=100)

    wm = segment_white(white_frame, cfg)
    check("white mode: object is foreground", int(wm[240, 320]) > 0)

    gm = segment_green(green_frame, cfg)
    check("green mode: object is foreground", int(gm[240, 320]) > 0)


# ── PERFORMANCE ───────────────────────────────────────────────────────────────
def test_depth_pipeline_fps():
    print("\n-- Performance: depth pipeline >= 20 FPS (100 frames) --")
    cfg     = make_cfg(depth_near_mm=300, depth_far_mm=600, min_area=100)
    depth   = make_depth_frame(obj_mm=450, obj_size=80)
    FRAME_H = 480
    tracker = CentroidTracker(cfg)

    start = time.perf_counter()
    for _ in range(100):
        mask  = segment_depth(depth, cfg)
        clean = clean_mask(mask, cfg)
        dets  = detect_objects(clean, cfg)
        tracker.update(dets, FRAME_H)
    elapsed = time.perf_counter() - start

    fps = 100 / elapsed
    check("depth pipeline FPS >= 20", fps >= 20, f"fps={fps:.1f}")


def test_fuse_pipeline_fps():
    print("\n-- Performance: fused depth+color pipeline >= 20 FPS (100 frames) --")
    cfg     = make_cfg(depth_near_mm=300, depth_far_mm=600, min_area=100)
    depth   = make_depth_frame(obj_mm=450, obj_size=80)
    color   = make_color_frame(obj_bgr=(40, 40, 40), obj_size=80)
    FRAME_H = 480
    tracker = CentroidTracker(cfg)

    start = time.perf_counter()
    for _ in range(100):
        dm    = segment_depth(depth, cfg)
        cm    = segment_white(color, cfg)
        mask  = fuse_masks(dm, cm)
        clean = clean_mask(mask, cfg)
        dets  = detect_objects(clean, cfg)
        tracker.update(dets, FRAME_H)
    elapsed = time.perf_counter() - start

    fps = 100 / elapsed
    check("fused pipeline FPS >= 20", fps >= 20, f"fps={fps:.1f}")


# ── MAIN ──────────────────────────────────────────────────────────────────────
_ALL_TESTS = [
    # Depth segmentation
    test_depth_detects_object_in_range,
    test_depth_excludes_too_near,
    test_depth_excludes_too_far,
    test_depth_excludes_zero_pixels,
    test_depth_near_equals_far_yields_empty,
    test_depth_full_frame_in_range,
    # Mask fusion
    test_fuse_masks_and_logic,
    test_fuse_masks_no_overlap,
    test_depth_color_fusion,
    # Colorize depth
    test_colorize_depth_shape,
    test_colorize_depth_out_of_range_is_black,
    test_colorize_depth_in_range_not_black,
    # Debug panel
    test_build_rs_debug_panel_shape,
    # HUD helpers
    test_rs_threshold_text_depth,
    test_rs_threshold_text_fuse,
    test_rs_threshold_text_rgb_modes,
    test_rs_tune_text,
    test_rs_tune_text_empty_for_auto,
    # Full pipeline
    test_depth_detect_single_object,
    test_depth_detect_multiple_objects,
    test_depth_area_filter,
    test_depth_tracking,
    # Regression
    test_rgb_modes_still_work,
    # Performance
    test_depth_pipeline_fps,
    test_fuse_pipeline_fps,
]

if __name__ == "__main__":
    print("=" * 60)
    print("  RealSense Counter — Acceptance Test Suite")
    print("  (no hardware required — synthetic depth frames)")
    print("=" * 60)

    for t in _ALL_TESTS:
        t()

    print("\n" + "=" * 60)
    if _errors:
        print(f"  RESULT: {len(_errors)} FAILED")
        for e in _errors:
            print(e)
        sys.exit(1)
    else:
        print(f"  RESULT: ALL {len(_ALL_TESTS)} TESTS PASSED")
    print("=" * 60)
