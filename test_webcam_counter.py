"""
Acceptance tests for webcam_counter.py
All tests use synthetic frames — no webcam hardware required.

Run:
    python test_webcam_counter.py

Exit code 0 = all pass, 1 = failures.
"""

import cv2
import numpy as np
import sys
import time

from webcam_counter import (
    DEFAULT_CONFIG,
    CentroidTracker,
    STATE_NEW, STATE_CONFIRMED,
    segment_white, segment_green, segment_dark, segment_color, auto_segment,
    clean_mask, detect_objects,
    _threshold_text, _tune_text, _TUNE_PARAMS,
    build_debug_panel,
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
def white_frame_with_object(w=640, h=480, obj_size=60) -> np.ndarray:
    frame = np.full((h, w, 3), 255, dtype=np.uint8)
    cx, cy = w // 2, h // 2
    half = obj_size // 2
    frame[cy - half:cy + half, cx - half:cx + half] = 50
    return frame


def dark_frame_with_object(w=640, h=480, obj_size=60) -> np.ndarray:
    frame = np.full((h, w, 3), 20, dtype=np.uint8)
    cx, cy = w // 2, h // 2
    half = obj_size // 2
    frame[cy - half:cy + half, cx - half:cx + half] = 220
    return frame


def green_frame_with_object(w=640, h=480, obj_size=60) -> np.ndarray:
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = (0, 200, 0)
    cx, cy = w // 2, h // 2
    half = obj_size // 2
    frame[cy - half:cy + half, cx - half:cx + half] = (0, 0, 200)
    return frame


def color_frame_with_red_object(w=640, h=480, obj_size=60) -> np.ndarray:
    """White background with a red object in the center (BGR red = 0,0,255)."""
    frame = np.full((h, w, 3), 240, dtype=np.uint8)
    cx, cy = w // 2, h // 2
    half = obj_size // 2
    frame[cy - half:cy + half, cx - half:cx + half] = (0, 0, 200)  # BGR red
    return frame


def color_frame_with_blue_object(w=640, h=480, obj_size=60) -> np.ndarray:
    """White background with a blue object in the center (BGR blue = 200,0,0)."""
    frame = np.full((h, w, 3), 240, dtype=np.uint8)
    cx, cy = w // 2, h // 2
    half = obj_size // 2
    frame[cy - half:cy + half, cx - half:cx + half] = (200, 0, 0)  # BGR blue
    return frame


def make_cfg(**overrides) -> dict:
    cfg = DEFAULT_CONFIG.copy()
    cfg.update(overrides)
    return cfg


def make_det(cx, cy, area=3000) -> dict:
    half = 30
    return {
        "centroid": (cx, cy),
        "area": area,
        "bbox": (cx - half, cy - half, half * 2, half * 2),
    }


# ── PHASE 2: SEGMENTATION ─────────────────────────────────────────────────────
def test_white_segmentation():
    print("\n-- Phase 2: White background segmentation --")
    frame = white_frame_with_object()
    cfg   = make_cfg()
    mask  = segment_white(frame, cfg)
    h, w  = frame.shape[:2]
    cx, cy = w // 2, h // 2

    check("center pixel is foreground",  int(mask[cy, cx]) > 0)
    check("corner pixel is background",  int(mask[5, 5])   == 0)
    ratio = cv2.countNonZero(mask) / (h * w)
    check("fg ratio is sane (0%-5%)", 0 < ratio < 0.05, f"ratio={ratio:.3f}")


def test_green_segmentation():
    print("\n-- Phase 2: Green background segmentation --")
    frame = green_frame_with_object()
    cfg   = make_cfg()
    mask  = segment_green(frame, cfg)
    h, w  = frame.shape[:2]
    cx, cy = w // 2, h // 2

    check("center pixel is foreground",  int(mask[cy, cx]) > 0,  f"mask={mask[cy,cx]}")
    check("corner pixel is background",  int(mask[5, 5])   == 0, f"mask={mask[5,5]}")
    ratio = cv2.countNonZero(mask) / (h * w)
    check("fg ratio is sane (0%-5%)", 0 < ratio < 0.05, f"ratio={ratio:.3f}")


def test_dark_segmentation():
    print("\n-- Phase 2: Dark background segmentation --")
    frame = dark_frame_with_object()
    cfg   = make_cfg()
    mask  = segment_dark(frame, cfg)
    h, w  = frame.shape[:2]
    cx, cy = w // 2, h // 2

    check("bright object is foreground",  int(mask[cy, cx]) > 0,  f"mask={mask[cy,cx]}")
    check("dark corner is background",    int(mask[5, 5])   == 0, f"mask={mask[5,5]}")
    ratio = cv2.countNonZero(mask) / (h * w)
    check("fg ratio is sane (0%-5%)", 0 < ratio < 0.05, f"ratio={ratio:.3f}")


def test_color_segmentation_red():
    print("\n-- Phase 2: Color mode — red object detected --")
    frame = color_frame_with_red_object()
    # Red in HSV wraps around: h=0-10 covers low-hue reds
    cfg = make_cfg(obj_h_low=0, obj_h_high=10, obj_s_low=100, obj_v_low=100)
    mask = segment_color(frame, cfg)
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2

    check("red center is foreground",  int(mask[cy, cx]) > 0,  f"mask={mask[cy,cx]}")
    check("white corner is background", int(mask[5, 5]) == 0,  f"mask={mask[5,5]}")
    ratio = cv2.countNonZero(mask) / (h * w)
    check("fg ratio is sane (0%-5%)", 0 < ratio < 0.05, f"ratio={ratio:.3f}")


def test_color_segmentation_blue():
    print("\n-- Phase 2: Color mode — blue object detected --")
    frame = color_frame_with_blue_object()
    # Blue HSV hue ~100-130
    cfg = make_cfg(obj_h_low=100, obj_h_high=130, obj_s_low=80, obj_v_low=80)
    mask = segment_color(frame, cfg)
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2

    check("blue center is foreground",   int(mask[cy, cx]) > 0,  f"mask={mask[cy,cx]}")
    check("white corner is background",  int(mask[5, 5]) == 0,   f"mask={mask[5,5]}")


def test_color_segmentation_wrong_range():
    print("\n-- Phase 2: Color mode — wrong range detects nothing --")
    frame = color_frame_with_red_object()
    # Blue range — should NOT pick up the red object
    cfg = make_cfg(obj_h_low=100, obj_h_high=130, obj_s_low=80, obj_v_low=80)
    mask = segment_color(frame, cfg)
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    check("red object NOT in blue range", int(mask[cy, cx]) == 0, f"mask={mask[cy,cx]}")


def test_color_hue_wraparound():
    print("\n-- Phase 2: Color mode — hue wrap-around (red ~170-10) --")
    # Construct a frame with pure red (BGR 0,0,255) = HSV hue ~0
    frame = np.full((200, 200, 3), 200, dtype=np.uint8)   # light gray bg
    frame[80:120, 80:120] = (0, 0, 255)                   # BGR red
    # Wrap-around: h_low=170 > h_high=10 triggers the wrap logic
    cfg = make_cfg(obj_h_low=170, obj_h_high=10, obj_s_low=150, obj_v_low=150)
    mask = segment_color(frame, cfg)
    check("red pixel in wrap-around range", int(mask[100, 100]) > 0,
          f"mask={mask[100,100]}")
    check("gray corner not in range", int(mask[5, 5]) == 0, f"mask={mask[5,5]}")


def test_auto_picks_white():
    print("\n-- Phase 2: Auto mode selects white --")
    frame = white_frame_with_object()
    _, mode = auto_segment(frame, make_cfg())
    eq("auto selects white bg", mode, "white")


def test_auto_picks_green():
    print("\n-- Phase 2: Auto mode selects green --")
    frame = green_frame_with_object()
    _, mode = auto_segment(frame, make_cfg())
    eq("auto selects green bg", mode, "green")


def test_auto_picks_dark():
    print("\n-- Phase 2: Auto mode selects dark --")
    frame = dark_frame_with_object()
    _, mode = auto_segment(frame, make_cfg())
    eq("auto selects dark bg", mode, "dark")


# ── PHASE 2: DETECTION ────────────────────────────────────────────────────────
def test_detect_single_object():
    print("\n-- Phase 2: Detect single object --")
    frame = white_frame_with_object()
    cfg   = make_cfg(min_area=100)
    mask  = segment_white(frame, cfg)
    clean = clean_mask(mask, cfg)
    dets  = detect_objects(clean, cfg)

    eq("exactly 1 detection", len(dets), 1)
    if dets:
        cx, cy = frame.shape[1] // 2, frame.shape[0] // 2
        dcx, dcy = dets[0]["centroid"]
        check("centroid within 20px of center",
              abs(dcx - cx) < 20 and abs(dcy - cy) < 20,
              f"det=({dcx},{dcy}) expected~({cx},{cy})")


def test_detect_color_object():
    print("\n-- Phase 2: Detect red object via color mode --")
    frame = color_frame_with_red_object(obj_size=80)
    cfg   = make_cfg(min_area=100,
                     obj_h_low=0, obj_h_high=10,
                     obj_s_low=100, obj_v_low=100)
    mask  = segment_color(frame, cfg)
    clean = clean_mask(mask, cfg)
    dets  = detect_objects(clean, cfg)
    check("at least 1 red object detected", len(dets) >= 1, f"count={len(dets)}")


def test_area_filter_excludes_object():
    print("\n-- Phase 2: Area filter blocks small objects --")
    frame = white_frame_with_object()
    cfg   = make_cfg(min_area=50_000)
    mask  = segment_white(frame, cfg)
    clean = clean_mask(mask, cfg)
    dets  = detect_objects(clean, cfg)
    eq("area filter yields 0 detections", len(dets), 0)


# ── PHASE 2: HUD HELPERS ──────────────────────────────────────────────────────
def test_threshold_text():
    print("\n-- Phase 2: threshold_text output --")
    cfg = make_cfg()
    check("white text not empty", len(_threshold_text(cfg, "white")) > 0)
    check("dark text not empty",  len(_threshold_text(cfg, "dark"))  > 0)
    check("green text not empty", len(_threshold_text(cfg, "green")) > 0)
    check("color text not empty", len(_threshold_text(cfg, "color")) > 0)
    check("auto text is empty",   _threshold_text(cfg, "auto") == "")


def test_tune_text():
    print("\n-- Phase 2: tune_text output --")
    cfg = make_cfg()
    # white has 1 param so idx 0 should always work
    txt = _tune_text(cfg, "white", 0)
    check("white tune text not empty", len(txt) > 0)
    # color has multiple params, idx wraps
    txt2 = _tune_text(cfg, "color", 99)
    check("color tune text wraps idx", len(txt2) > 0)
    # auto has no params
    txt3 = _tune_text(cfg, "auto", 0)
    check("auto tune text is empty", txt3 == "")


def test_debug_panel_shape():
    print("\n-- Phase 2: build_debug_panel returns correct shape --")
    frame = white_frame_with_object(w=640, h=480)
    cfg   = make_cfg(min_area=100)
    mask  = segment_white(frame, cfg)
    clean = clean_mask(mask, cfg)
    panel = build_debug_panel(frame, mask, clean, [])
    # 4-panel = 2× width, 2× height of input frame
    eh, ew = frame.shape[0] * 2, frame.shape[1] * 2
    eq("panel height", panel.shape[0], eh)
    eq("panel width",  panel.shape[1], ew)
    eq("panel is BGR", panel.shape[2], 3)


# ── PHASE 3: TRACK LIFECYCLE ──────────────────────────────────────────────────
def test_track_new_to_confirmed():
    print("\n-- Phase 3: Track lifecycle new -> confirmed --")
    FRAME_H = 480
    cfg = make_cfg(confirm_frames=3, lost_frames=15, max_dist=200)
    tracker = CentroidTracker(cfg)
    det = [make_det(320, 50)]

    tracks = tracker.update(det, FRAME_H)
    eq("1 track after frame 1", len(tracks), 1)
    eq("state=new after frame 1", tracks[0].state, STATE_NEW)

    tracks = tracker.update(det, FRAME_H)
    eq("state=new after frame 2", tracks[0].state, STATE_NEW)

    tracks = tracker.update(det, FRAME_H)
    eq("state=new after frame 3", tracks[0].state, STATE_NEW)

    tracks = tracker.update(det, FRAME_H)
    eq("state=confirmed after frame 4", tracks[0].state, STATE_CONFIRMED)


def test_live_count_increments_on_confirm():
    print("\n-- Phase 3: live_count goes up when object confirmed --")
    FRAME_H = 480
    cfg = make_cfg(confirm_frames=2, lost_frames=15, max_dist=200)
    tracker = CentroidTracker(cfg)
    det = [make_det(320, 240)]

    tracker.update(det, FRAME_H)
    eq("live_count=0 while new", tracker.live_count, 0)

    tracker.update(det, FRAME_H)
    eq("live_count=0 still new", tracker.live_count, 0)

    tracker.update(det, FRAME_H)
    eq("live_count=1 after confirmed", tracker.live_count, 1)

    tracker.update(det, FRAME_H)
    eq("live_count=1 stays confirmed", tracker.live_count, 1)


def test_live_count_decrements_on_loss():
    print("\n-- Phase 3: live_count goes down when object lost --")
    FRAME_H = 480
    cfg = make_cfg(confirm_frames=2, lost_frames=3, max_dist=200)
    tracker = CentroidTracker(cfg)
    det = [make_det(320, 240)]

    for _ in range(3):
        tracker.update(det, FRAME_H)
    eq("live_count=1 confirmed visible", tracker.live_count, 1)

    for _ in range(3):
        tracker.update([], FRAME_H)
    eq("live_count=0 after object lost", tracker.live_count, 0)


def test_track_lost_then_reappears():
    print("\n-- Phase 3: Lost track reappears as new track --")
    FRAME_H = 480
    cfg = make_cfg(confirm_frames=2, lost_frames=3, max_dist=200)
    tracker = CentroidTracker(cfg)
    det = [make_det(320, 80)]

    for _ in range(4):
        tracker.update(det, FRAME_H)

    first_id = list(tracker.tracks.keys())[0]

    for _ in range(4):
        tracker.update([], FRAME_H)

    eq("track removed after lost_frames", len(tracker.tracks), 0)

    tracker.update(det, FRAME_H)
    eq("1 track after reappear", len(tracker.tracks), 1)
    new_id = list(tracker.tracks.keys())[0]
    check("reappear gets a new track ID", new_id != first_id,
          f"old={first_id}, new={new_id}")


def test_two_objects_live_count():
    print("\n-- Phase 3: Two objects both appear in live_count --")
    FRAME_H = 480
    cfg = make_cfg(confirm_frames=2, lost_frames=3, max_dist=200)
    tracker = CentroidTracker(cfg)

    two = [make_det(160, 240), make_det(480, 240)]

    tracker.update(two, FRAME_H)
    eq("live_count=0 both still new", tracker.live_count, 0)

    tracker.update(two, FRAME_H)
    eq("live_count=0 still new", tracker.live_count, 0)

    tracker.update(two, FRAME_H)
    eq("live_count=2 both confirmed", tracker.live_count, 2)

    one = [make_det(160, 240)]
    for _ in range(3):
        tracker.update(one, FRAME_H)
    eq("live_count=1 after second object lost", tracker.live_count, 1)


def test_count_reflects_actual_visible():
    print("\n-- Phase 3: live_count tracks real-time presence --")
    FRAME_H = 480
    cfg = make_cfg(confirm_frames=2, lost_frames=5, max_dist=200)
    tracker = CentroidTracker(cfg)

    obj = [make_det(320, 240)]

    for _ in range(3):
        tracker.update(obj, FRAME_H)
    eq("count=1 visible", tracker.live_count, 1)

    for _ in range(5):
        tracker.update([], FRAME_H)
    eq("count=0 object gone", tracker.live_count, 0)

    for _ in range(3):
        tracker.update(obj, FRAME_H)
    eq("count=1 object back", tracker.live_count, 1)


# ── PHASE 5: PERFORMANCE ──────────────────────────────────────────────────────
def test_pipeline_fps():
    print("\n-- Phase 5: Simulated pipeline >= 20 FPS (100 frames) --")
    cfg   = make_cfg(min_area=100)
    frame = white_frame_with_object()
    FRAME_H = 480
    tracker = CentroidTracker(cfg)

    start = time.perf_counter()
    for _ in range(100):
        mask  = segment_white(frame, cfg)
        clean = clean_mask(mask, cfg)
        dets  = detect_objects(clean, cfg)
        tracker.update(dets, FRAME_H)
    elapsed = time.perf_counter() - start

    fps = 100 / elapsed
    check("simulated FPS >= 20", fps >= 20, f"fps={fps:.1f}")


def test_color_pipeline_fps():
    print("\n-- Phase 5: Color mode pipeline >= 20 FPS (100 frames) --")
    cfg   = make_cfg(min_area=100, obj_h_low=0, obj_h_high=10,
                     obj_s_low=100, obj_v_low=100)
    frame = color_frame_with_red_object()
    FRAME_H = 480
    tracker = CentroidTracker(cfg)

    start = time.perf_counter()
    for _ in range(100):
        mask  = segment_color(frame, cfg)
        clean = clean_mask(mask, cfg)
        dets  = detect_objects(clean, cfg)
        tracker.update(dets, FRAME_H)
    elapsed = time.perf_counter() - start

    fps = 100 / elapsed
    check("color mode simulated FPS >= 20", fps >= 20, f"fps={fps:.1f}")


# ── REGRESSION: pixel_count.py UNCHANGED ──────────────────────────────────────
def test_pixel_count_regression():
    print("\n-- Regression: pixel_count.py image pipeline unaffected --")
    try:
        from pixel_count import (
            remove_background, clean_mask as pc_clean,
            count_objects, DEFAULT_CONFIG as PC_CFG,
        )
        frame = white_frame_with_object()
        mask  = remove_background(frame, PC_CFG)
        clean = pc_clean(mask, PC_CFG)
        count, _ = count_objects(clean, {**PC_CFG, "min_area": 100})
        check("pixel_count detects >=1 object in white frame", count >= 1, f"count={count}")
    except Exception as exc:
        fail("pixel_count import/run", str(exc))


# ── MAIN ──────────────────────────────────────────────────────────────────────
_ALL_TESTS = [
    test_white_segmentation,
    test_green_segmentation,
    test_dark_segmentation,
    test_color_segmentation_red,
    test_color_segmentation_blue,
    test_color_segmentation_wrong_range,
    test_color_hue_wraparound,
    test_auto_picks_white,
    test_auto_picks_green,
    test_auto_picks_dark,
    test_detect_single_object,
    test_detect_color_object,
    test_area_filter_excludes_object,
    test_threshold_text,
    test_tune_text,
    test_debug_panel_shape,
    test_track_new_to_confirmed,
    test_live_count_increments_on_confirm,
    test_live_count_decrements_on_loss,
    test_track_lost_then_reappears,
    test_two_objects_live_count,
    test_count_reflects_actual_visible,
    test_pipeline_fps,
    test_color_pipeline_fps,
    test_pixel_count_regression,
]

if __name__ == "__main__":
    print("=" * 60)
    print("  Webcam Counter — Acceptance Test Suite")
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
