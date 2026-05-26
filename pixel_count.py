"""
Pixel-based object counting pipeline using white background isolation.
Designed for fasteners (bolts, nuts, screws) on a white box surface.

Pipeline:
  Load image -> Threshold white bg -> Clean noise -> Separate touching objects -> Count
"""

import cv2
import numpy as np
import argparse
import os
import sys
from pathlib import Path


# ─── CONFIG ───────────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    # Background removal
    "bg_threshold": 200,        # pixels brighter than this = background (0-255)
    "use_otsu": True,           # auto-compute threshold (overrides bg_threshold)

    # Noise removal
    "morph_open_kernel": 5,     # removes small noise blobs (increase if noisy)
    "morph_close_kernel": 7,    # fills holes inside objects (increase if hollow)

    # Object size filter
    "min_area": 300,            # ignore blobs smaller than this (pixels²)
    "max_area": 500_000,        # ignore blobs larger than this (pixels²)

    # Watershed (split touching objects)
    "use_watershed": True,
    "watershed_dist_threshold": 0.4,  # 0.3–0.6 — higher = more aggressive splitting

    # Output
    "save_debug": True,         # save annotated debug images
    "show_window": True,        # display result window (set False for headless)
}

# ─── CORE PIPELINE ────────────────────────────────────────────────────────────

def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"[ERROR] Cannot load image: {path}")
    return img


def remove_background(img: np.ndarray, cfg: dict) -> np.ndarray:
    """Convert to grayscale and threshold out the white background."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if cfg["use_otsu"]:
        # Otsu inverts: objects become white (255), background becomes black (0)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(
            gray, cfg["bg_threshold"], 255, cv2.THRESH_BINARY_INV
        )
    return mask


def clean_mask(mask: np.ndarray, cfg: dict) -> np.ndarray:
    """Remove noise and fill holes with morphological operations."""
    open_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg["morph_open_kernel"], cfg["morph_open_kernel"])
    )
    close_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg["morph_close_kernel"], cfg["morph_close_kernel"])
    )
    # Opening: removes small noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k, iterations=2)
    # Closing: fills small holes inside objects
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k, iterations=2)
    return mask


def split_touching_objects(mask: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Watershed algorithm to separate touching/overlapping fasteners.
    Returns a label map where each unique integer = one object.
    """
    # Distance transform: each pixel = distance to nearest background pixel
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    cv2.normalize(dist, dist, 0, 1.0, cv2.NORM_MINMAX)

    # Sure foreground = peaks in the distance map (centers of objects)
    threshold = cfg["watershed_dist_threshold"] * dist.max()
    _, sure_fg = cv2.threshold(dist, threshold, 255, cv2.THRESH_BINARY)
    sure_fg = np.uint8(sure_fg)

    # Sure background = dilated mask
    kernel = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(mask, kernel, iterations=3)

    # Unknown region = border between sure fg and sure bg
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Label sure foreground regions
    _, markers = cv2.connectedComponents(sure_fg)
    markers += 1                       # background = 1, objects start at 2
    markers[unknown == 255] = 0        # unknown = 0 (watershed will fill)

    # Run watershed on the original image
    img_color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(img_color, markers)

    return markers


def count_objects(mask: np.ndarray, cfg: dict) -> tuple[int, list[dict]]:
    """
    Count valid objects using connected components (no watershed).
    Returns count and list of object stats.
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    objects = []
    for i in range(1, num_labels):  # 0 = background
        area = stats[i, cv2.CC_STAT_AREA]
        if cfg["min_area"] <= area <= cfg["max_area"]:
            objects.append({
                "id": len(objects) + 1,
                "area": int(area),
                "centroid": (int(centroids[i][0]), int(centroids[i][1])),
                "x": int(stats[i, cv2.CC_STAT_LEFT]),
                "y": int(stats[i, cv2.CC_STAT_TOP]),
                "w": int(stats[i, cv2.CC_STAT_WIDTH]),
                "h": int(stats[i, cv2.CC_STAT_HEIGHT]),
            })

    return len(objects), objects


def count_from_watershed(markers: np.ndarray, cfg: dict) -> tuple[int, list[dict]]:
    """Count valid objects from a watershed label map."""
    objects = []
    unique_labels = np.unique(markers)

    for label in unique_labels:
        if label <= 1:      # 0 = unknown, 1 = background in watershed
            continue
        region = (markers == label).astype(np.uint8)
        area = int(np.sum(region))
        if cfg["min_area"] <= area <= cfg["max_area"]:
            ys, xs = np.where(region)
            objects.append({
                "id": len(objects) + 1,
                "area": area,
                "centroid": (int(xs.mean()), int(ys.mean())),
                "x": int(xs.min()),
                "y": int(ys.min()),
                "w": int(xs.max() - xs.min()),
                "h": int(ys.max() - ys.min()),
            })

    return len(objects), objects


# ─── VISUALIZATION ────────────────────────────────────────────────────────────

def draw_results(img: np.ndarray, objects: list[dict], count: int) -> np.ndarray:
    out = img.copy()

    for obj in objects:
        cx, cy = obj["centroid"]
        x, y, w, h = obj["x"], obj["y"], obj["w"], obj["h"]

        # Bounding box
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), 2)
        # Centroid dot
        cv2.circle(out, (cx, cy), 5, (0, 0, 255), -1)
        # Object ID label
        cv2.putText(out, str(obj["id"]), (cx - 8, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Count banner at top
    banner_h = 50
    cv2.rectangle(out, (0, 0), (out.shape[1], banner_h), (30, 30, 30), -1)
    cv2.putText(out, f"COUNT: {count}", (15, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 100), 2)

    return out


def make_debug_sheet(original, mask_raw, mask_clean, result) -> np.ndarray:
    """4-panel debug image: original | raw mask | clean mask | result."""
    def to_bgr(img):
        if len(img.shape) == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img

    h = original.shape[0]
    panels = [to_bgr(original), to_bgr(mask_raw), to_bgr(mask_clean), to_bgr(result)]

    labels = ["1. Original", "2. Raw Mask", "3. Clean Mask", "4. Result"]
    for i, (panel, label) in enumerate(zip(panels, labels)):
        cv2.putText(panel, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

    top = np.hstack(panels[:2])
    bot = np.hstack(panels[2:])
    return np.vstack([top, bot])


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def run(image_path: str, cfg: dict = None, output_dir: str = None):
    if cfg is None:
        cfg = DEFAULT_CONFIG.copy()

    img = load_image(image_path)
    stem = Path(image_path).stem
    out_dir = Path(output_dir) if output_dir else Path(image_path).parent

    # Step 1: Remove background
    mask_raw = remove_background(img, cfg)

    # Step 2: Clean mask
    mask_clean = clean_mask(mask_raw, cfg)

    # Step 3: Count (with or without watershed)
    if cfg["use_watershed"]:
        markers = split_touching_objects(mask_clean, cfg)
        count, objects = count_from_watershed(markers, cfg)
    else:
        count, objects = count_objects(mask_clean, cfg)

    # Step 4: Draw results
    result_img = draw_results(img, objects, count)

    # Print summary
    print(f"\n{'='*45}")
    print(f"  Image  : {Path(image_path).name}")
    print(f"  Count  : {count} object(s) detected")
    print(f"  Method : {'Watershed' if cfg['use_watershed'] else 'Connected Components'}")
    print(f"{'='*45}")
    for obj in objects:
        print(f"  [{obj['id']:>3}]  area={obj['area']:>7}px²  center={obj['centroid']}")
    print()

    # Save outputs
    if cfg["save_debug"]:
        debug = make_debug_sheet(img, mask_raw, mask_clean, result_img)
        debug_path = out_dir / f"{stem}_debug.jpg"
        result_path = out_dir / f"{stem}_result.jpg"
        cv2.imwrite(str(debug_path), debug)
        cv2.imwrite(str(result_path), result_img)
        print(f"  Saved: {result_path}")
        print(f"  Saved: {debug_path}")

    # Show window
    if cfg["show_window"]:
        cv2.imshow("Result", result_img)
        cv2.imshow("Debug Sheet", cv2.resize(
            make_debug_sheet(img, mask_raw, mask_clean, result_img),
            None, fx=0.5, fy=0.5
        ))
        print("  Press any key to close windows...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return count, objects


# ─── BATCH MODE ───────────────────────────────────────────────────────────────

def run_batch(folder: str, cfg: dict = None):
    """Process all images in a folder and print a summary table."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = [p for p in Path(folder).iterdir() if p.suffix.lower() in exts]

    if not images:
        print(f"[WARN] No images found in {folder}")
        return

    print(f"\nBatch processing {len(images)} image(s) in: {folder}\n")
    print(f"{'File':<40} {'Count':>7}")
    print("-" * 50)

    total = 0
    for img_path in sorted(images):
        count, _ = run(str(img_path), cfg, output_dir=folder)
        total += count
        print(f"  {img_path.name:<38} {count:>5}")

    print("-" * 50)
    print(f"  {'TOTAL':<38} {total:>5}\n")


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pixel-based object counter (white background)")
    parser.add_argument("input", help="Image file path OR folder path for batch mode")
    parser.add_argument("--no-watershed", action="store_true", help="Disable watershed splitting")
    parser.add_argument("--no-otsu", action="store_true", help="Use fixed threshold instead of Otsu")
    parser.add_argument("--threshold", type=int, default=200, help="Background brightness threshold (default 200)")
    parser.add_argument("--min-area", type=int, default=300, help="Minimum object area in pixels² (default 300)")
    parser.add_argument("--max-area", type=int, default=500000, help="Maximum object area in pixels²")
    parser.add_argument("--dist-threshold", type=float, default=0.4, help="Watershed distance threshold 0.1–0.9 (default 0.4)")
    parser.add_argument("--no-save", action="store_true", help="Do not save debug images")
    parser.add_argument("--no-window", action="store_true", help="Do not show display windows (headless)")
    parser.add_argument("--batch", action="store_true", help="Process all images in folder")
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG.copy()
    cfg["use_watershed"] = not args.no_watershed
    cfg["use_otsu"] = not args.no_otsu
    cfg["bg_threshold"] = args.threshold
    cfg["min_area"] = args.min_area
    cfg["max_area"] = args.max_area
    cfg["watershed_dist_threshold"] = args.dist_threshold
    cfg["save_debug"] = not args.no_save
    cfg["show_window"] = not args.no_window

    if args.batch or os.path.isdir(args.input):
        run_batch(args.input, cfg)
    else:
        run(args.input, cfg)
