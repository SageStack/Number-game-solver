# s_ocr.py — Revamped with grid-aware OCR (component labeling + row/col clustering)
# deps: pyautogui, pytesseract, pillow, opencv-python, numpy, tesseract (system)
# macOS (Homebrew): brew install tesseract
# If tesseract is not on PATH, set pytesseract.pytesseract.tesseract_cmd below.
import random
import pyautogui
import pytesseract
import cv2
import numpy as np
import time
import json
import os
import shutil
from PIL import Image, ImageOps
from collections import deque

# --- FAILSAFE KILL SWITCH ---
# Move your mouse to any corner of the screen to instantly stop the script.
pyautogui.FAILSAFE = True

# --- OPTIONAL: Specify Tesseract path if needed ---
# Example (Apple Silicon with Homebrew):
# pytesseract.pytesseract.tesseract_cmd = r"/opt/homebrew/bin/tesseract"
# Auto-detect common macOS paths if not on PATH
if shutil.which("tesseract") is None:
    for cand in ("/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract"):
        if os.path.exists(cand):
            pytesseract.pytesseract.tesseract_cmd = cand
            break

# ============================================================================
#  OCR HELPERS (grid-aware; upgraded to color-aware + cell-snapped OCR)
# ============================================================================

# Tunables (aligned with openintv3 improvements)
DARK_THRESH = 0.38  # was 0.30; helps with light themes/faint digits
BLUE_HSV_LO = (90, 30, 30)
BLUE_HSV_HI = (160, 255, 255)

# Limit how many rows OCR keeps (after slicing the scan vertically)
MAX_ROWS_KEEP = 10
CELL_ASPECT = 1.0  # width/height ratio; >1.0 if cells are wider than tall


def _label_components(binary: np.ndarray):
    """Connected-component labeling on a boolean mask. Returns list of boxes (minx,miny,maxx,maxy)."""
    H, W = binary.shape
    labels = np.full((H, W), -1, dtype=np.int32)
    boxes = []
    cid = 0
    for y in range(H):
        for x in range(W):
            if binary[y, x] and labels[y, x] == -1:
                q = deque([(y, x)])
                labels[y, x] = cid
                minx = maxx = x
                miny = maxy = y
                while q:
                    yy, xx = q.popleft()
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            ny, nx = yy + dy, xx + dx
                            if 0 <= ny < H and 0 <= nx < W and binary[ny, nx] and labels[ny, nx] == -1:
                                labels[ny, nx] = cid
                                q.append((ny, nx))
                                if nx < minx:
                                    minx = nx
                                if nx > maxx:
                                    maxx = nx
                                if ny < miny:
                                    miny = ny
                                if ny > maxy:
                                    maxy = ny
                boxes.append((minx, miny, maxx, maxy))
                cid += 1
    return boxes


def _cluster_rows(centers, heights):
    """Group y-centers into rows based on proximity. Threshold ~ 0.6 * median height."""
    if not heights:
        return []
    t = float(np.median(heights)) * 0.6
    order = sorted(range(len(centers)), key=lambda i: centers[i][1])
    rows, cur, lasty = [], [], None
    for i in order:
        _, y = centers[i]  # (x, y)
        if lasty is None or abs(y - lasty) <= t:
            cur.append(i)
        else:
            rows.append(cur)
            cur = [i]
        lasty = y
    if cur:
        rows.append(cur)
    return rows


def _robust_digit_image(pil_img: Image.Image) -> int:
    """OCR a single-cell image. Return 1..9, else 0.
    Improvements:
      - Contrast normalization (CLAHE)
      - Border cleanup to remove grid lines
      - Adaptive threshold + morphology
      - Focus on largest blob (digit) and crop tightly
      - Multiple Tesseract configs, digits allowlist 1..9
    """
    # 1) Grayscale + upscale for better OCR
    g = ImageOps.grayscale(pil_img)
    g = g.resize((max(1, g.width * 3), max(1, g.height * 3)), resample=Image.Resampling.BICUBIC)

    # 2) To numpy and apply CLAHE for local contrast
    arr = np.array(g, dtype=np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    arr = clahe.apply(arr)

    # 3) Lighten 2px border to diminish grid lines
    if arr.size > 0:
        arr[:2, :] = 255
        arr[-2:, :] = 255
        arr[:, :2] = 255
        arr[:, -2:] = 255

    # 4) Binarize adaptively (try normal and inverted; pick variant with reasonable ink coverage)
    bin_norm = cv2.adaptiveThreshold(arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 35, 5)
    bin_inv = cv2.adaptiveThreshold(arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 35, 5)

    def pick_variation(a, b):
        # choose the one where foreground (black for norm, white for inv) is in a good range
        frac_black = 1.0 - (a.mean() / 255.0)
        frac_white = b.mean() / 255.0
        # Desire roughly 2%..40% foreground coverage
        score_a = -abs(frac_black - 0.18)
        score_b = -abs(frac_white - 0.18)
        return (a, False) if score_a >= score_b else (b, True)

    chosen, inverted = pick_variation(bin_norm, bin_inv)

    # 5) Morphology to clean specks and thicken strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned_open = cv2.morphologyEx(chosen, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.dilate(cleaned_open, kernel, iterations=1)

    # 6) Focus on largest connected component (digit). Ensure white digit on black bg for bbox extraction.
    if not inverted:
        # binary: black digit on white -> invert to get white digit on black
        cc = 255 - cleaned
        cc_thin = 255 - cleaned_open
    else:
        cc = cleaned.copy()
        cc_thin = cleaned_open.copy()

    # If almost nothing present, return 0 early (lowered threshold to catch faint 2's)
    if (cc.mean() / 255.0) < 0.004:
        return 0

    contours, _ = cv2.findContours(cc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        areas = [cv2.contourArea(c) for c in contours]
        idx = int(np.argmax(areas))
        x, y, w, h = cv2.boundingRect(contours[idx])
        pad_y = max(1, h // 8)
        pad_x = max(1, w // 8)
        y0 = max(0, y - pad_y)
        y1 = min(cc.shape[0], y + h + pad_y)
        x0 = max(0, x - pad_x)
        x1 = min(cc.shape[1], x + w + pad_x)
        crop_white = cc[y0:y1, x0:x1]  # white digit on black
    else:
        crop_white = cc  # fall back to full mask

    # Normalize ROI to black digit on white background for OCR
    digit_bw = 255 - crop_white
    digit_bw = cv2.resize(digit_bw, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)

    # Thinner variant for shape analysis (avoid false mid-bars from dilation)
    if contours:
        crop_white_thin = cc_thin[y0:y1, x0:x1]
    else:
        crop_white_thin = cc_thin
    digit_bw_thin = 255 - crop_white_thin
    digit_bw_thin = cv2.resize(digit_bw_thin, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)

    # Heuristic disambiguation for 1 vs 4 (works for black and blue digits)
    def _shape_hint_one_four(roi_bw: np.ndarray):
        # roi_bw: black-on-white (uint8 0/255)
        if roi_bw is None or roi_bw.size == 0:
            return None
        h, w = roi_bw.shape[:2]
        if h < 8 or w < 4:
            return None
        fg = (roi_bw < 128).astype(np.uint8)
        # trim 1px border to avoid bbox artifacts
        if h > 4 and w > 4:
            fg = fg[1:-1, 1:-1]
            h, w = fg.shape
        aspect = float(h) / max(1.0, float(w))
        row_sums = fg.sum(axis=1)
        col_sums = fg.sum(axis=0)

        # A 4 usually has a pronounced horizontal bar around mid-height; 1 does not.
        mid_lo = int(0.35 * h)
        mid_hi = int(0.65 * h)
        mid_hi = max(mid_lo + 1, min(mid_hi, h))
        has_mid_bar = False
        max_mid_ratio = 0.0
        for r in range(mid_lo, mid_hi):
            rs = float(row_sums[r]) / max(1.0, float(w))
            if rs > max_mid_ratio:
                max_mid_ratio = rs
            if rs >= 0.50:
                has_mid_bar = True
                break

        # 1 tends to be slender with few active columns; 4 is wider
        active_cols = int(np.count_nonzero(col_sums > 0))
        col_coverage = active_cols / max(1.0, float(w))
        med_row_ratio = float(np.median(row_sums)) / max(1.0, float(w))

        # Decide with conservative thresholds
        # Strong signal for '1'
        if aspect >= 2.4 and col_coverage <= 0.42 and max_mid_ratio < 0.48:
            return 1
        # Strong signal for '4'
        if has_mid_bar and col_coverage >= 0.44 and aspect <= 2.6:
            return 4
        return None

    shape_hint = _shape_hint_one_four(digit_bw_thin)
    pil_roi = Image.fromarray(digit_bw)

    # 8) Try multiple configs; prefer a result consistent with shape_hint and OCR confidence
    configs = [
        "--psm 10 --oem 3 -c tessedit_char_whitelist=123456789 -c classify_bln_numeric_mode=1",
        "--psm 13 --oem 3 -c tessedit_char_whitelist=123456789 -c classify_bln_numeric_mode=1",
        "--psm 8 --oem 3 -c tessedit_char_whitelist=123456789 -c classify_bln_numeric_mode=1",
    ]
    results = []
    confs = []
    for cfg in configs:
        got = False
        # Prefer API with confidences
        try:
            from pytesseract import Output as TessOutput
            data = pytesseract.image_to_data(pil_roi, config=cfg, output_type=TessOutput.DICT)
            texts = data.get('text', [])
            conf_list = data.get('conf', [])
            best_digit = None
            best_conf = -1.0
            for t, c in zip(texts, conf_list):
                if not t:
                    continue
                d = "".join(ch for ch in t if ch in "123456789")
                if not d:
                    continue
                try:
                    cval = float(c)
                except Exception:
                    cval = -1.0
                if cval > best_conf:
                    best_conf = cval
                    best_digit = int(d[0])
            if best_digit is not None:
                results.append(best_digit)
                confs.append(best_conf)
                got = True
        except Exception:
            pass
        if not got:
            s = pytesseract.image_to_string(pil_roi, config=cfg).strip()
            d = "".join(ch for ch in s if ch in "123456789")
            if d:
                results.append(int(d[0]))
                confs.append(50.0)

    # Decision policy with confidence and stronger features
    if results:
        # Take best by confidence
        best_idx = int(np.argmax(confs)) if confs else 0
        best_digit = results[best_idx]
        best_conf = confs[best_idx] if confs else -1.0

        if best_digit == 1:
            return 1
        if best_digit == 4:
            if shape_hint == 1:
                # Compute stronger evidence to allow override 4->1
                h, w = digit_bw_thin.shape[:2]
                fg = (digit_bw_thin < 128).astype(np.uint8)
                if h > 4 and w > 4:
                    fg = fg[1:-1, 1:-1]
                    h, w = fg.shape
                if fg.sum() > 0:
                    row_sums = fg.sum(axis=1)
                    col_sums = fg.sum(axis=0)
                    mid_lo = int(0.35 * h)
                    mid_hi = max(mid_lo + 1, min(int(0.65 * h), h))
                    max_mid_ratio = max(float(row_sums[r]) / max(1.0, float(w)) for r in range(mid_lo, mid_hi)) if h > 0 else 1.0
                    col_coverage = (int(np.count_nonzero(col_sums > 0)) / max(1.0, float(w))) if w > 0 else 1.0
                    aspect = float(h) / max(1.0, float(w))
                    # left coverage
                    left_w = max(1, int(0.35 * w))
                    left_cov = float(fg[:, :left_w].sum()) / float(fg.sum())
                    # average runs per row
                    runs = []
                    for r in range(h):
                        row = fg[r, :]
                        if row.sum() == 0:
                            continue
                        transitions = np.diff(row.astype(np.int8))
                        starts = int(np.sum(transitions == 1) + (row[0] == 1))
                        runs.append(starts)
                    avg_runs = float(np.mean(runs)) if runs else 0.0

                    strong_one = (aspect >= 3.0) and (col_coverage <= 0.40) and (max_mid_ratio < 0.44) and (left_cov <= 0.18) and (avg_runs <= 1.3)
                    if strong_one or best_conf < 70.0:
                        try:
                            os.makedirs('debugging/digits', exist_ok=True)
                            Image.fromarray(digit_bw).save(
                                f"debugging/digits/flip_1_over_4_{int(time.time()*1000)}.png")
                        except Exception:
                            pass
                        return 1
            # Trust OCR '4'
            return 4
        # Mixed results across configs: prefer shape when 1 vs 4 conflict
        if set(results) & {1, 4} and shape_hint in (1, 4):
            try:
                os.makedirs('debugging/digits', exist_ok=True)
                Image.fromarray(digit_bw).save(
                    f"debugging/digits/shape_pref_{shape_hint}_over_mix_{int(time.time()*1000)}.png")
            except Exception:
                pass
            return shape_hint
        return best_digit

    # 9) Salvage pass for faint digits (reduce 2→0): Otsu threshold + stronger dilation
    try:
        otsu = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        cleaned2 = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k3, iterations=1)
        cleaned2 = cv2.dilate(cleaned2, k3, iterations=1)
        contours2, _ = cv2.findContours(cleaned2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours2:
            areas2 = [cv2.contourArea(c) for c in contours2]
            idx2 = int(np.argmax(areas2))
            x, y, w, h = cv2.boundingRect(contours2[idx2])
            pad_y = max(1, h // 8)
            pad_x = max(1, w // 8)
            y0 = max(0, y - pad_y)
            y1 = min(cleaned2.shape[0], y + h + pad_y)
            x0 = max(0, x - pad_x)
            x1 = min(cleaned2.shape[1], x + w + pad_x)
            digit_roi2 = cleaned2[y0:y1, x0:x1]
            digit_roi2 = cv2.resize(digit_roi2, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
            pil_roi2 = Image.fromarray(digit_roi2)
            for cfg in configs:
                s2 = pytesseract.image_to_string(pil_roi2, config=cfg).strip()
                s2 = "".join(ch for ch in s2 if ch in "123456789")
                if s2:
                    return int(s2[0])
    except Exception:
        pass

    # Save debug crop when we saw ink earlier but still got 0 to improve tuning
    try:
        if (arr < 245).mean() > 0.02:  # some non-white pixels present
            os.makedirs('debugging/digits', exist_ok=True)
            Image.fromarray(digit_bw).save(
                f"debugging/digits/zero_after_ocr_{int(time.time()*1000)}.png")
    except Exception:
        pass
    return 0


def _save_debug_image(path, arr_or_img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if isinstance(arr_or_img, Image.Image):
        arr_or_img.save(path)
    else:
        # assume numpy array (uint8 or bool)
        if arr_or_img.dtype == bool:
            out = (arr_or_img.astype(np.uint8) * 255)
        else:
            out = arr_or_img
        cv2.imwrite(path, out)


def ocr_grid_region(grid_region):
    """
    Capture a screenshot of the grid region and perform grid-aware OCR.
    Returns: (flat_board: List[int], board_width: int)
    - Detects connected components of dark/blue ink
    - Clusters by rows; estimates column count from row pitch and region width
    - Partitions width equally into columns so empty cells are preserved
    """
    if not grid_region:
        return [], 0

    # 1) Grab screenshot (PIL RGB)
    screenshot = pyautogui.screenshot(region=grid_region)
    _save_debug_image('debugging/1_raw_screenshot.png', screenshot)

    # 2) Build combined mask: dark OR blue digits (robust to themes)
    img_rgb = np.array(screenshot.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    mask_dark = gray < DARK_THRESH

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lo = np.array(BLUE_HSV_LO, dtype=np.uint8)
    hi = np.array(BLUE_HSV_HI, dtype=np.uint8)
    mask_blue = cv2.inRange(hsv, lo, hi) > 0

    mask_comb = (mask_dark | mask_blue).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask_comb = cv2.morphologyEx(mask_comb, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask_bool = mask_comb > 0

    _save_debug_image('debugging/2a_dark_mask.png', (mask_dark.astype(np.uint8) * 255))
    _save_debug_image('debugging/2b_blue_mask.png', (mask_blue.astype(np.uint8) * 255))
    _save_debug_image('debugging/2c_combined_mask.png', mask_comb)
    H_img, W_img = mask_bool.shape

    # 3) Connected components for row detection
    boxes = _label_components(mask_bool)
    if not boxes:
        # Loosen thresholds if nothing found
        lo2 = np.array((max(0, BLUE_HSV_LO[0]-10), 50, 30), dtype=np.uint8)
        hi2 = np.array((min(179, BLUE_HSV_HI[0]+10), 255, 255), dtype=np.uint8)
        mask_blue2 = cv2.inRange(hsv, lo2, hi2) > 0
        mask2 = ((gray < (DARK_THRESH + 0.08)) | mask_blue2).astype(np.uint8) * 255
        mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel, iterations=1)
        _save_debug_image('debugging/2d_combined_mask_looser.png', mask2)
        boxes = _label_components(mask2 > 0)
        if not boxes:
            return [], 0

    centers = [((bx + ex) / 2.0, (by + ey) / 2.0)
               for (bx, by, ex, ey) in boxes]
    sizes = [(ex - bx + 1, ey - by + 1) for (bx, by, ex, ey) in boxes]
    heights = [h for w, h in sizes]

    # 4) Cluster into rows (sorted top->bottom)
    rows = _cluster_rows(centers, heights)
    if not rows:
        return [], 0

    # 5) Estimate column count from row pitch (assuming near-square cells)
    #    This decouples column detection from presence of digits in the first row.
    #    Use equal-width partitioning across the scan region to preserve empty cells.
    #    (Computed after row bounds/centers below.)

    # 6) Compute row vertical bounds and column horizontal bounds for cell-snapped OCR
    # Initial bounds inferred from detected components per row cluster
    row_bounds = []  # list of (y_top, y_bottom) per detected row
    row_centers = []
    for row_idxs in rows:
        if not row_idxs:
            continue
        bys = [int(boxes[i][1]) for i in row_idxs]
        eys = [int(boxes[i][3]) for i in row_idxs]
        cys = [centers[i][1] for i in row_idxs]
        y_top = max(0, min(bys) - 3)
        y_bot = min(H_img - 1, max(eys) + 3)
        row_bounds.append((y_top, y_bot))
        row_centers.append(float(np.median(cys)))

    # Expand bounds to cover the full scanned image height so blank rows are included
    full_row_bounds = []
    pitch_for_cols = None
    if row_centers:
        row_centers = sorted(row_centers)
        # Estimate row pitch from successive centers, fall back to median detected height
        diffs = np.diff(row_centers)
        if len(diffs) > 0:
            pitch = float(np.median(diffs))
        else:
            pitch = float(np.median([b - a + 1 for (a, b) in row_bounds]))
        # Reasonable clamps
        pitch = max(8.0, min(pitch, max(8.0, H_img * 1.0)))
        pitch_for_cols = pitch

        # Start near the top boundary aligned by pitch
        c0 = row_centers[0]
        while c0 - pitch > 0:
            c0 -= pitch

        centers_full = []
        c = c0
        while c < H_img:
            centers_full.append(c)
            c += pitch

        # Convert centers to [top,bottom] windows, ensuring non-overlap and within image
        prev_bottom = -1
        half = pitch / 2.0
        for cy in centers_full:
            y_top = int(round(cy - half))
            y_bot = int(round(cy + half)) - 1
            y_top = max(0, y_top)
            y_bot = min(H_img - 1, y_bot)
            if y_top <= prev_bottom:
                y_top = prev_bottom + 1
            if y_bot < y_top:
                y_bot = y_top
            full_row_bounds.append((y_top, y_bot))
            prev_bottom = y_bot
    else:
        # Fallback: no centers? Divide the region into 12 uniform slices as a heuristic
        SLICE_ROWS = 12
        h = max(1, H_img // SLICE_ROWS)
        start = 0
        for _ in range(SLICE_ROWS):
            top = start
            bot = min(H_img - 1, start + h - 1)
            full_row_bounds.append((top, bot))
            start = bot + 1
        pitch_for_cols = float(h)

    # 5b) With pitch known, estimate column count (square-ish cells)
    if pitch_for_cols is None or pitch_for_cols <= 0:
        pitch_for_cols = max(8.0, H_img / max(1, len(full_row_bounds)))
    board_width = int(round(W_img / max(1.0, pitch_for_cols * CELL_ASPECT)))
    board_width = int(max(5, min(12, board_width)))

    # Horizontal bounds: equal partition across width to ensure empty cells are represented
    col_bounds = []  # list of (x_left, x_right) per column
    for k in range(board_width):
        left = int(round(k * (W_img / board_width)))
        right = int(round((k + 1) * (W_img / board_width))) - 1
        left = max(0, min(left, W_img - 1))
        right = max(left, min(right, W_img - 1))
        col_bounds.append((left, right))

    # 7) Build matrix via per-cell OCR with an ink threshold guard
    matrix = []
    for r in range(len(full_row_bounds)):
        row_vals = [0] * board_width
        y_top, y_bot = full_row_bounds[r]
        for c in range(board_width):
            x_left, x_right = col_bounds[c]
            # ink heuristic: require enough mask pixels to consider OCR
            cell_mask = mask_bool[y_top:y_bot+1, x_left:x_right+1]
            ink = int(np.sum(cell_mask))  # number of True pixels
            # Normalize by area to be robust across zooms
            area = max(1, (y_bot - y_top + 1) * (x_right - x_left + 1))
            if ink / area < 0.006:  # <0.6% ink -> likely empty (more sensitive for faint digits)
                row_vals[c] = 0
                continue
            # Crop original screenshot for OCR
            crop = screenshot.crop((x_left, y_top, x_right + 1, y_bot + 1))
            val = _robust_digit_image(crop)
            row_vals[c] = val
        matrix.append(row_vals)

    # 8) Optional: clamp to first N rows (e.g., visible grid only)
    if MAX_ROWS_KEEP and len(matrix) > MAX_ROWS_KEEP:
        matrix = matrix[:MAX_ROWS_KEEP]

    # 9) Flatten to a single list in reading order
    flat_board = [v for row in matrix for v in row]

    # 10) Debug dump
    with open('debugging/3_matrix.json', 'w') as f:
        json.dump({"width": board_width, "matrix": matrix,
                  "flat": flat_board}, f, indent=2)

    return flat_board, board_width


# ============================================================================
#  UX HELPERS (verify/correct, add numbers, clicking)
# ============================================================================

def _pretty_rows(board, width):
    if width <= 0:
        return [" ".join(str(x) for x in board)]
    rows = []
    for i in range(0, len(board), width):
        rows.append(" ".join(str(x) for x in board[i:i + width]))
    return rows


def verify_and_correct_board(ocr_board, board_width, interactive=True):
    """Show OCR'd board (rows) and let user accept or correct.
    Press Enter on first prompt to accept as-is.
    Enter custom rows (space-separated) to override; blank line to finish."""
    print("\n--- OCR Result (auto-detected) ---")
    if board_width <= 0:
        print("Could not detect board width. You'll need to enter rows manually.")
    else:
        for i, row_str in enumerate(_pretty_rows(ocr_board, board_width), 1):
            print(f"Row {i}: {row_str}")
    if not interactive:
        print("Auto-accepting OCR result and continuing.\n")
        return ocr_board

    print("\nIf this looks correct, press Enter on the next prompt to accept.")
    print("Otherwise, re-enter the grid row by row (use 0 for empty cells).\n")

    corrected_board = []
    row_num = 1
    any_input = False
    while True:
        try:
            line = input(f"Row {row_num} (or Enter to finish/accept): ")
            if not line.strip():
                if not any_input:
                    # accept OCR result
                    return ocr_board
                else:
                    # finish manual entry
                    break
            any_input = True
            row_numbers = [int(n) for n in line.split()]
            corrected_board.extend(row_numbers)
            row_num += 1
        except ValueError:
            print("Invalid input. Please enter only numbers separated by spaces.")

    print("\nBoard successfully confirmed.")
    return corrected_board


def add_numbers_from_user(current_board, width):
    """Prompts the user to enter new numbers to append to the board."""
    print("\n--- No more moves available. ---")
    print("In your game, press '+' to add new numbers.")
    print("Manual entry has been replaced by auto re-scan.")
    return False


# ---------- Patched clicking & on-screen verification ----------

def click_on_index(index, grid_start_pos, cell_dims, board_width,
                   double=False, jitter=True, hold_ms=60, move_duration=0.0):
    """Click the center of a cell.
    - double: use OS double-click (avoid for selection toggling UIs)
    - jitter: add tiny random offset to avoid dead zones
    - hold_ms: mousedown duration for a single click (ms)
    - move_duration: time to move cursor; 0 for instant
    """
    grid_x, grid_y = grid_start_pos
    cell_width, cell_height = cell_dims

    row = index // board_width
    col = index % board_width

    cx = grid_x + (col * cell_width) + (cell_width / 2)
    cy = grid_y + (row * cell_height) + (cell_height / 2)

    # Small random jitter to avoid landing on “holes” or exact glyph centers
    if jitter:
        jx = (random.random() - 0.5) * min(cell_width, cell_height) * 0.10
        jy = (random.random() - 0.5) * min(cell_width, cell_height) * 0.10
        cx += jx
        cy += jy

    print(f"Clicking at index {index} -> Screen Coords ({int(cx)}, {int(cy)})")
    pyautogui.moveTo(cx, cy, duration=move_duration)
    time.sleep(0.06)
    if double:
        # Slightly longer interval helps when the first click activates the window
        pyautogui.click(clicks=2, interval=0.12)
    else:
        pyautogui.mouseDown()
        time.sleep(max(0.0, hold_ms) / 1000.0)
        pyautogui.mouseUp()
    time.sleep(0.15)


def _cell_bbox(index, grid_start_pos, cell_dims, board_width):
    grid_x, grid_y = grid_start_pos
    cw, ch = cell_dims
    r = index // board_width
    c = index % board_width
    x0 = int(grid_x + c * cw)
    y0 = int(grid_y + r * ch)
    return (x0, y0, int(cw), int(ch))


def _cell_has_ink(index, grid_start_pos, cell_dims, board_width,
                  dark_thresh=0.30, min_ratio=0.015):
    """
    Is there still a digit in this cell?

    Designed to be robust when the UI highlights a cell with light blue (e.g., RGB ~ 126,185,247):
      - Uses dark and "blue-digit" masks focused on the inner region (ignores grid borders).
      - Treats large areas of light/high-V blue as highlight background, not ink.
      - Avoids OCR in this check to reduce false positives from highlighted backgrounds.
    """
    x, y, w, h = _cell_bbox(index, grid_start_pos, cell_dims, board_width)
    if w <= 0 or h <= 0:
        return False
    shot = pyautogui.screenshot(region=(x, y, w, h))
    rgb = np.array(shot.convert("RGB"), dtype=np.uint8)
    if rgb.size == 0:
        return False

    # Ignore a small border to avoid grid lines influencing the decision
    if rgb.shape[0] > 6 and rgb.shape[1] > 6:
        inner = rgb[2:-2, 2:-2]
    else:
        inner = rgb

    H, W, _ = inner.shape
    area = float(max(1, H * W))

    gray = cv2.cvtColor(inner, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mask_dark = gray < float(dark_thresh)

    hsv = cv2.cvtColor(inner, cv2.COLOR_RGB2HSV)
    hch, sch, vch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Blue digits (saturated and not extremely bright)
    mask_blue_digit = (
        (hch >= 95) & (hch <= 140) &  # hue window for blue/cyan in OpenCV 0..179
        (sch >= 90) &                 # require saturation
        (vch <= 230)                  # avoid very bright highlight blues
    )

    # Light blue highlight background (very bright)
    mask_highlight_blue = (
        (hch >= 95) & (hch <= 130) &
        (sch >= 40) &
        (vch >= 220)                 # very bright -> likely highlight, not digit
    )

    # Combine digit cues
    ink_mask = mask_dark | mask_blue_digit
    ink_ratio = float(np.count_nonzero(ink_mask)) / area
    hl_ratio = float(np.count_nonzero(mask_highlight_blue)) / area

    # If highlight dominates and ink is tiny, treat as empty
    if hl_ratio >= 0.45 and ink_ratio <= (min_ratio * 1.8):
        return False
    if ink_ratio > float(min_ratio):
        return True

    # Edge density inside the inner window (avoids counting grid border)
    edges = cv2.Canny(inner, 60, 120)
    edge_ratio = float(np.count_nonzero(edges)) / area

    # If we see many edges (digit strokes), assume a digit remains, but
    # suppress edge-only triggers when highlight is strong (hover/selection).
    if (edge_ratio > 0.12 and hl_ratio < 0.50) or (edge_ratio > 0.07 and hl_ratio < 0.35):
        return True

    # Otherwise, treat as cleared (empty)
    return False


def _park_cursor_away(grid_start_pos):
    """Move cursor just above the grid to avoid hover highlights interfering with checks."""
    gx, gy = grid_start_pos
    safe_x = gx + 2
    safe_y = max(0, gy - 14)
    try:
        pyautogui.moveTo(safe_x, safe_y, duration=0.0)
    except Exception:
        pass


def _wait_cells_cleared(i1, i2, grid_start_pos, cell_dims, board_width,
                        timeout=2.2, settle_checks=2):
    """Confirm clear even with fast row collapse/repopulation.
    Success if:
      - both empty in any single sample (ephemeral clear), OR
      - each cell becomes empty at least once within the window.
    Consecutive-sample requirement is kept but relaxed.
    """
    deadline = time.time() + timeout
    consecutive = 0
    seen_clear1 = False
    seen_clear2 = False
    while time.time() < deadline:
        _park_cursor_away(grid_start_pos)
        empty1 = not _cell_has_ink(i1, grid_start_pos, cell_dims, board_width)
        empty2 = not _cell_has_ink(i2, grid_start_pos, cell_dims, board_width)
        if empty1:
            seen_clear1 = True
        if empty2:
            seen_clear2 = True
        if empty1 and empty2:
            consecutive += 1
            if consecutive >= max(1, settle_checks):
                return True
        else:
            consecutive = 0
        # If both have individually cleared at least once (not necessarily same instant), accept
        if seen_clear1 and seen_clear2:
            return True
        time.sleep(0.10)
    return False


def _perform_pair_click(i1, i2, grid_start_pos, cell_dims, board_width, retries=2):
    """
    Click i1 then i2, verify on screen that both cleared (no ink).
    Retries the pair if needed. Returns True on success.
    """
    for attempt in range(retries + 1):
        if attempt == 0:
            # Strategy A: single held clicks, no jitter, instant moves
            click_on_index(i1, grid_start_pos, cell_dims, board_width,
                           double=False, jitter=False, hold_ms=80, move_duration=0.0)
            time.sleep(0.22)
            click_on_index(i2, grid_start_pos, cell_dims, board_width,
                           double=False, jitter=False, hold_ms=80, move_duration=0.0)
        elif attempt == 1:
            # Strategy B: double-click first (in case first click was only focusing the window)
            click_on_index(i1, grid_start_pos, cell_dims, board_width,
                           double=True, jitter=False, hold_ms=60, move_duration=0.0)
            time.sleep(0.22)
            click_on_index(i2, grid_start_pos, cell_dims, board_width,
                           double=False, jitter=False, hold_ms=80, move_duration=0.0)
        else:
            # Strategy C: two spaced singles on first cell to ensure selection, then second
            click_on_index(i1, grid_start_pos, cell_dims, board_width,
                           double=False, jitter=False, hold_ms=90, move_duration=0.0)
            time.sleep(0.30)
            click_on_index(i1, grid_start_pos, cell_dims, board_width,
                           double=False, jitter=False, hold_ms=90, move_duration=0.0)
            time.sleep(0.25)
            click_on_index(i2, grid_start_pos, cell_dims, board_width,
                           double=False, jitter=False, hold_ms=90, move_duration=0.0)

        # Wait for both cells to stably clear
        ok = _wait_cells_cleared(i1, i2, grid_start_pos, cell_dims, board_width,
                                 timeout=2.2, settle_checks=1)
        if ok:
            return True

        # If still not cleared, report and retry with next strategy
        _park_cursor_away(grid_start_pos)
        s1 = _cell_has_ink(i1, grid_start_pos, cell_dims, board_width)
        s2 = _cell_has_ink(i2, grid_start_pos, cell_dims, board_width)
        print(f"[retry {attempt+1}] Pair not cleared (i1 ink={s1}, i2 ink={s2}). Trying alternate timing…")
        time.sleep(0.25)

    return False


# ============================================================================
#  GAME LOGIC (The "Brain") — revised to match tutorial rules
#  Rules from screenshots:
#    1) Pair equal numbers OR numbers that sum to 10.
#    2) Pairs can be horizontal, vertical, or diagonal.
#    3) Numbers can be separated by empty cells (zeros) as long as the path is clear.
#    4) Also check the reading-order boundary: last cell of a row <-> first cell of next row.
#    5) When no moves remain the game’s (+) copies remaining numbers in order; our solver
#       asks you to press (+) but can keep working from the current board state.
# ============================================================================

class NumberGameStrategist:
    """
    Strategy helper for Number Match-style games.

    Rules implemented:
      • Valid pair = same value OR sums to 10 (zeros are empties, never pair).
      • Straight "line of sight" through empty cells in 8 directions
        (horizontal, vertical, and diagonal). The first non-zero hit decides.
      • End-of-row -> start-of-next-row boundary adjacency (exactly last col to first col).
    """

    def __init__(self, initial_board, board_width):
        self.board = list(initial_board)
        self.width = int(board_width)
        # Keep internal board normalized: drop fully empty rows
        if self.width > 0 and self.board:
            self.board = self._compact_rows_flat(self.board, self.width)

    @staticmethod
    def _compact_rows_flat(board, width):
        """Return a new flat board with any fully-empty rows removed.
        A row is considered empty if all its present cells are zero.
        """
        if width <= 0 or not board:
            return list(board)
        n = len(board)
        out = []
        # Number of logical rows (includes any partial last row)
        rows = (n + width - 1) // width
        for r in range(rows):
            start = r * width
            end = min(start + width, n)
            row = board[start:end]
            if not row:
                continue
            if all(v == 0 for v in row):
                # Skip fully empty row (simulate upward collapse)
                continue
            out.extend(row)
        return out

    @staticmethod
    def _apply_move_compact(board, width, i1, i2):
        """Apply a move on a flat board and compact rows; returns new board."""
        if i1 == i2:
            return list(board)
        n = len(board)
        if not (0 <= i1 < n and 0 <= i2 < n):
            return list(board)
        tmp = list(board)
        tmp[i1] = 0
        tmp[i2] = 0
        return NumberGameStrategist._compact_rows_flat(tmp, width)

    # ----- basic helpers -----
    def _dims(self):
        if self.width <= 0:
            return 0, 0
        h = (len(self.board) + self.width - 1) // self.width
        return h, self.width

    def _get_pos(self, index):
        w = self.width
        return index // w, index % w

    def _to_index(self, r, c):
        return r * self.width + c

    def _in_bounds(self, r, c):
        """True only if (r,c) is inside the logical grid AND maps to a real cell."""
        H, W = self._dims()
        if not (0 <= r < H and 0 <= c < W):
            return False
        return (r * W + c) < len(self.board)

    def _is_valid_pair_values(self, a, b):
        if a == 0 or b == 0:
            return False
        return (a == b) or (a + b == 10)

    # ----- rule: straight lines through empties (8 directions) -----
    def _line_of_sight_pairs(self):
        H, W = self._dims()
        board = self.board
        moves = set()

        # 8 directions: horizontal, vertical, diagonals
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1),
                (-1, -1), (-1, 1), (1, -1), (1, 1)]

        for idx, val in enumerate(board):
            if val == 0:
                continue
            r0, c0 = self._get_pos(idx)
            for dr, dc in dirs:
                r, c = r0 + dr, c0 + dc
                # march until first non-zero or we leave bounds
                while self._in_bounds(r, c):
                    j = self._to_index(r, c)
                    cell = board[j]
                    if cell != 0:
                        if self._is_valid_pair_values(val, cell):
                            i1, i2 = sorted((idx, j))
                            moves.add((i1, i2))
                        break
                    r += dr
                    c += dc
        return moves

    # ----- rule: boundary check (end-of-row -> start-of-next-row) -----
    def _row_boundary_pairs(self):
        H, W = self._dims()
        b = self.board
        moves = set()
        if H <= 1 or W <= 0:
            return moves

        # Match across reading-order boundary but skip trailing/leading zeros
        for r in range(H - 1):
            # Find last non-zero in row r
            last_idx = None
            for c in range(W - 1, -1, -1):
                idx = self._to_index(r, c)
                if idx >= len(b):
                    continue
                if b[idx] != 0:
                    last_idx = idx
                    break

            # Find first non-zero in row r+1
            first_idx = None
            for c in range(0, W):
                idx = self._to_index(r + 1, c)
                if idx >= len(b):
                    continue
                if b[idx] != 0:
                    first_idx = idx
                    break

            if last_idx is None or first_idx is None:
                continue

            if self._is_valid_pair_values(b[last_idx], b[first_idx]):
                moves.add(tuple(sorted((last_idx, first_idx))))
        return moves

    # ----- public: enumerate & score moves -----
    def _find_all_possible_moves(self):
        if self.width <= 0 or not self.board:
            return []

        candidates = set()
        candidates |= self._line_of_sight_pairs()
        candidates |= self._row_boundary_pairs()

        # Return as list of ((i1, i2), (v1, v2))
        out = []
        for i1, i2 in sorted(candidates):
            out.append(((i1, i2), (self.board[i1], self.board[i2])))
        return out

    def _evaluate_move(self, move):
        """Heuristic: how many moves are unlocked after performing 'move'."""
        (idx1, idx2), _ = move
        tmp = self.board.copy()
        tmp[idx1] = 0
        tmp[idx2] = 0
        # Apply row-collapse like the game when a row becomes empty
        tmp = self._compact_rows_flat(tmp, self.width)
        s = NumberGameStrategist(tmp, self.width)
        return len(s._find_all_possible_moves())

    def _evaluate_move_chain(self, move, depth=3, beam=8):
        """Return (pairs_cleared, next_options) by simulating up to `depth` moves ahead.
        Beam search prunes to top `beam` options at each level.
        """
        (i1, i2), _ = move
        start_board = self._apply_move_compact(self.board, self.width, i1, i2)
        cleared = 1
        if depth <= 1:
            s = NumberGameStrategist(start_board, self.width)
            return cleared, len(s._find_all_possible_moves())

        best_total = cleared
        best_next = 0

        stack = [(start_board, 1)]  # (board, cleared_so_far)
        # Depth-first with limited expansion
        def expand(board, cleared_so_far, d):
            nonlocal best_total, best_next
            s = NumberGameStrategist(board, self.width)
            moves = s._find_all_possible_moves()
            if not moves or d >= depth:
                if cleared_so_far > best_total:
                    best_total = cleared_so_far
                    best_next = len(moves)
                return
            # Rank next moves by simple heuristic: unlocked -> equal bonus -> closer distance
            def mscore(entry):
                (a_i, b_i), (va, vb) = entry
                unlocked = s._evaluate_move(entry)
                eq = 1 if va == vb else 0
                r1, c1 = s._get_pos(a_i)
                r2, c2 = s._get_pos(b_i)
                return (unlocked, eq, -(abs(r1 - r2) + abs(c1 - c2)))

            for (a_i, b_i), vals in sorted(moves, key=mscore, reverse=True)[:max(1, beam)]:
                nb = self._apply_move_compact(board, self.width, a_i, b_i)
                expand(nb, cleared_so_far + 1, d + 1)

        expand(start_board, cleared, 1)
        return best_total, best_next

    def recommend_best_move(self):
        options = self._find_all_possible_moves()
        if not options:
            return None

        def score(entry):
            (i1, i2), (a, b) = entry
            chain_len, next_opts = self._evaluate_move_chain(entry, depth=3, beam=8)
            unlocked = self._evaluate_move(entry)
            equal_bonus = 1 if a == b else 0  # prefer equal matches a bit
            r1, c1 = self._get_pos(i1)
            r2, c2 = self._get_pos(i2)
            manhattan = abs(r1 - r2) + abs(c1 - c2)
            # Maximize total pairs cleared in a short lookahead; then unlocked; prefer equal; minimize distance
            return (chain_len, unlocked, equal_bonus, -manhattan)

        best = max(options, key=score)
        (i1, i2), (a, b) = best
        print("--- Best Move Found ---")
        relation = "equal" if a == b else ("sum10" if (a + b == 10) else "invalid")
        print(f"Recommendation: Pair {a} (index {i1}) with {b} (index {i2}) [{relation}].")
        return (i1, i2)

    # ----- convenience API -----
    def make_move(self, move_indices, grid_start_pos=None, cell_dims=None):
        """
        Apply a move to the internal board and click.
        We only zero-out after confirming the pair disappeared on-screen to avoid desync.
        """
        if not move_indices:
            return
        i1, i2 = move_indices
        # Safety guard: ensure still valid before clicking
        v1 = self.board[i1] if 0 <= i1 < len(self.board) else 0
        v2 = self.board[i2] if 0 <= i2 < len(self.board) else 0
        if not self._is_valid_pair_values(v1, v2):
            print(f"⚠ Skipping move: cells {i1} and {i2} now hold {v1} and {v2}, not a valid pair.")
            return
        if grid_start_pos and cell_dims:
            ok = _perform_pair_click(
                i1, i2, grid_start_pos, cell_dims, self.width, retries=2)
            if not ok:
                print(
                    "⚠ Could not confirm pair removal on-screen. Not updating internal board. Check calibration.")
                return

        # update board (only after screen confirmation)
        self.board[i1] = 0
        self.board[i2] = 0
        # Normalize board to reflect in-game row collapse
        self.board = self._compact_rows_flat(self.board, self.width)

    def is_solved(self):
        return all(v == 0 for v in self.board)

    def no_moves_available(self):
        """Use this to decide when to press the game's '+' button to add numbers."""
        return len(self._find_all_possible_moves()) == 0


# ============================================================================
#  MAIN GAMEPLAY LOOP
# ============================================================================

def play_game_automated():
    CONFIG_FILE = 'config.json'

    # Ensure the debugging directory exists before we try to write to it.
    os.makedirs('debugging', exist_ok=True)

    try:
        with open(CONFIG_FILE, 'r') as f:
            config = json.load(f)
        grid_start_pos = (config['calibrated_left'], config['calibrated_top'])
        calibrated_width = config['calibrated_width']
        cell_height = config['calibrated_row_height']
    except (FileNotFoundError, KeyError):
        print(
            f"ERROR: Config file '{CONFIG_FILE}' is missing or corrupt. Re-run 'calibrate_mouse.py'.")
        return

    print("--- OCR with Human Verification Bot (Grid-Aware) ---")
    print(">>> TO STOP: Quickly move your mouse to any screen corner. <<<")

    try:
        # Helper to perform an OCR scan over the grid region with progressive height
        def scan_board():
            INITIAL_SCAN_ROWS = 12
            MAX_SCAN_ROWS = 45
            SCAN_STEP_ROWS = 4

            best_board_local = []
            best_width_local = 0
            best_rows_local = 0

            rows_to_scan_local = INITIAL_SCAN_ROWS
            while rows_to_scan_local <= MAX_SCAN_ROWS:
                scan_height = int(rows_to_scan_local * cell_height)
                scan_region = (grid_start_pos[0], grid_start_pos[1],
                               calibrated_width, scan_height)
                o_board, o_width = ocr_grid_region(scan_region)
                if o_board and o_width > 0:
                    row_count = len(o_board) // o_width if o_width > 0 else 0
                    if row_count > best_rows_local:
                        best_board_local, best_width_local, best_rows_local = o_board, o_width, row_count
                    else:
                        # no growth in rows; stop expanding further
                        break
                rows_to_scan_local += SCAN_STEP_ROWS

            return best_board_local, best_width_local

        # Initial OCR scan
        ocr_board, detected_width = scan_board()
        if detected_width <= 0 or not ocr_board:
            print(
                "OCR failed to detect the grid. You'll need to enter the board manually.")

        # Step 2: Human Verification / Acceptance
        final_board = verify_and_correct_board(
            ocr_board, detected_width if detected_width > 0 else 9, interactive=True)
        if not final_board:
            print("No board entered. Exiting.")
            return

        # If the user accepted OCR, use detected width; otherwise try to infer from length and calibrated width
        if detected_width > 0 and len(final_board) % detected_width == 0:
            board_width = detected_width
        else:
            # Fallback heuristic: assume 9 columns
            board_width = 9
            if len(final_board) % board_width != 0:
                print(
                    "Warning: final board length is not a multiple of 9; clicks may be misaligned.")

        # Derive cell width from calibration and detected width
        cell_width = calibrated_width / board_width
        cell_dims = (cell_width, cell_height)

        # Do not pre-focus inside the grid; the first move uses a double-click
        # which will both focus the window (if needed) and select the cell.

        ai = NumberGameStrategist(final_board, board_width)

        while True:
            # Main solving loop
            while not ai.is_solved():
                best_move = ai.recommend_best_move()
                if best_move:
                    ai.make_move(best_move, grid_start_pos, cell_dims)
                    time.sleep(0.5)
                else:
                    break

            if ai.is_solved():
                print("\nCongratulations! The board is clear!")
                break

            # No more moves: ask user to press '+', show 15s countdown, then re-OCR and continue
            print("\n--- No more moves available. ---")
            print("In your game, press '+' to add new numbers.")
            for remaining in range(15, 0, -1):
                print(f"Re-scanning in {remaining} second(s)...  ", end='\r', flush=True)
                time.sleep(1)
            print("Re-scanning now...            ")

            # Re-scan the board and auto-accept OCR to keep hands-free
            ocr_board2, detected_width2 = scan_board()
            if detected_width2 <= 0 or not ocr_board2:
                print("OCR did not detect new numbers after '+'. Exiting.")
                break

            final_board2 = verify_and_correct_board(
                ocr_board2, detected_width2 if detected_width2 > 0 else 9, interactive=False)
            if not final_board2:
                print("No board entered. Exiting.")
                break

            # Show the updated list: include old remaining numbers (non-zero)
            # plus the newly scanned numbers, excluding zeros (paired cells).
            prev_remaining = [v for v in ai.board if v != 0]
            scanned_nonzero = [v for v in final_board2 if v != 0]
            # If the scan already includes the old numbers (full grid), just show that list;
            # otherwise, merge old remaining + scanned (likely just the appended portion).
            if len(scanned_nonzero) >= len(prev_remaining) and scanned_nonzero[:len(prev_remaining)] == prev_remaining:
                updated_list = scanned_nonzero
            else:
                updated_list = prev_remaining + scanned_nonzero
            print("\n--- Updated list after '+' (excluding paired/zeros) ---")
            print(" ".join(str(x) for x in updated_list))

            if detected_width2 > 0 and len(final_board2) % detected_width2 == 0:
                board_width = detected_width2
            else:
                board_width = 9
                if len(final_board2) % board_width != 0:
                    print("Warning: final board length is not a multiple of 9; clicks may be misaligned.")

            cell_width = calibrated_width / board_width
            cell_dims = (cell_width, cell_height)
            # Avoid an extra focus click inside the grid. The upcoming double-click
            # on the first target cell will bring focus if needed.
            ai = NumberGameStrategist(final_board2, board_width)
            # Loop continues with new board

    except pyautogui.FailSafeException:
        print("\n--- FAILSAFE ACTIVATED: Script terminated by user. ---")
    except Exception as e:
        print(f"\n--- An unexpected error occurred: {e} ---")
    finally:
        print("--- Script has been terminated. ---")


if __name__ == "__main__":
    play_game_automated()
