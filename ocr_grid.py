import argparse
from typing import List

import cv2
import numpy as np

try:
    import pytesseract
except Exception as e:  # pragma: no cover
    pytesseract = None


def find_content_bbox(gray: np.ndarray) -> tuple[int, int, int, int]:
    # Use inverted Otsu to find all ink (digits + grid) and crop to content
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.where(inv > 0)
    if ys.size == 0 or xs.size == 0:
        # fallback to full image
        h, w = gray.shape[:2]
        return 0, 0, w, h
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    # pad a bit
    h, w = gray.shape[:2]
    pad = int(0.01 * max(w, h))
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(w - 1, x1 + pad)
    y1 = min(h - 1, y1 + pad)
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def ocr_cell(img: np.ndarray) -> str:
    if pytesseract is None:
        return ""
    # Expect a single digit 1-9 in the cell
    configs = [
        "--oem 1 --psm 10 -l eng -c tessedit_char_whitelist=123456789",
        "--oem 3 --psm 10 -l eng -c tessedit_char_whitelist=123456789",
        "--oem 1 --psm 13 -l eng -c tessedit_char_whitelist=123456789",
        "--oem 3 --psm 13 -l eng -c tessedit_char_whitelist=123456789",
    ]
    for cfg in configs:
        txt = pytesseract.image_to_string(img, config=cfg)
        txt = txt.strip()
        # keep only first valid digit 1-9
        for ch in txt:
            if ch in "123456789":
                return ch
    return ""


def _segment_centers_from_projection(proj: np.ndarray, target: int) -> List[int]:
    # proj is sum along axis on a binary-like image (0..255)
    if proj.size == 0:
        return []
    # Normalize projection
    proj = proj.astype(np.float32)
    thresh = 0.5 * float(proj.max() if proj.max() > 0 else 1.0)
    mask = proj > thresh
    centers: List[int] = []
    i = 0
    n = mask.shape[0]
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            segment = proj[i:j]
            if segment.sum() > 0:
                weights = segment
                idxs = np.arange(i, j)
                center = int(np.average(idxs, weights=weights))
            else:
                center = (i + j) // 2
            centers.append(center)
            i = j
        else:
            i += 1
    centers.sort()
    # Adjust count to target using simple merge/split heuristics
    while len(centers) > target and len(centers) >= 2:
        diffs = np.diff(centers)
        idx = int(np.argmin(diffs))
        merged = (centers[idx] + centers[idx + 1]) // 2
        centers = centers[:idx] + [merged] + centers[idx + 2 :]
    while len(centers) < target and len(centers) >= 2:
        diffs = np.diff(centers)
        idx = int(np.argmax(diffs))
        insert = (centers[idx] + centers[idx + 1]) // 2
        centers = centers[: idx + 1] + [insert] + centers[idx + 1 :]
    return centers


def process(image_path: str, rows: int, cols: int, scale: float, margin: float, invert: bool) -> List[List[str]]:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    if scale and scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Normalize and binarize for consistent OCR
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    # Use adaptive threshold to better handle subtle lighting
    bin_img = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 5
    )
    if invert:
        bin_img = 255 - bin_img

    # Crop to content bounding box
    x, y, w, h = find_content_bbox(bin_img)
    crop = bin_img[y : y + h, x : x + w]

    # Remove grid lines using morphology on inverted mask
    inv = 255 - crop
    # Vertical lines
    # Estimate cell sizes from bounding box
    est_cell_h = max(8, h // rows)
    est_cell_w = max(8, w // cols)
    v_ksize = max(3, est_cell_h // 2)
    h_ksize = max(3, est_cell_w // 2)
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_ksize))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_ksize, 1))
    vert_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vert_kernel)
    horiz_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, horiz_kernel)
    grid_lines = cv2.max(vert_lines, horiz_lines)
    digits_mask = cv2.subtract(inv, grid_lines)
    digits = 255 - digits_mask
    # Clean and enhance digits a bit for OCR
    digits_blur = cv2.GaussianBlur(digits, (3, 3), 0)
    _, digits_bin = cv2.threshold(digits_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    digits_bin = cv2.dilate(digits_bin, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)

    # Try to locate precise grid lines and derive cell boxes
    v_proj = grid_lines.sum(axis=0)
    h_proj = grid_lines.sum(axis=1)
    v_centers = _segment_centers_from_projection(v_proj, cols + 1)
    h_centers = _segment_centers_from_projection(h_proj, rows + 1)

    use_precise = len(v_centers) == cols + 1 and len(h_centers) == rows + 1
    if use_precise:
        # derive cell sizes from adjacent line centers
        cell_hs = np.diff(h_centers)
        cell_ws = np.diff(v_centers)
        avg_ch = int(np.median(cell_hs)) if cell_hs.size else est_cell_h
        avg_cw = int(np.median(cell_ws)) if cell_ws.size else est_cell_w
        m_px_y = int(avg_ch * margin)
        m_px_x = int(avg_cw * margin)
    else:
        # fallback to equal grid
        cell_h = h // rows
        cell_w = w // cols
        m_px_y = int(cell_h * margin)
        m_px_x = int(cell_w * margin)

    out: List[List[str]] = []
    for r in range(rows):
        row_vals: List[str] = []
        for c in range(cols):
            if use_precise:
                y0 = h_centers[r]
                y1 = h_centers[r + 1]
                x0 = v_centers[c]
                x1 = v_centers[c + 1]
            else:
                y0 = r * (h // rows)
                y1 = (r + 1) * (h // rows) if r < rows - 1 else h
                x0 = c * (w // cols)
                x1 = (c + 1) * (w // cols) if c < cols - 1 else w
            cell = digits_bin[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
            # trim margins to avoid grid lines
            cell = cell[m_px_y : max(m_px_y + 1, cell.shape[0] - m_px_y), m_px_x : max(m_px_x + 1, cell.shape[1] - m_px_x)]
            # Focus on largest blob (digit) within the cell
            if cell.size == 0:
                row_vals.append("")
                continue
            cell_inv = 255 - cell  # digits become white
            contours, _ = cv2.findContours(cell_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                areas = [cv2.contourArea(cnt) for cnt in contours]
                idx = int(np.argmax(areas))
                x2, y2, w2, h2 = cv2.boundingRect(contours[idx])
                # Crop to the bounding rect with small padding
                pad_y = max(1, h2 // 8)
                pad_x = max(1, w2 // 8)
                y_a = max(0, y2 - pad_y)
                y_b = min(cell.shape[0], y2 + h2 + pad_y)
                x_a = max(0, x2 - pad_x)
                x_b = min(cell.shape[1], x2 + w2 + pad_x)
                cell = cell[y_a:y_b, x_a:x_b]
            # Upscale each cell a bit for OCR
            cell_up = cv2.resize(cell, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
            val = ocr_cell(cell_up)
            row_vals.append(val if val else "")
        out.append(row_vals)
    return out


def main():
    ap = argparse.ArgumentParser(description="OCR a grid of digits, avoiding 0s by allowlisting 1-9.")
    ap.add_argument("image", help="Path to the grid image (e.g., graph.png)")
    ap.add_argument("--rows", type=int, default=10, help="Number of grid rows (default: 10)")
    ap.add_argument("--cols", type=int, default=9, help="Number of grid columns (default: 9)")
    ap.add_argument("--scale", type=float, default=2.0, help="Image upscaling factor before processing (default: 2.0)")
    ap.add_argument("--margin", type=float, default=0.12, help="Fractional cell margin to avoid grid lines (default: 0.12)")
    ap.add_argument("--invert", action="store_true", help="Invert after thresholding if digits are light on dark")
    args = ap.parse_args()

    if pytesseract is None:
        raise SystemExit("pytesseract not installed. pip install pytesseract opencv-python-headless")

    grid = process(args.image, args.rows, args.cols, args.scale, args.margin, args.invert)

    # Print as rows
    for i, row in enumerate(grid, 1):
        print(f"Row {i}: " + " ".join(ch if ch else "." for ch in row))


if __name__ == "__main__":
    main()
