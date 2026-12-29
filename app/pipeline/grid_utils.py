"""Shared OpenCV table-grid detection and column-layout utilities.

Kept free of internal pipeline imports so `gemini_reader`, `validator`,
`second_pass`, `excel_writer`, and API routes can all reuse the exact same
table geometry without circular imports.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger("inspection.pipeline.grid_utils")
_WS_RE = re.compile(r"\s+")


def load_image_unicode_safe(path: Path) -> np.ndarray:
    """Load an image from disk safely on Windows paths containing Unicode."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        raise ValueError(f"Page image is empty or unreadable: {path}")
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to decode page image: {path}")
    return image


def save_png_unicode_safe(path: Path, image: np.ndarray) -> None:
    """Save an image as PNG safely on Windows paths containing Unicode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise IOError(f"Failed to encode crop PNG for {path}")
    encoded.tofile(str(path))


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA image to single-channel grayscale (no-op if already gray)."""
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def values_match(first: str | None, second: str | None) -> bool:
    """Return True if two cell readings match semantically (preserving symbols and digits)."""
    a = _WS_RE.sub(" ", (first or "").strip())
    b = _WS_RE.sub(" ", (second or "").strip())
    if a == b:
        return True
    try:
        return float(a.replace(",", "")) == float(b.replace(",", ""))
    except ValueError:
        return a.lower() == b.lower()


def values_match_strict(first: str | None, second: str | None) -> bool:
    """Strict comparison for specs, dates, and symbol-bearing text (never ignores signs/decimals)."""
    a = _WS_RE.sub(" ", (first or "").strip())
    b = _WS_RE.sub(" ", (second or "").strip())
    return a.lower() == b.lower()


def detect_spec_columns(headers: list[str]) -> tuple[int | None, int | None, set[int]]:
    """Detect `(upper_col, lower_col, sample_cols)` from extracted page headers."""
    upper_col: int | None = None
    lower_col: int | None = None
    remark_col: int | None = None
    method_col: int | None = None

    for idx, raw in enumerate(headers):
        label = (raw or "").strip().lower()
        if not label:
            continue
        if upper_col is None and ("upper" in label or label == "usl" or label == "max"):
            upper_col = idx
        elif lower_col is None and ("lower" in label or label == "lsl" or label == "min"):
            lower_col = idx
        elif method_col is None and ("method" in label or "instrument" in label):
            method_col = idx
        elif remark_col is None and "remark" in label:
            remark_col = idx

    start_sample = None
    if method_col is not None:
        start_sample = method_col + 1
    elif upper_col is not None or lower_col is not None:
        start_sample = max(c for c in (upper_col, lower_col) if c is not None) + 1

    sample_cols: set[int] = set()
    if start_sample is not None:
        end_sample = remark_col if remark_col is not None else len(headers)
        for idx in range(start_sample, end_sample):
            sample_cols.add(idx)

    return upper_col, lower_col, sample_cols


def _cluster_indices(indices: np.ndarray, max_gap: int = 6) -> list[int]:
    if indices.size == 0:
        return []
    groups: list[list[int]] = [[int(indices[0])]]
    for raw in indices[1:]:
        val = int(raw)
        if val - groups[-1][-1] <= max_gap:
            groups[-1].append(val)
        else:
            groups.append([val])
    return [int(round(sum(g) / len(g))) for g in groups]


def _estimate_micro_skew(gray: np.ndarray) -> float:
    """Estimate tiny residual tilt (in degrees) from long horizontal table rules."""
    _, width = gray.shape[:2]
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )
    h_prep = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 2)))
    h_mask = cv2.morphologyEx(
        h_prep, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, width // 40), 1))
    )
    lines = cv2.HoughLinesP(
        h_mask,
        rho=1,
        theta=np.pi / 720.0,
        threshold=120,
        minLineLength=max(80, width // 3),
        maxLineGap=30,
    )
    if lines is None:
        return 0.0

    angles: list[float] = []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = x2 - x1, y2 - y1
        if dx == 0:
            continue
        if dx < 0:
            dx, dy = -dx, -dy
        angle = math.degrees(math.atan2(dy, dx))
        if abs(angle) <= 5.0:
            angles.append(angle)
    if len(angles) < 3:
        return 0.0
    median = float(np.median(angles))
    return median if abs(median) >= 0.1 else 0.0


def _rotate_image(image: np.ndarray, angle_degrees: float) -> np.ndarray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle_degrees, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _count_band_vertical_lines(inv: np.ndarray, y1: int, y2: int) -> int:
    """Count distinct vertical borders spanning at least 60% of a row band."""
    rh = y2 - y1
    if rh < 10:
        return 0
    k_h = max(12, min(22, int(round(rh * 0.65))))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_h))
    vl = cv2.morphologyEx(inv[y1:y2, :], cv2.MORPH_OPEN, vk)
    xs = _cluster_indices(np.where((vl > 0).sum(axis=0) > 0.60 * rh)[0], max_gap=10)
    return len(xs)


def _select_data_row_bands(
    raw_bands: list[tuple[int, int]],
    total_rows: int,
    *,
    inv: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Filter out oversized signature boxes, section-divider bars (like NOTES), and headers."""
    if not raw_bands:
        return []
    heights = sorted(y2 - y1 for y1, y2 in raw_bands)
    median_h = heights[len(heights) // 2]
    if median_h <= 0:
        return []

    data_bands = [(y1, y2) for y1, y2 in raw_bands if (y2 - y1) <= median_h * 2.2]
    if not data_bands:
        return raw_bands

    if len(data_bands) > total_rows:
        filtered = [(y1, y2) for y1, y2 in data_bands if (y2 - y1) >= median_h * 0.72]
        if len(filtered) >= total_rows:
            data_bands = filtered

    # Drop full-width section-divider bars (e.g. "Notes") that have no internal vertical
    # table borders so top data rows are never chopped off by the trailing slice below.
    if len(data_bands) > total_rows and inv is not None:
        counts = [_count_band_vertical_lines(inv, y1, y2) for y1, y2 in data_bands]
        if max(counts, default=0) >= 6:
            with_dividers = [band for band, cnt in zip(data_bands, counts) if cnt > 3]
            if len(with_dividers) >= total_rows:
                data_bands = with_dividers

    if len(data_bands) > total_rows:
        data_bands = data_bands[-total_rows:]
    return data_bands


def _trim_blank_outer_columns(
    col_bands: list[tuple[int, int]],
    inv: np.ndarray,
    row_bands: list[tuple[int, int]],
    total_cols: int,
    *,
    min_h_line_fraction: float = 0.35,
) -> list[tuple[int, int]]:
    """Drop outer scan-margin strips that lack the table's horizontal row lines."""
    trimmed = list(col_bands)
    if not row_bands:
        return trimmed
    h, w = inv.shape[:2]
    row_ys = [row_bands[0][0]] + [y2 for _, y2 in row_bands]

    def _is_outside_table(x1: int, x2: int) -> bool:
        xx1 = max(0, x1 + 6)
        xx2 = min(w, x2 - 6)
        if xx2 <= xx1:
            return True
        hits = 0
        for y in row_ys:
            yy1 = max(0, y - 5)
            yy2 = min(h, y + 6)
            strip = inv[yy1:yy2, xx1:xx2]
            if strip.size > 0 and float(strip.max(axis=0).mean() / 255.0) >= 0.60:
                hits += 1
        return (hits / max(1, len(row_ys))) < min_h_line_fraction

    while len(trimmed) > total_cols and _is_outside_table(*trimmed[-1]):
        trimmed.pop()
    while len(trimmed) > total_cols and _is_outside_table(*trimmed[0]):
        trimmed.pop(0)
    return trimmed


def detect_grid_bands(
    image: np.ndarray,
    total_rows: int,
    total_cols: int,
) -> tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int]]] | None:
    """Detect `(straightened_image, row_bands, col_bands)` via OpenCV line projection."""
    gray = to_grayscale(image)
    angle = _estimate_micro_skew(gray)
    straight_img = _rotate_image(image, angle) if angle != 0.0 else image
    straight_gray = to_grayscale(straight_img)
    _, width = straight_gray.shape[:2]

    binary = cv2.adaptiveThreshold(
        straight_gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )
    inv = cv2.adaptiveThreshold(
        straight_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, width // 12), 1))
    h_mask = cv2.morphologyEx(cv2.dilate(binary, np.ones((2, 3), dtype=np.uint8)), cv2.MORPH_OPEN, h_kernel)
    h_ys = _cluster_indices(np.where((h_mask > 0).sum(axis=1) > 0.55 * width)[0], max_gap=6)
    if len(h_ys) < 3:
        return None

    raw_row_bands = [(h_ys[i], h_ys[i + 1]) for i in range(len(h_ys) - 1) if h_ys[i + 1] - h_ys[i] >= 10]
    row_bands = _select_data_row_bands(raw_row_bands, total_rows, inv=inv)

    # Fallback for slightly bowed/curved scans where full-width projection misses arched
    # horizontal lines: re-detect lines inside the flatter center strip (35%..65% width).
    if len(row_bands) < total_rows:
        mx1 = int(width * 0.35)
        mx2 = int(width * 0.65)
        mid_w = max(1, mx2 - mx1)
        mid_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, mid_w // 12), 1))
        mid_mask = cv2.morphologyEx(
            cv2.dilate(binary[:, mx1:mx2], np.ones((2, 3), dtype=np.uint8)),
            cv2.MORPH_OPEN,
            mid_kernel,
        )
        mid_ys = _cluster_indices(np.where((mid_mask > 0).sum(axis=1) > 0.56 * mid_w)[0], max_gap=5)
        if len(mid_ys) >= 3:
            mid_raw = [
                (mid_ys[i], mid_ys[i + 1])
                for i in range(len(mid_ys) - 1)
                if mid_ys[i + 1] - mid_ys[i] >= 10
            ]
            mid_bands = _select_data_row_bands(mid_raw, total_rows, inv=inv)
            if len(mid_bands) > len(row_bands):
                row_bands = mid_bands

    # If a tall table block still contains missed rows (e.g. from strong page curvature),
    # split it locally inside the narrowest center column span without touching normal rows.
    if len(row_bands) < total_rows and row_bands:
        hs = sorted(y2 - y1 for y1, y2 in row_bands)
        med = hs[len(hs) // 2]
        expanded: list[tuple[int, int]] = []
        for y1, y2 in row_bands:
            if (y2 - y1) > med * 2.5 and len(row_bands) + int(round((y2 - y1) / max(1, med))) - 1 <= total_rows + 3:
                n_sub = max(2, int(round((y2 - y1) / max(1, med))))
                step = (y2 - y1) / n_sub
                for k in range(n_sub):
                    expanded.append((int(round(y1 + k * step)), int(round(y1 + (k + 1) * step))))
            else:
                expanded.append((y1, y2))
        if len(expanded) > len(row_bands):
            row_bands = _select_data_row_bands(expanded, total_rows, inv=inv)

    if not row_bands:
        return None

    y_top = row_bands[0][0]
    y_bot = row_bands[-1][1]
    band_h = max(1, y_bot - y_top)
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, band_h // 10)))
    v_mask = cv2.morphologyEx(
        cv2.dilate(binary[y_top:y_bot, :], np.ones((3, 2), dtype=np.uint8)),
        cv2.MORPH_OPEN,
        v_kernel,
    )
    v_gap = max(6, min(16, int(round(width * 0.01))))
    v_xs = _cluster_indices(np.where((v_mask > 0).sum(axis=0) > 0.22 * band_h)[0], max_gap=v_gap)
    min_col_w = max(12, min(18, int(round(width * 0.01))))
    col_bands = [(v_xs[i], v_xs[i + 1]) for i in range(len(v_xs) - 1) if v_xs[i + 1] - v_xs[i] >= min_col_w]
    col_bands = _trim_blank_outer_columns(col_bands, inv, row_bands, total_cols)
    if len(col_bands) < 2:
        return None

    return straight_img, row_bands, col_bands


def map_column_band(
    col_bands: list[tuple[int, int]],
    col_index: int,
    total_cols: int,
) -> tuple[int, int]:
    """Map logical `col_index` to a physical column band, aligning from right if extra spacer exists."""
    n_phys = len(col_bands)
    if n_phys == total_cols:
        return col_bands[max(0, min(col_index, n_phys - 1))]
    if n_phys > total_cols and total_cols >= 3:
        offset_from_right = total_cols - 1 - col_index
        if offset_from_right < n_phys and col_index >= min(3, total_cols // 4):
            return col_bands[n_phys - 1 - offset_from_right]
    idx = int(round((col_index / max(1, total_cols - 1)) * (n_phys - 1))) if total_cols > 1 else 0
    return col_bands[max(0, min(idx, n_phys - 1))]


def _resolve_grid(
    page_image_path: Path | None,
    total_rows: int,
    total_cols: int,
    detected: tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int]]] | None = None,
) -> tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int]]] | None:
    if detected is not None:
        return detected
    if page_image_path is None or not page_image_path.is_file():
        return None
    if total_rows <= 0 or total_cols <= 0:
        return None
    try:
        image = load_image_unicode_safe(page_image_path)
    except Exception:
        return None
    return detect_grid_bands(image, total_rows, total_cols)


def detect_merged_column_pair_rows(
    page_image_path: Path | None,
    *,
    total_rows: int,
    total_cols: int,
    left_col: int,
    right_col: int,
    detected: tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int]]] | None = None,
    min_divider_coverage: float = 0.50,
) -> set[int]:
    """Detect row indices where the vertical border between `left_col` and `right_col` is absent.

    Uses vertical morphological opening so centered text spanning the merged cell
    (e.g. ``"Ra 1.60 Max"``) never produces a false divider hit.
    """
    if right_col != left_col + 1 or left_col < 0 or right_col >= total_cols:
        return set()

    resolved = _resolve_grid(page_image_path, total_rows, total_cols, detected=detected)
    if resolved is None:
        return set()

    straight_img, row_bands, col_bands = resolved
    if len(row_bands) != total_rows:
        return set()

    gray = to_grayscale(straight_img)
    img_w = gray.shape[1]
    left_band = map_column_band(col_bands, left_col, total_cols)
    right_band = map_column_band(col_bands, right_col, total_cols)
    if left_band == right_band:
        return set()
    divider_x = right_band[0]

    inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )

    merged_rows: set[int] = set()
    for row_idx, (y1, y2) in enumerate(row_bands):
        rh = y2 - y1
        if rh < 10:
            continue
        k_h = max(12, min(25, int(round(rh * 0.68))))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_h))
        row_v_lines = cv2.morphologyEx(inv[y1:y2, :], cv2.MORPH_OPEN, v_kernel)

        iy1 = max(1, int(round(rh * 0.15)))
        iy2 = min(rh - 1, rh - max(1, int(round(rh * 0.15))))
        if iy2 <= iy1:
            iy1, iy2 = 0, rh
        strip = row_v_lines[iy1:iy2, max(0, divider_x - 5) : min(img_w, divider_x + 6)]
        if strip.size == 0:
            continue
        coverage = float(strip.max(axis=1).mean() / 255.0)
        if coverage < min_divider_coverage:
            merged_rows.add(row_idx)

    return merged_rows


def detect_merged_sample_rows(
    page_image_path: Path | None,
    *,
    total_rows: int,
    total_cols: int,
    sample_start_col: int,
    sample_end_col: int,
    detected: tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int]]] | None = None,
) -> set[int]:
    """Detect row indices whose sample columns visually lack internal vertical dividers."""
    if sample_end_col <= sample_start_col or total_rows <= 0 or total_cols <= 0:
        return set()

    resolved = _resolve_grid(page_image_path, total_rows, total_cols, detected=detected)
    if resolved is None:
        return set()

    straight_img, row_bands, col_bands = resolved
    gray = to_grayscale(straight_img)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )
    img_w = gray.shape[1]
    divider_xs = [
        map_column_band(col_bands, col_idx, total_cols)[0]
        for col_idx in range(sample_start_col + 1, sample_end_col + 1)
    ]
    if not divider_xs:
        return set()

    max_allowed_hits = max(2, int(len(divider_xs) * 0.15))
    merged_rows: set[int] = set()
    for row_idx, (y1, y2) in enumerate(row_bands):
        rh = y2 - y1
        if rh < 10:
            continue
        my1 = y1 + max(2, int(rh * 0.2))
        my2 = y2 - max(2, int(rh * 0.2))
        mh = max(1, my2 - my1)
        hits = 0
        for dx in divider_xs:
            strip = binary[my1:my2, max(0, dx - 6) : min(img_w, dx + 7)]
            if strip.size > 0 and (strip.max(axis=1) > 0).sum() / mh >= 0.70:
                hits += 1
        if hits <= max_allowed_hits:
            merged_rows.add(row_idx)

    return merged_rows


def detect_vertical_merge_groups(
    page_image_path: Path | None,
    *,
    total_rows: int,
    total_cols: int,
    cols_to_check: list[int],
    detected: tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int]]] | None = None,
    min_h_divider_coverage: float = 0.50,
) -> list[tuple[int, int, int]]:
    """Detect vertically merged cell runs `(col_index, start_row, end_row)`.

    Checks whether the horizontal border between consecutive rows inside each
    specified column is absent using horizontal morphological opening.
    """
    if not cols_to_check or total_rows < 2:
        return []

    resolved = _resolve_grid(page_image_path, total_rows, total_cols, detected=detected)
    if resolved is None:
        return []

    straight_img, row_bands, col_bands = resolved
    if len(row_bands) != total_rows:
        return []

    gray = to_grayscale(straight_img)
    img_h, img_w = gray.shape[:2]
    inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )

    groups: list[tuple[int, int, int]] = []
    for col_idx in cols_to_check:
        if not (0 <= col_idx < total_cols):
            continue
        x1, x2 = map_column_band(col_bands, col_idx, total_cols)
        ww = x2 - x1
        if ww < 12:
            continue
        ix1 = max(0, x1 + max(3, int(round(ww * 0.15))))
        ix2 = min(img_w, x2 - max(3, int(round(ww * 0.15))))
        if ix2 - ix1 < 8:
            continue

        hk_w = max(12, min(40, int(round((ix2 - ix1) * 0.50))))
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (hk_w, 1))

        run_start = 0
        for row_idx in range(total_rows - 1):
            y_div = row_bands[row_idx][1]
            sub = inv[max(0, y_div - 10) : min(img_h, y_div + 11), ix1:ix2]
            if sub.size == 0:
                merged = False
            else:
                hl = cv2.morphologyEx(sub, cv2.MORPH_OPEN, h_kernel)
                cov = float(hl.max(axis=0).mean() / 255.0)
                merged = cov < min_h_divider_coverage

            if not merged:
                if row_idx > run_start:
                    groups.append((col_idx, run_start, row_idx))
                run_start = row_idx + 1

        if (total_rows - 1) > run_start:
            groups.append((col_idx, run_start, total_rows - 1))

    return groups


def build_merged_cell_spans(
    page_image_path: Path | None,
    *,
    headers: list[str],
    total_rows: int,
    total_cols: int,
) -> dict[tuple[int, int], tuple[int, int]]:
    """Return `{(row_index, col_index): (span_start_col, span_end_col)}` for merged grid cells."""
    if page_image_path is None or not page_image_path.is_file() or not headers:
        return {}

    resolved = _resolve_grid(page_image_path, total_rows, total_cols)
    if resolved is None:
        return {}

    spans: dict[tuple[int, int], tuple[int, int]] = {}
    upper_col, lower_col, sample_cols = detect_spec_columns(headers)

    if upper_col is not None and lower_col is not None and lower_col == upper_col + 1:
        merged_spec_rows = detect_merged_column_pair_rows(
            page_image_path,
            total_rows=total_rows,
            total_cols=total_cols,
            left_col=upper_col,
            right_col=lower_col,
            detected=resolved,
        )
        for row_idx in merged_spec_rows:
            spans[(row_idx, upper_col)] = (upper_col, lower_col)
            spans[(row_idx, lower_col)] = (upper_col, lower_col)

    if len(sample_cols) >= 2:
        s_start = min(sample_cols)
        s_end = max(sample_cols)
        merged_sample_rows = detect_merged_sample_rows(
            page_image_path,
            total_rows=total_rows,
            total_cols=total_cols,
            sample_start_col=s_start,
            sample_end_col=s_end,
            detected=resolved,
        )
        for row_idx in merged_sample_rows:
            for col_idx in range(s_start, s_end + 1):
                spans[(row_idx, col_idx)] = (s_start, s_end)

    # Also detect wide note-row Parameter boxes spanning across empty Spec/CTQ columns
    # up to Measurement Method (so symbol re-reads never clip the right half of the text).
    param_col = next((i for i, h in enumerate(headers) if "parameter" in (h or "").strip().lower()), None)
    method_col = next(
        (i for i, h in enumerate(headers) if "method" in (h or "").strip().lower() or "instrument" in (h or "").strip().lower()),
        None,
    )
    if param_col is not None and method_col is not None and method_col - param_col >= 2:
        straight_img, row_bands, col_bands = resolved
        if len(row_bands) == total_rows:
            gray = to_grayscale(straight_img)
            img_w = gray.shape[1]
            inv = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
            )
            divider_xs = [
                map_column_band(col_bands, col_idx, total_cols)[0]
                for col_idx in range(param_col + 1, method_col)
            ]
            for row_idx, (y1, y2) in enumerate(row_bands):
                rh = y2 - y1
                if rh < 10:
                    continue
                k_h = max(12, min(25, int(round(rh * 0.68))))
                row_v = cv2.morphologyEx(inv[y1:y2, :], cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_h)))
                iy1 = max(1, int(round(rh * 0.15)))
                iy2 = min(rh - 1, rh - max(1, int(round(rh * 0.15))))
                if iy2 <= iy1:
                    iy1, iy2 = 0, rh
                all_absent = True
                for dx in divider_xs:
                    strip = row_v[iy1:iy2, max(0, dx - 5) : min(img_w, dx + 6)]
                    if strip.size > 0 and float(strip.max(axis=1).mean() / 255.0) >= 0.45:
                        all_absent = False
                        break
                if all_absent:
                    spans[(row_idx, param_col)] = (param_col, method_col - 1)

    return spans


def find_blank_ink_cells(
    page_image_path: Path | None,
    *,
    total_rows: int,
    total_cols: int,
    cells: list[Any],
    skip_spans: set[tuple[int, int]] | None = None,
    ink_threshold: float = 0.004,
) -> set[str]:
    """Return cell IDs claimed non-empty whose interior image region contains almost no ink.

    Designed to catch hallucinated/copied marks (e.g. ``"-"`` or ``"ok"`` copied from
    a neighboring row into a physically blank cell) without hardcoding column names.
    """
    if page_image_path is None or not page_image_path.is_file() or not cells:
        return set()

    resolved = _resolve_grid(page_image_path, total_rows, total_cols)
    if resolved is None:
        return set()

    straight_img, row_bands, col_bands = resolved
    if len(row_bands) != total_rows:
        return set()

    gray = to_grayscale(straight_img)
    inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    img_h, img_w = inv.shape[:2]
    ignored = skip_spans or set()

    ink_by_cell: list[tuple[str, float]] = []
    any_ink_present = False
    for cell in cells:
        text = (cell.value or "").strip()
        if not text:
            continue
        if (cell.row_index, cell.col_index) in ignored:
            continue
        if not (0 <= cell.row_index < len(row_bands)):
            continue

        y1, y2 = row_bands[cell.row_index]
        x1, x2 = map_column_band(col_bands, cell.col_index, total_cols)
        hh = y2 - y1
        ww = x2 - x1
        if hh < 8 or ww < 8:
            continue

        yy1 = max(0, y1 + max(2, int(round(hh * 0.22))))
        yy2 = min(img_h, y2 - max(2, int(round(hh * 0.22))))
        xx1 = max(0, x1 + max(2, int(round(ww * 0.22))))
        xx2 = min(img_w, x2 - max(2, int(round(ww * 0.22))))
        if yy2 <= yy1 or xx2 <= xx1:
            continue

        patch = inv[yy1:yy2, xx1:xx2]
        ink_ratio = float((patch > 0).mean())
        if ink_ratio >= ink_threshold:
            any_ink_present = True
        ink_by_cell.append((cell.id, ink_ratio))

    # Avoid flagging an entire page if a scan is washed out or has no drawn ink at all.
    if not any_ink_present:
        return set()

    flagged = {cell_id for cell_id, ratio in ink_by_cell if ratio < ink_threshold}
    # Safety net: if > 30% of claimed non-empty cells look blank on a real table,
    # treat it as likely grid misalignment rather than flooding second_pass & review.
    if len(ink_by_cell) >= 12 and (len(flagged) / len(ink_by_cell)) > 0.30:
        logger.warning(
            "Skipping blank-ink flags on %s: %d/%d non-empty cells looked blank (possible grid mismatch)",
            page_image_path,
            len(flagged),
            len(ink_by_cell),
        )
        return set()

    return flagged
