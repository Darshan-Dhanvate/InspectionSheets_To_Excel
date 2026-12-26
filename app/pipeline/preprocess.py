"""Stage 1: Image and PDF preprocessing.

Pipeline steps applied per page:
1. Render PDF pages at 200 DPI via PyMuPDF (or decode JPG/PNG via OpenCV).
2. Convert to grayscale.
3. Denoise with Non-Local Means (`cv2.fastNlMeansDenoising`).
4. Enhance local contrast with CLAHE.
5. Detect and correct skew using Hough lines (with `minAreaRect` fallback).
6. Save cleaned PNGs to `uploads/cleaned/<job_id>/page_N.png` and update
   `Job.cleaned_file` and `Job.page_count` when a `job_id` is supplied.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from sqlmodel import Session

from app.config import PROJECT_ROOT
from app.logging_config import get_stage_logger, log_pipeline_event
from app.models import Job

STAGE = "preprocess"
logger = get_stage_logger(STAGE)

DEFAULT_CLEANED_ROOT = PROJECT_ROOT / "uploads" / "cleaned"
DEFAULT_PDF_DPI = 300
MAX_SKEW_DEGREES = 15.0
MIN_SKEW_DEGREES = 0.25
_CONTENT_CROP_MIN_MARGIN_RATIO = 0.05
_CONTENT_CROP_PADDING_RATIO = 0.02


def _load_image_unicode_safe(path: Path) -> np.ndarray:
    """Decode an image file safely on Windows paths containing Unicode characters."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        raise ValueError(f"Image file is empty or unreadable: {path}")
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to decode image file: {path}")
    return image


def _save_png_unicode_safe(path: Path, image: np.ndarray) -> None:
    """Encode and write a PNG image safely on Windows paths containing Unicode characters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise IOError(f"Failed to encode cleaned PNG for {path}")
    encoded.tofile(str(path))


def _render_pdf_pages(pdf_path: Path, dpi: int = DEFAULT_PDF_DPI) -> list[np.ndarray]:
    """Render each page of a PDF document to a BGR numpy array at `dpi`."""
    pages: list[np.ndarray] = []
    with pymupdf.open(str(pdf_path)) as doc:
        if doc.page_count == 0:
            raise ValueError(f"PDF has no pages: {pdf_path}")
        for page in doc:
            pixmap = page.get_pixmap(dpi=dpi, alpha=False)
            array = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height, pixmap.width, pixmap.n
            )
            if pixmap.n == 3:
                bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
            elif pixmap.n == 1:
                bgr = array.copy()
            else:
                bgr = cv2.cvtColor(array[:, :, :3], cv2.COLOR_RGB2BGR)
            pages.append(bgr)
    return pages


def _detect_skew_hough(gray: np.ndarray) -> float | None:
    """Estimate document skew angle in degrees via probabilistic Hough lines."""
    height, width = gray.shape[:2]
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    min_line_length = max(40, int(min(height, width) * 0.15))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=80,
        minLineLength=min_line_length,
        maxLineGap=20,
    )
    if lines is None:
        return None

    angles: list[float] = []
    for line in lines[:, 0]:
        x1, y1, x2, y2 = line
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0:
            continue
        if dx < 0:
            dx, dy = -dx, -dy
        angle = math.degrees(math.atan2(dy, dx))
        if abs(angle) <= MAX_SKEW_DEGREES:
            angles.append(angle)

    if len(angles) < 3:
        return None
    return float(np.median(angles))


def _detect_skew_min_area_rect(gray: np.ndarray) -> float | None:
    """Fallback skew estimator using `cv2.minAreaRect` over foreground pixels."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Connect nearby text glyphs into horizontal blocks for a more stable box angle.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    coords = np.column_stack(np.where(dilated > 0))
    if coords.shape[0] < 100:
        return None

    # Convert (row, col) -> (x, y) for minAreaRect.
    points = coords[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(points)
    angle = float(rect[-1])
    if angle < -45.0:
        angle += 90.0
    elif angle > 45.0:
        angle -= 90.0
    if abs(angle) > MAX_SKEW_DEGREES:
        return None
    return angle


def detect_skew_angle(gray: np.ndarray) -> float:
    """Return estimated skew angle in degrees (positive = tilted down-right)."""
    angle = _detect_skew_hough(gray)
    if angle is None:
        angle = _detect_skew_min_area_rect(gray)
    if angle is None or abs(angle) < MIN_SKEW_DEGREES:
        return 0.0
    return angle


def _rotate_image(image: np.ndarray, angle_degrees: float) -> np.ndarray:
    """Rotate `image` counter-clockwise by `angle_degrees` around its center."""
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _crop_to_content(gray: np.ndarray) -> np.ndarray:
    """Trim large empty outer margins so handwritten text keeps higher resolution."""
    height, width = gray.shape[:2]
    # Use a gentle threshold to ignore faint scanner edge dust while preserving ink/lines.
    _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    cleaned_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    dilated = cv2.dilate(cleaned_mask, kernel, iterations=1)
    coords = cv2.findNonZero(dilated)
    if coords is None:
        return gray

    x, y, w, h = cv2.boundingRect(coords)
    # Only crop when outer whitespace is significant (>= 5% of page on any axis)
    # and the bounding box still represents a substantial region of the page.
    if w < width * 0.25 or h < height * 0.15:
        return gray
    margin_removed_ratio = 1.0 - (w * h) / float(width * height)
    if margin_removed_ratio < _CONTENT_CROP_MIN_MARGIN_RATIO * 2:
        return gray

    pad_x = int(width * _CONTENT_CROP_PADDING_RATIO)
    pad_y = int(height * _CONTENT_CROP_PADDING_RATIO)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)
    return gray[y1:y2, x1:x2]


def _clean_page_array(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Run grayscale -> denoise -> CLAHE -> deskew -> content crop on a single page."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Use fastNlMeansDenoising for moderate sizes; bilateralFilter keeps very large
    # 300 DPI pages fast while still reducing grain around fine handwriting.
    pixels = gray.shape[0] * gray.shape[1]
    if pixels > 3_000_000:
        denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
    else:
        denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    angle = detect_skew_angle(enhanced)
    if angle != 0.0:
        deskewed = _rotate_image(enhanced, angle)
    else:
        deskewed = enhanced

    cleaned = _crop_to_content(deskewed)
    return cleaned, angle


def _update_job_record(job_id: str, cleaned_file: Path, page_count: int, session: Session | None) -> None:
    """Persist `cleaned_file` and `page_count` to the `Job` row."""
    if session is not None:
        job = session.get(Job, job_id)
        if job is not None:
            job.cleaned_file = str(cleaned_file)
            job.page_count = page_count
            session.add(job)
            session.commit()
        return

    from app.database import get_engine

    try:
        engine = get_engine()
    except RuntimeError:
        return

    with Session(engine) as db:
        job = db.get(Job, job_id)
        if job is not None:
            job.cleaned_file = str(cleaned_file)
            job.page_count = page_count
            db.add(job)
            db.commit()


def preprocess_document(
    input_path: Path | str,
    output_dir: Path | str | None = None,
    *,
    job_id: str | None = None,
    session: Session | None = None,
    dpi: int = DEFAULT_PDF_DPI,
    options: dict[str, Any] | None = None,
) -> list[Path]:
    """Preprocess an image or PDF inspection document into cleaned PNG pages.

    Saves pages to `<output_dir>/page_N.png` (defaulting to
    `uploads/cleaned/<job_id or stem>/page_N.png`). When `job_id` is supplied,
    updates `Job.cleaned_file` to `page_1.png` and sets `Job.page_count`.
    """
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")

    effective_dpi = int((options or {}).get("dpi", dpi))
    target_dir = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_CLEANED_ROOT / (job_id or src.stem)
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    start = time.monotonic()
    log_pipeline_event(
        logger,
        STAGE,
        "start",
        job_id=job_id,
        input_path=str(src),
        output_dir=str(target_dir),
        dpi=effective_dpi,
    )

    try:
        if src.suffix.lower() == ".pdf":
            raw_pages = _render_pdf_pages(src, dpi=effective_dpi)
        else:
            raw_pages = [_load_image_unicode_safe(src)]

        cleaned_paths: list[Path] = []
        for idx, page_img in enumerate(raw_pages, start=1):
            cleaned_img, skew_angle = _clean_page_array(page_img)
            out_path = target_dir / f"page_{idx}.png"
            _save_png_unicode_safe(out_path, cleaned_img)
            cleaned_paths.append(out_path)
            log_pipeline_event(
                logger,
                STAGE,
                "page_cleaned",
                job_id=job_id,
                page=idx,
                skew_angle_deg=round(skew_angle, 2),
                output_path=str(out_path),
                width=int(cleaned_img.shape[1]),
                height=int(cleaned_img.shape[0]),
            )

        if job_id is not None and cleaned_paths:
            _update_job_record(job_id, cleaned_paths[0], len(cleaned_paths), session)

        duration_ms = (time.monotonic() - start) * 1000
        log_pipeline_event(
            logger,
            STAGE,
            "completed",
            job_id=job_id,
            duration_ms=duration_ms,
            page_count=len(cleaned_paths),
            cleaned_file=str(cleaned_paths[0]) if cleaned_paths else None,
        )
        return cleaned_paths
    except Exception as exc:
        duration_ms = (time.monotonic() - start) * 1000
        log_pipeline_event(
            logger,
            STAGE,
            "failed",
            job_id=job_id,
            level=logging.ERROR,
            duration_ms=duration_ms,
            error=str(exc),
        )
        raise


def clean_image(
    path: Path | str,
    *,
    output_dir: Path | str | None = None,
    job_id: str | None = None,
    session: Session | None = None,
    dpi: int = DEFAULT_PDF_DPI,
) -> Path:
    """Clean an inspection sheet image or PDF and return the path to `page_1.png`."""
    cleaned_paths = preprocess_document(
        path,
        output_dir=output_dir,
        job_id=job_id,
        session=session,
        dpi=dpi,
    )
    return cleaned_paths[0]
