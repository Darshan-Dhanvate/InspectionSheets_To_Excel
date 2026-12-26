"""Tests for image and PDF preprocessing in app/pipeline/preprocess.py."""

from __future__ import annotations

from pathlib import Path

import cv2
import pymupdf
import numpy as np
import pytest
from sqlmodel import Session, SQLModel

from app.database import create_db_engine
from app.models import Job
from app.pipeline import preprocess


def _make_skewed_inspection_sheet(angle_deg: float = 5.5) -> np.ndarray:
    """Create a realistic noisy, unevenly lit, rotated inspection sheet photo."""
    height, width = 900, 1200
    canvas = np.full((height, width, 3), 240, dtype=np.uint8)

    # Simulate uneven lighting gradient
    yy, xx = np.mgrid[0:height, 0:width]
    shade = (25 * (xx / width) + 20 * (yy / height)).astype(np.uint8)
    canvas = np.clip(canvas.astype(np.int16) - shade[:, :, None], 160, 255).astype(np.uint8)

    # Draw table border and horizontal/vertical grid lines
    cv2.rectangle(canvas, (100, 120), (1100, 780), (30, 30, 30), 3)
    for y in range(200, 780, 90):
        cv2.line(canvas, (100, y), (1100, y), (40, 40, 40), 2)
    for x in (340, 620, 860):
        cv2.line(canvas, (x, 120), (x, 780), (40, 40, 40), 2)

    cv2.putText(canvas, "DAILY INSPECTION LOG", (140, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
    rows = [
        ("Pump Temp (C)", "62.4", "OK", "A.R."),
        ("Pressure (bar)", "4.18", "OK", "A.R."),
        ("Vibration", "0.92", "CHECK", "M.K."),
        ("Oil Level", "HIGH", "OK", "M.K."),
        ("Valve Seal", "DRY", "OK", "S.P."),
        ("Flow Rate", "145.0", "OK", "S.P."),
    ]
    for idx, (label, val, status, init) in enumerate(rows):
        y = 260 + idx * 90
        cv2.putText(canvas, label, (120, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (25, 25, 25), 2)
        cv2.putText(canvas, val, (370, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 80), 2)
        cv2.putText(canvas, status, (650, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (25, 25, 25), 2)
        cv2.putText(canvas, init, (900, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (25, 25, 25), 2)

    # Rotate sheet to introduce camera skew
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), -angle_deg, 1.0)
    skewed = cv2.warpAffine(canvas, matrix, (width, height), borderValue=(200, 200, 200))

    # Add light Gaussian noise
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 6.0, skewed.shape)
    noisy = np.clip(skewed.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def test_clean_image_grayscale_deskew_and_db_update(tmp_path: Path) -> None:
    src = tmp_path / "sheet_photo.jpg"
    sheet = _make_skewed_inspection_sheet(angle_deg=5.5)
    cv2.imwrite(str(src), sheet)

    input_gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
    skew_before = abs(preprocess.detect_skew_angle(input_gray))
    assert skew_before > 3.0

    engine = create_db_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        job = Job(template_name="daily_log", source_file=str(src))
        session.add(job)
        session.commit()
        session.refresh(job)

        out_dir = tmp_path / "cleaned" / job.id
        cleaned_path = preprocess.clean_image(src, output_dir=out_dir, job_id=job.id, session=session)

        assert cleaned_path == out_dir / "page_1.png"
        assert cleaned_path.is_file()

        cleaned = cv2.imread(str(cleaned_path), cv2.IMREAD_UNCHANGED)
        assert cleaned is not None
        assert cleaned.ndim == 2  # grayscale output
        skew_after = abs(preprocess.detect_skew_angle(cleaned))
        assert skew_after < 1.5, f"Expected deskewed sheet, got {skew_after:.2f} deg"

        session.refresh(job)
        assert job.cleaned_file == str(cleaned_path)
        assert job.page_count == 1


def test_clean_multipage_pdf_renders_at_200_dpi(tmp_path: Path) -> None:
    pdf_path = tmp_path / "multi_page.pdf"
    doc = pymupdf.open()
    for page_num in (1, 2):
        page = doc.new_page(width=612, height=792)  # US Letter (8.5 x 11 in)
        page.insert_text((72, 100), f"Inspection Sheet Page {page_num}", fontsize=18)
        page.draw_rect(pymupdf.Rect(72, 140, 540, 600), width=1.5)
    doc.save(str(pdf_path))
    doc.close()

    out_dir = tmp_path / "cleaned_pdf"
    pages = preprocess.preprocess_document(pdf_path, output_dir=out_dir, dpi=200)
    assert len(pages) == 2
    assert [p.name for p in pages] == ["page_1.png", "page_2.png"]

    first = cv2.imread(str(pages[0]), cv2.IMREAD_UNCHANGED)
    assert first is not None
    assert first.ndim == 2
    # Content-cropped page at 200 DPI should remain high resolution (smaller than or equal to full 1700x2200).
    assert 800 <= first.shape[1] <= 1710
    assert 900 <= first.shape[0] <= 2210


def test_clean_blank_image_does_not_crash() -> None:
    blank = np.full((300, 400), 255, dtype=np.uint8)
    assert preprocess.detect_skew_angle(blank) == 0.0


def test_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        preprocess.clean_image("nonexistent_image.png")
