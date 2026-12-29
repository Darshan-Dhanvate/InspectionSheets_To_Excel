"""Unit tests for app/pipeline/validator.py and app/pipeline/second_pass.py."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from sqlmodel import Session, SQLModel, select

from app.database import create_db_engine
from app.models import AuditLog, Cell, CellStatus, Job
from app.pipeline import second_pass, validator
from app.services.gemini_client import GeminiClient


@pytest.fixture()
def session():
    engine = create_db_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    try:
        with Session(engine) as db:
            yield db
    finally:
        engine.dispose()


def _make_grid_image(path: Path, width: int = 800, height: int = 600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), 245, dtype=np.uint8)
    for r in range(1, 3):
        cv2.line(img, (0, r * 200), (width, r * 200), (20, 20, 20), 2)
    for c in range(1, 4):
        cv2.line(img, (c * 200, 0), (c * 200, height), (20, 20, 20), 2)
    assert cv2.imwrite(str(path), img)
    return path


def test_validator_marks_statuses_and_writes_summary_audit_log(session: Session) -> None:
    job = Job(template_name="thickness_check", source_file="uploads/sheet.png")
    session.add(job)
    session.commit()
    session.refresh(job)

    cells = [
        # ok (within range, high confidence)
        Cell(job_id=job.id, page=1, row_index=0, col_index=2, value="10.2", confidence=0.95),
        # rule_violation (below min 8.0)
        Cell(job_id=job.id, page=1, row_index=1, col_index=2, value="7.4", confidence=0.98),
        # rule_violation (above max 12.0)
        Cell(job_id=job.id, page=1, row_index=2, col_index=2, value="13.1", confidence=0.92),
        # rule_violation (missing when required)
        Cell(job_id=job.id, page=1, row_index=3, col_index=2, value=None, confidence=0.99),
        # rule_violation (non-numeric when min/max defined)
        Cell(job_id=job.id, page=1, row_index=4, col_index=2, value="abc", confidence=0.95),
        # low_confidence (within range, confidence < 0.85)
        Cell(job_id=job.id, page=1, row_index=5, col_index=2, value="9.5", confidence=0.68),
        # empty (optional column 0)
        Cell(job_id=job.id, page=1, row_index=0, col_index=0, value="", confidence=0.99),
        # ok (optional column 1)
        Cell(job_id=job.id, page=1, row_index=0, col_index=1, value="OK", confidence=0.90),
    ]
    session.add_all(cells)
    session.commit()

    rules = {
        "columns": [
            {"index": 2, "name": "thickness_mm", "min": 8.0, "max": 12.0, "required": True}
        ]
    }
    counts = validator.validate(job, rules=rules, session=session)
    assert counts == {
        "ok": 2,
        "empty": 1,
        "low_confidence": 1,
        "rule_violation": 4,
    }

    refreshed = session.exec(
        select(Cell).where(Cell.job_id == job.id).order_by(Cell.col_index.asc(), Cell.row_index.asc())
    ).all()
    by_pos = {(c.row_index, c.col_index): c.status for c in refreshed}
    assert by_pos[(0, 0)] == CellStatus.EMPTY
    assert by_pos[(0, 1)] == CellStatus.OK
    assert by_pos[(0, 2)] == CellStatus.OK
    assert by_pos[(1, 2)] == CellStatus.RULE_VIOLATION
    assert by_pos[(2, 2)] == CellStatus.RULE_VIOLATION
    assert by_pos[(3, 2)] == CellStatus.RULE_VIOLATION
    assert by_pos[(4, 2)] == CellStatus.RULE_VIOLATION
    assert by_pos[(5, 2)] == CellStatus.LOW_CONFIDENCE

    summary_logs = session.exec(
        select(AuditLog).where(AuditLog.job_id == job.id, AuditLog.action == "validation_completed")
    ).all()
    assert len(summary_logs) == 1
    assert json.loads(summary_logs[0].detail)["counts"] == counts


def test_second_pass_crops_and_resolves_flagged_cells(session: Session, tmp_path: Path) -> None:
    cleaned_page = _make_grid_image(tmp_path / "cleaned" / "page_1.png")
    job = Job(
        template_name="grid_test",
        source_file=str(cleaned_page),
        cleaned_file=str(cleaned_page),
        page_count=1,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    # 3 rows x 4 cols grid (cells present at max row=2, max col=3)
    c_ok = Cell(job_id=job.id, page=1, row_index=0, col_index=0, value="1.0", confidence=0.98, status=CellStatus.OK)
    c_match = Cell(
        job_id=job.id,
        page=1,
        row_index=1,
        col_index=2,
        value="9.5",
        confidence=0.70,
        status=CellStatus.LOW_CONFIDENCE,
    )
    c_high_conf = Cell(
        job_id=job.id,
        page=1,
        row_index=2,
        col_index=3,
        value="12.8",
        confidence=0.60,
        status=CellStatus.RULE_VIOLATION,
    )
    c_still_flagged = Cell(
        job_id=job.id,
        page=1,
        row_index=1,
        col_index=1,
        value="7.1",
        confidence=0.55,
        status=CellStatus.RULE_VIOLATION,
    )
    session.add_all([c_ok, c_match, c_high_conf, c_still_flagged])
    session.commit()

    mock_client = MagicMock(spec=GeminiClient)
    mock_client.model = "gemini-3.5-flash-lite"
    # Order processed: (1,1) c_still_flagged, (1,2) c_match, (2,3) c_high_conf
    mock_client.generate_json.side_effect = [
        {"value": "7.4", "raw_text": "7.4", "confidence": 0.72},   # mismatch + < 0.95 -> stays flagged
        {"value": "9.50", "raw_text": "9.5", "confidence": 0.80},  # matches 9.5 -> ok
        {"value": "11.2", "raw_text": "11.2", "confidence": 0.97}, # >= 0.95 -> ok
    ]

    crops_root = tmp_path / "crops"
    updated = second_pass.recheck_flagged(
        job,
        gemini_client=mock_client,
        session=session,
        crops_root=crops_root,
    )
    assert len(updated) == 3
    assert mock_client.generate_json.call_count == 3

    for cell in updated:
        crop_file = crops_root / job.id / f"{cell.id}.png"
        assert crop_file.is_file()
        crop_img = cv2.imread(str(crop_file), cv2.IMREAD_UNCHANGED)
        assert crop_img is not None and crop_img.size > 0

    session.refresh(c_still_flagged)
    session.refresh(c_match)
    session.refresh(c_high_conf)
    assert c_still_flagged.second_pass_value == "7.4"
    assert c_still_flagged.value == "7.1"
    assert c_still_flagged.status == CellStatus.RULE_VIOLATION
    assert c_match.second_pass_value == "9.50"
    assert c_match.status == CellStatus.OK
    # Differing high-confidence read on a rule_violation must NEVER auto-mark OK or overwrite value.
    assert c_high_conf.second_pass_value == "11.2"
    assert c_high_conf.value == "12.8"
    assert c_high_conf.status == CellStatus.RULE_VIOLATION


def test_validator_auto_detects_sheet_spec_violations_and_outliers(
    session: Session,
    tmp_path: Path,
) -> None:
    from app.pipeline.gemini_reader import save_page_metadata

    cleaned_page = tmp_path / "cleaned" / "page_1.png"
    cleaned_page.parent.mkdir(parents=True, exist_ok=True)
    cleaned_page.write_bytes(b"png")

    headers = [
        "Item",
        "Parameter",
        "Spec Upper",
        "Spec Lower",
        "Method",
        "1",
        "2",
        "3",
        "4",
        "5",
        "Remark",
    ]
    save_page_metadata(cleaned_page, metadata={"Supplier Name": "Test Co"}, headers=headers)

    job = Job(
        template_name="no_rules_uploaded",
        source_file=str(cleaned_page),
        cleaned_file=str(cleaned_page),
        page_count=1,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    # Even with all cells reporting constant confidence 0.95 and NO rules.json:
    # - 21.85 exceeds printed Upper=21.80 -> rule_violation
    # - 58.04 is below printed Lower=58.70 -> rule_violation
    row0 = [
        Cell(job_id=job.id, page=1, row_index=0, col_index=0, value="24", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=0, col_index=1, value="Hole depth", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=0, col_index=2, value="21.80", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=0, col_index=3, value="21.70", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=0, col_index=4, value="Depth Vernier", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=0, col_index=5, value="21.75", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=0, col_index=6, value="21.77", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=0, col_index=7, value="21.74", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=0, col_index=8, value="21.85", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=0, col_index=9, value="21.76", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=0, col_index=10, value="ok", confidence=0.95),
    ]
    row1 = [
        Cell(job_id=job.id, page=1, row_index=1, col_index=0, value="39", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=1, col_index=1, value="Hole depth", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=1, col_index=2, value="59.30", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=1, col_index=3, value="58.70", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=1, col_index=4, value="Depth Vernier", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=1, col_index=5, value="58.96", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=1, col_index=6, value="58.97", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=1, col_index=7, value="58.04", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=1, col_index=8, value="59.02", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=1, col_index=9, value="59.00", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=1, col_index=10, value="ok", confidence=0.95),
    ]
    session.add_all(row0 + row1)
    session.commit()

    counts = validator.validate(job, rules={}, session=session)
    assert counts["rule_violation"] == 2

    log = session.exec(
        select(AuditLog).where(AuditLog.job_id == job.id, AuditLog.action == "validation_completed")
    ).one()
    detail = json.loads(log.detail)
    assert detail["auto_spec_violations"] == 2
    assert detail["constant_confidence_warning"] is True


def test_second_pass_does_not_clear_rule_violation_on_repeat(session: Session, tmp_path: Path) -> None:
    cleaned_page = _make_grid_image(tmp_path / "cleaned" / "page_1.png")
    job = Job(
        template_name="repeat_check",
        source_file=str(cleaned_page),
        cleaned_file=str(cleaned_page),
        page_count=1,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    bad = Cell(
        job_id=job.id,
        page=1,
        row_index=0,
        col_index=0,
        value="58.04",
        confidence=0.90,
        status=CellStatus.RULE_VIOLATION,
    )
    session.add(bad)
    session.commit()

    mock_client = MagicMock(spec=GeminiClient)
    mock_client.model = "gemini-3.5-flash-lite"
    # Even if Gemini repeats "58.04" with high confidence, rule_violation stays flagged for human sign-off!
    mock_client.generate_json.return_value = {"value": "58.04", "raw_text": "58.04", "confidence": 0.98}

    second_pass.recheck_flagged(job, gemini_client=mock_client, session=session, crops_root=tmp_path / "crops")
    session.refresh(bad)
    assert bad.second_pass_value == "58.04"
    assert bad.status == CellStatus.RULE_VIOLATION


def test_crop_cell_region_detects_tilted_variable_grid_with_headers_and_notes(tmp_path: Path) -> None:
    """Crop must hit the real target cell despite header block, NOTES bar, signature box, and tilt."""
    width, height = 1200, 900
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    # Top metadata banner (~180 px), 2-row header (30+30), 6 data rows (40 px each),
    # thin NOTES divider (18 px), 3 more data rows (40 px each), tall signature box (130 px).
    # Total logical data rows = 9.
    y_lines = [180, 210, 240, 280, 320, 360, 400, 440, 480, 498, 538, 578, 618, 748]
    # Variable-width columns: narrow, narrow, wide Parameter, Spec, Sample 1..4, Remark (9 cols).
    x_lines = [40, 80, 120, 360, 480, 620, 760, 900, 1040, 1160]

    for y in y_lines:
        cv2.line(img, (x_lines[0], y), (x_lines[-1], y), (0, 0, 0), 2)
    for x in x_lines:
        cv2.line(img, (x, y_lines[0]), (x, y_lines[-1]), (0, 0, 0), 2)

    # Paint a solid dark target marker strictly inside logical data row 4 (between 400..440)
    # and col 6 (between 760..900).
    target_x = (x_lines[6] + x_lines[7]) // 2
    target_y = (y_lines[6] + y_lines[7]) // 2  # y_lines[2..7] are rows 0..4 (below 2 header rows)
    cv2.rectangle(img, (target_x - 22, target_y - 10), (target_x + 22, target_y + 10), (0, 0, 0), -1)

    # Apply a realistic residual ~0.5° tilt before saving.
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), -0.5, 1.0)
    tilted = cv2.warpAffine(
        img, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )

    page_path = tmp_path / "tilted_page.png"
    assert cv2.imwrite(str(page_path), tilted)

    crop_path = tmp_path / "crop_target.png"
    second_pass.crop_cell_region(
        page_path,
        row_index=4,
        col_index=6,
        total_rows=9,
        total_cols=9,
        output_path=crop_path,
    )
    crop = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
    assert crop is not None and crop.size > 0
    # Crop should be roughly one cell (~40x140 + padding), NOT a huge proportional slice.
    assert 40 <= crop.shape[0] <= 90
    assert 130 <= crop.shape[1] <= 240
    # The center of the cropped cell must contain the dark target marker pixels.
    ch, cw = crop.shape
    center_patch = crop[ch // 4 : (3 * ch) // 4, cw // 4 : (3 * cw) // 4]
    assert (center_patch < 80).sum() > 200



def test_second_pass_keeps_both_reads_and_flags_on_conflict_or_out_of_limits(
    session: Session,
    tmp_path: Path,
) -> None:
    """Reproduces Item 24 Sample 9: '21.875' vs '15.01' under 21.70–21.80 limits must stay flagged."""
    from app.pipeline.gemini_reader import save_page_metadata

    cleaned_page = _make_grid_image(tmp_path / "cleaned" / "page_1.png")
    save_page_metadata(
        cleaned_page,
        metadata={"Rev": "R"},
        headers=["Item", "Parameter", "Spec Upper", "Spec Lower", "Method", "1", "Remark"],
    )

    job = Job(
        template_name="item24_regression",
        source_file=str(cleaned_page),
        cleaned_file=str(cleaned_page),
        page_count=1,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    cells = [
        Cell(job_id=job.id, page=1, row_index=0, col_index=0, value="24", confidence=0.99),
        Cell(job_id=job.id, page=1, row_index=0, col_index=1, value="Hole depth", confidence=0.98),
        Cell(job_id=job.id, page=1, row_index=0, col_index=2, value="21.80", confidence=0.98),
        Cell(job_id=job.id, page=1, row_index=0, col_index=3, value="21.70", confidence=0.98),
        Cell(job_id=job.id, page=1, row_index=0, col_index=4, value="Depth Vernier", confidence=0.95),
        Cell(
            job_id=job.id,
            page=1,
            row_index=0,
            col_index=5,
            value="21.875",
            confidence=0.85,
            status=CellStatus.RULE_VIOLATION,
        ),
        Cell(job_id=job.id, page=1, row_index=0, col_index=6, value="ok", confidence=0.90),
    ]
    session.add_all(cells)
    session.commit()
    target = cells[5]

    mock_client = MagicMock(spec=GeminiClient)
    mock_client.model = "gemini-3.5-flash-lite"
    # Even if Gemini reads "15.01" with 0.99 confidence, it violates [21.70, 21.80] AND differs!
    mock_client.generate_json.return_value = {"value": "15.01", "raw_text": "15.01", "confidence": 0.99}

    second_pass.recheck_flagged(
        job,
        gemini_client=mock_client,
        session=session,
        crops_root=tmp_path / "crops",
        rules={},
    )
    session.refresh(target)
    assert target.value == "21.875"
    assert target.second_pass_value == "15.01"
    assert target.status == CellStatus.RULE_VIOLATION

    # Even if a second read differs on a low_confidence in-range cell, keep both and stay flagged.
    c_conflict = Cell(
        job_id=job.id,
        page=1,
        row_index=0,
        col_index=0,
        value="57",
        confidence=0.70,
        status=CellStatus.LOW_CONFIDENCE,
    )
    session.add(c_conflict)
    session.commit()
    mock_client.generate_json.return_value = {"value": "97", "raw_text": "97", "confidence": 0.98}
    second_pass.recheck_flagged(
        job,
        gemini_client=mock_client,
        session=session,
        crops_root=tmp_path / "crops",
        rules={},
    )
    session.refresh(c_conflict)
    assert c_conflict.value == "57"
    assert c_conflict.second_pass_value == "97"
    assert c_conflict.status == CellStatus.LOW_CONFIDENCE


def test_validator_flags_sequence_anomaly_in_b_no_column(
    session: Session,
    tmp_path: Path,
) -> None:
    """B no sequence 93, 96, 57, 99, 100, 101 should flag '57' as low_confidence."""
    from app.pipeline.gemini_reader import save_page_metadata

    cleaned_page = tmp_path / "cleaned" / "page_1.png"
    cleaned_page.parent.mkdir(parents=True, exist_ok=True)
    cleaned_page.write_bytes(b"png")
    save_page_metadata(cleaned_page, metadata={}, headers=["Item", "B no", "Parameter"])

    job = Job(
        template_name="seq_check",
        source_file=str(cleaned_page),
        cleaned_file=str(cleaned_page),
        page_count=1,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    items = ["35", "36", "37", "38", "39", "40", "41", "43"]
    bnos = ["93", "96", "57", "99", "100", "101", "105", "111"]
    for idx, (item, bno) in enumerate(zip(items, bnos)):
        session.add(Cell(job_id=job.id, page=1, row_index=idx, col_index=0, value=item, confidence=0.99))
        session.add(Cell(job_id=job.id, page=1, row_index=idx, col_index=1, value=bno, confidence=0.99))
        session.add(Cell(job_id=job.id, page=1, row_index=idx, col_index=2, value="Dim", confidence=0.98))
    session.commit()

    counts = validator.validate(job, rules={}, session=session)
    assert counts["low_confidence"] == 1

    flagged = session.exec(
        select(Cell).where(Cell.job_id == job.id, Cell.status == CellStatus.LOW_CONFIDENCE)
    ).all()
    assert len(flagged) == 1
    assert flagged[0].row_index == 2
    assert flagged[0].col_index == 1
    assert flagged[0].value == "57"


def test_validator_flags_phantom_marks_in_blank_grid_row(
    session: Session,
    tmp_path: Path,
) -> None:
    """Hallucinated '-' or 'ok' copied into a physically blank grid row must be flagged."""
    from app.pipeline.gemini_reader import save_page_metadata

    width, height = 800, 320
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    y_lines = [40, 100, 180, 260]
    x_lines = [40, 140, 340, 540, 740]
    for y in y_lines:
        cv2.line(img, (x_lines[0], y), (x_lines[-1], y), (0, 0, 0), 2)
    for x in x_lines:
        cv2.line(img, (x, y_lines[0]), (x, y_lines[-1]), (0, 0, 0), 2)

    # Row 0 has ink in every cell; row 1 only has ink in col 0 and col 1 (col 2 & 3 are BLANK).
    cv2.putText(img, "1", (80, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(img, "A", (230, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.line(img, (410, 140), (470, 140), (0, 0, 0), 3)  # handwritten "-"
    cv2.putText(img, "ok", (620, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    cv2.putText(img, "2", (80, 228), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(img, "B", (230, 228), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    cleaned_page = tmp_path / "cleaned" / "page_1.png"
    cleaned_page.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(cleaned_page), img)
    save_page_metadata(cleaned_page, metadata={}, headers=["Item", "Parameter", "1", "Remark"])

    job = Job(
        template_name="blank_ink_check",
        source_file=str(cleaned_page),
        cleaned_file=str(cleaned_page),
        page_count=1,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    cells = [
        Cell(job_id=job.id, page=1, row_index=0, col_index=0, value="1", confidence=0.98),
        Cell(job_id=job.id, page=1, row_index=0, col_index=1, value="A", confidence=0.98),
        Cell(job_id=job.id, page=1, row_index=0, col_index=2, value="-", confidence=0.95),
        Cell(job_id=job.id, page=1, row_index=0, col_index=3, value="ok", confidence=0.92),
        # Phantom values hallucinated into blank cells on row 1
        Cell(job_id=job.id, page=1, row_index=1, col_index=0, value="2", confidence=0.98),
        Cell(job_id=job.id, page=1, row_index=1, col_index=1, value="B", confidence=0.98),
        Cell(job_id=job.id, page=1, row_index=1, col_index=2, value="-", confidence=0.90),
        Cell(job_id=job.id, page=1, row_index=1, col_index=3, value="ok", confidence=0.90),
    ]
    session.add_all(cells)
    session.commit()

    counts = validator.validate(job, rules={}, session=session)
    assert counts["low_confidence"] == 2
    by_rc = {
        (c.row_index, c.col_index): c
        for c in session.exec(select(Cell).where(Cell.job_id == job.id)).all()
    }
    assert by_rc[(0, 2)].status == CellStatus.OK
    assert by_rc[(0, 3)].status == CellStatus.OK
    assert by_rc[(1, 2)].status == CellStatus.LOW_CONFIDENCE
    assert by_rc[(1, 3)].status == CellStatus.LOW_CONFIDENCE

    audit = session.exec(
        select(AuditLog).where(AuditLog.job_id == job.id, AuditLog.action == "validation_completed")
    ).one()
    assert json.loads(audit.detail)["blank_ink_flags"] == 2


def test_crop_cell_region_expands_across_col_span(tmp_path: Path) -> None:
    """Passing col_span expands the crop box horizontally across merged columns."""
    width, height = 800, 320
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    y_lines = [40, 140, 240]
    x_lines = [40, 240, 440, 640, 760]
    for y in y_lines:
        cv2.line(img, (x_lines[0], y), (x_lines[-1], y), (0, 0, 0), 2)
    for x in (x_lines[0], x_lines[1], x_lines[3], x_lines[4]):
        cv2.line(img, (x, y_lines[0]), (x, y_lines[-1]), (0, 0, 0), 2)
    cv2.line(img, (x_lines[2], y_lines[0]), (x_lines[2], y_lines[1]), (0, 0, 0), 2)

    page_path = tmp_path / "merged_crop_page.png"
    assert cv2.imwrite(str(page_path), img)

    single_crop = tmp_path / "single.png"
    merged_crop = tmp_path / "merged.png"
    second_pass.crop_cell_region(
        page_path, row_index=1, col_index=2, total_rows=2, total_cols=4, output_path=single_crop
    )
    second_pass.crop_cell_region(
        page_path,
        row_index=1,
        col_index=2,
        total_rows=2,
        total_cols=4,
        output_path=merged_crop,
        col_span=(1, 2),
    )
    single_img = cv2.imread(str(single_crop), cv2.IMREAD_GRAYSCALE)
    merged_img = cv2.imread(str(merged_crop), cv2.IMREAD_GRAYSCALE)
    assert merged_img.shape[1] > single_img.shape[1] * 1.5


def test_review_api_exposes_comparison_context_and_no_store_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /api/jobs/{id}/review sets Cache-Control: no-store and returns conflict context."""
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from app.config import get_settings
    from app.database import init_db
    from app.main import create_app
    from app.models import JobStatus
    from app.pipeline.gemini_reader import save_page_metadata

    db_url = f"sqlite:///{(tmp_path / 'review_ctx.db').as_posix()}"
    settings = replace(
        get_settings(),
        database_url=db_url,
        upload_dir=tmp_path / "uploads",
        output_dir=tmp_path / "output",
        rules_dir=tmp_path / "rules",
    )
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    settings.rules_dir.mkdir(parents=True, exist_ok=True)
    engine = init_db(db_url)

    cleaned_page = settings.upload_dir / "cleaned" / "job1" / "page_1.png"
    cleaned_page.parent.mkdir(parents=True, exist_ok=True)
    _make_grid_image(cleaned_page)
    save_page_metadata(
        cleaned_page,
        metadata={},
        headers=["Item", "Spec Upper", "Spec Lower", "Sample 9"],
    )

    with Session(engine) as db:
        job = Job(
            id="job1",
            template_name="review_ctx",
            source_file=str(cleaned_page),
            cleaned_file=str(cleaned_page),
            status=JobStatus.NEEDS_REVIEW,
            page_count=1,
        )
        db.add(job)
        db.flush()
        db.add_all(
            [
                Cell(job_id="job1", page=1, row_index=0, col_index=0, value="24", status=CellStatus.OK),
                Cell(job_id="job1", page=1, row_index=0, col_index=1, value="21.80", status=CellStatus.OK),
                Cell(job_id="job1", page=1, row_index=0, col_index=2, value="21.70", status=CellStatus.OK),
                Cell(
                    job_id="job1",
                    page=1,
                    row_index=0,
                    col_index=3,
                    value="21.85",
                    second_pass_value="21.95",
                    confidence=0.85,
                    status=CellStatus.RULE_VIOLATION,
                ),
            ]
        )
        db.commit()

    app = create_app(settings=settings)
    with TestClient(app) as client:
        resp = client.get("/api/jobs/job1/review?flagged_only=true")
        assert resp.status_code == 200
        assert resp.headers.get("cache-control") == "no-store"
        body = resp.json()
        assert len(body["cells"]) == 1
        cell_data = body["cells"][0]
        assert cell_data["value"] == "21.85"
        assert cell_data["second_pass_value"] == "21.95"
        assert cell_data["column_name"] == "Sample 9"
        assert cell_data["limit_text"] == "21.7 – 21.8"
        assert cell_data["reads_differ"] is True

        html_resp = client.get("/review")
        assert html_resp.status_code == 200
        assert "First Read (AI)" in html_resp.text
        assert "Second Read (Crop)" in html_resp.text
        assert "conflict-banner" in html_resp.text


def test_crop_cell_region_merges_sheared_vertical_line_clusters(tmp_path: Path) -> None:
    """Slight horizontal shear on vertical borders must not split one border into two fake columns."""
    width, height = 1600, 1000
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    y_lines = list(range(120, 881, 38))  # 20 data rows
    x_lines = [60, 120, 320, 440, 560, 680, 800, 920, 1040, 1160, 1280, 1400, 1540]  # 12 cols

    for y in y_lines:
        cv2.line(img, (x_lines[0], y), (x_lines[-1], y), (0, 0, 0), 2)
    # Introduce a 10 px top-to-bottom shear on every vertical border (mimicking scan warp).
    for x in x_lines:
        cv2.line(img, (x, y_lines[0]), (x + 10, y_lines[-1]), (0, 0, 0), 2)

    # Mark logical row 2, col 9 (near right side where shear-induced shifts break alignment).
    tx = (x_lines[9] + x_lines[10]) // 2 + 1
    ty = (y_lines[2] + y_lines[3]) // 2
    cv2.rectangle(img, (tx - 18, ty - 9), (tx + 18, ty + 9), (0, 0, 0), -1)

    page_path = tmp_path / "sheared_page.png"
    assert cv2.imwrite(str(page_path), img)

    crop_path = tmp_path / "crop_sheared.png"
    second_pass.crop_cell_region(
        page_path,
        row_index=2,
        col_index=9,
        total_rows=len(y_lines) - 1,
        total_cols=len(x_lines) - 1,
        output_path=crop_path,
    )
    crop = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
    assert crop is not None and crop.size > 0
    ch, cw = crop.shape
    center_patch = crop[ch // 4 : (3 * ch) // 4, cw // 4 : (3 * cw) // 4]
    assert (center_patch < 80).sum() > 200


def test_detect_grid_bands_skips_full_width_section_divider_and_outer_margin(tmp_path: Path) -> None:
    """Section-divider bars ('Notes') and outer margin strips must not shift row/column bands."""
    from app.pipeline.grid_utils import detect_grid_bands

    width, height = 1200, 720
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    # 1 header (50..120), 3 data rows (120..180, 180..240, 240..300),
    # 1 full-width divider bar with NO internal vertical lines (300..348, h=48 vs 60 -> 0.80 * median!),
    # 3 more data rows (348..408, 408..468, 468..528) => 6 real data rows total.
    y_lines = [50, 120, 180, 240, 300, 348, 408, 468, 528]
    # 6 real cols (50..1050) + 1 phantom right scan-border line at x=1130 (no horizontal lines past 1050!)
    x_lines = [50, 160, 380, 560, 740, 900, 1050]

    for y in y_lines:
        cv2.line(img, (x_lines[0], y), (x_lines[-1], y), (0, 0, 0), 2)
    # Outer left/right borders run full height
    cv2.line(img, (x_lines[0], y_lines[0]), (x_lines[0], y_lines[-1]), (0, 0, 0), 2)
    cv2.line(img, (x_lines[-1], y_lines[0]), (x_lines[-1], y_lines[-1]), (0, 0, 0), 2)
    # Phantom outer scan-edge line outside the table (no horizontal lines cross 1050..1130!)
    cv2.line(img, (1130, y_lines[0]), (1130, y_lines[-1]), (0, 0, 0), 2)
    # Internal vertical dividers drawn on header + top 3 rows + bottom 3 rows ONLY (skipped in divider bar y=300..348!)
    for x in x_lines[1:-1]:
        cv2.line(img, (x, y_lines[0]), (x, 300), (0, 0, 0), 2)
        cv2.line(img, (x, 348), (x, y_lines[-1]), (0, 0, 0), 2)

    # Mark row 0, col 5 (rightmost real cell) to verify neither row nor col shifted!
    cv2.putText(img, "ok", (945, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    page_path = tmp_path / "divider_and_margin.png"
    assert cv2.imwrite(str(page_path), img)

    detected = detect_grid_bands(img, total_rows=6, total_cols=6)
    assert detected is not None
    _, row_bands, col_bands = detected
    assert len(row_bands) == 6
    # Top data row MUST be y=120..180 (not dropped!) and divider bar (300..348) skipped!
    assert row_bands[0][0] <= 125 and row_bands[0][1] <= 185
    assert all(not (y1 >= 295 and y2 <= 355) for y1, y2 in row_bands)
    # Trailing phantom outer margin (1050..1130) MUST be trimmed!
    assert len(col_bands) == 6
    assert col_bands[-1][1] <= 1058


def test_find_blank_ink_cells_aborts_on_runaway_misalignment_ratio(tmp_path: Path) -> None:
    """If >30% of claimed non-empty cells appear blank (>=12 cells), abort rather than spamming flags."""
    from app.pipeline.grid_utils import find_blank_ink_cells

    width, height = 800, 420
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    y_lines = [40, 100, 160, 220, 280, 340]
    x_lines = [40, 220, 400, 580, 760]
    for y in y_lines:
        cv2.line(img, (x_lines[0], y), (x_lines[-1], y), (0, 0, 0), 2)
    for x in x_lines:
        cv2.line(img, (x, y_lines[0]), (x, y_lines[-1]), (0, 0, 0), 2)
    # Draw ink ONLY on row 0 (4 cells); rows 1..3 (12 cells) are completely blank (75% blank!).
    for col_idx in range(4):
        cx = (x_lines[col_idx] + x_lines[col_idx + 1]) // 2 - 15
        cv2.putText(img, "12", (cx, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    page_path = tmp_path / "misaligned.png"
    assert cv2.imwrite(str(page_path), img)

    fake_cells = [
        Cell(job_id="j", page=1, row_index=r, col_index=c, value="12", confidence=0.95)
        for r in range(4)
        for c in range(4)
    ]
    flagged = find_blank_ink_cells(page_path, total_rows=4, total_cols=4, cells=fake_cells)
    assert flagged == set()


def test_second_pass_rechecks_date_spec_limits_and_symbols_without_overwriting(
    session: Session,
    tmp_path: Path,
) -> None:
    """Header Date, spec limits, and symbol text all get zoomed second reads; mismatches flag."""
    from app.pipeline.gemini_reader import save_page_metadata

    cleaned_page = _make_grid_image(tmp_path / "cleaned" / "page_1.png")
    save_page_metadata(
        cleaned_page,
        metadata={"Date": "22/08/24"},
        headers=["Item", "Parameter", "Spec Upper", "Spec Lower", "Sample 1"],
    )

    job = Job(
        template_name="recheck_all",
        source_file=str(cleaned_page),
        cleaned_file=str(cleaned_page),
        page_count=1,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    c_date = Cell(job_id=job.id, page=1, row_index=-1, col_index=0, value="22/08/24", status=CellStatus.LOW_CONFIDENCE)
    c_note = Cell(
        job_id=job.id,
        page=1,
        row_index=0,
        col_index=1,
        value="Internal dimensions - 2.0°",
        confidence=0.95,
        status=CellStatus.OK,
    )
    c_spec_bad = Cell(
        job_id=job.id,
        page=1,
        row_index=0,
        col_index=2,
        value="45.0°",
        confidence=0.98,
        status=CellStatus.OK,
    )
    c_spec_ok = Cell(
        job_id=job.id,
        page=1,
        row_index=0,
        col_index=3,
        value="44.0°",
        confidence=0.98,
        status=CellStatus.OK,
    )
    c_dash = Cell(
        job_id=job.id,
        page=1,
        row_index=0,
        col_index=4,
        value="-",
        confidence=0.95,
        status=CellStatus.OK,
    )
    session.add_all([c_date, c_note, c_spec_bad, c_spec_ok, c_dash])
    session.commit()

    mock_client = MagicMock(spec=GeminiClient)
    mock_client.model = "gemini-3.5-flash-lite"
    mock_client.generate_json.side_effect = [
        {"value": "22/08/26", "raw_text": "22/08/26", "confidence": 0.90},
        {"value": "Internal dimensions + 2.0°", "raw_text": "Internal dimensions + 2.0°", "confidence": 0.96},
        {"value": "46.0°", "raw_text": "46.0°", "confidence": 0.99},
        {"value": "44.0°", "raw_text": "44.0°", "confidence": 0.99},
    ]

    second_pass.recheck_flagged(
        job,
        gemini_client=mock_client,
        session=session,
        crops_root=tmp_path / "crops",
        rules={},
    )
    # Bare "-" placeholder cell MUST NOT trigger a second-pass call!
    assert mock_client.generate_json.call_count == 4

    for c in (c_date, c_note, c_spec_bad, c_spec_ok, c_dash):
        session.refresh(c)

    assert c_date.value == "22/08/24"
    assert c_date.second_pass_value == "22/08/26"
    assert c_date.status == CellStatus.LOW_CONFIDENCE

    assert c_note.value == "Internal dimensions - 2.0°"
    assert c_note.second_pass_value == "Internal dimensions + 2.0°"
    assert c_note.status == CellStatus.LOW_CONFIDENCE

    assert c_spec_bad.value == "45.0°"
    assert c_spec_bad.second_pass_value == "46.0°"
    assert c_spec_bad.status == CellStatus.LOW_CONFIDENCE

    assert c_spec_ok.value == "44.0°"
    assert c_spec_ok.second_pass_value == "44.0°"
    assert c_spec_ok.status == CellStatus.OK

    assert c_dash.second_pass_value is None
    assert c_dash.status == CellStatus.OK


def test_crop_header_date_region_includes_writing_outside_right_box_border(tmp_path: Path) -> None:
    """Digits written just outside the right border of the Date box must stay in the crop."""
    width, height = 1400, 900
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    # Header box stops at x=1310; draw "26" outside the right edge at x=1325..1370!
    cv2.rectangle(img, (40, 40), (1310, 120), (0, 0, 0), 2)
    cv2.line(img, (1180, 40), (1180, 120), (0, 0, 0), 2)
    cv2.putText(img, "10/07/", (1195, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(img, "26", (1325, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    # Simple table below
    for y in range(220, 600, 60):
        cv2.line(img, (40, y), (1310, y), (0, 0, 0), 2)
    for x in range(40, 1320, 210):
        cv2.line(img, (x, 220), (x, 580), (0, 0, 0), 2)

    page_path = tmp_path / "date_outside.png"
    assert cv2.imwrite(str(page_path), img)
    out_crop = tmp_path / "date_crop.png"
    second_pass.crop_header_date_region(page_path, total_rows=6, total_cols=6, output_path=out_crop, upscale=2.0)

    crop = cv2.imread(str(out_crop), cv2.IMREAD_GRAYSCALE)
    assert crop is not None and crop.size > 0
    # Rightmost 20% of the zoomed crop must contain dark ink from "26" outside the box border!
    right_strip = crop[:, int(crop.shape[1] * 0.72) :]
    assert (right_strip < 100).sum() > 80


def test_review_api_surfaces_header_date_with_strict_conflict_flag(tmp_path: Path) -> None:
    """GET /api/jobs/{id}/review exposes Header: Date and flags mismatched Date reads."""
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from app.config import get_settings
    from app.database import init_db
    from app.main import create_app
    from app.models import JobStatus
    from app.pipeline.gemini_reader import save_page_metadata

    db_url = f"sqlite:///{(tmp_path / 'header_rev.db').as_posix()}"
    settings = replace(
        get_settings(),
        database_url=db_url,
        upload_dir=tmp_path / "uploads",
        output_dir=tmp_path / "output",
        rules_dir=tmp_path / "rules",
    )
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    settings.rules_dir.mkdir(parents=True, exist_ok=True)
    engine = init_db(db_url)

    cleaned_page = settings.upload_dir / "cleaned" / "job_hdr" / "page_1.png"
    cleaned_page.parent.mkdir(parents=True, exist_ok=True)
    _make_grid_image(cleaned_page)
    save_page_metadata(cleaned_page, metadata={"Date": "10/07/21"}, headers=["Item", "Spec Upper"])

    with Session(engine) as db:
        db.add(
            Job(
                id="job_hdr",
                template_name="hdr_test",
                source_file=str(cleaned_page),
                cleaned_file=str(cleaned_page),
                status=JobStatus.NEEDS_REVIEW,
                page_count=1,
            )
        )
        db.flush()
        db.add(
            Cell(
                job_id="job_hdr",
                page=1,
                row_index=-1,
                col_index=0,
                value="10/07/21",
                second_pass_value="10/07/26",
                status=CellStatus.LOW_CONFIDENCE,
            )
        )
        db.commit()

    app = create_app(settings=settings)
    with TestClient(app) as client:
        resp = client.get("/api/jobs/job_hdr/review?flagged_only=true")
        assert resp.status_code == 200
        cells = resp.json()["cells"]
        assert len(cells) == 1
        assert cells[0]["column_name"] == "Header: Date"
        assert cells[0]["reads_differ"] is True
        assert cells[0]["crop_url"] is not None

