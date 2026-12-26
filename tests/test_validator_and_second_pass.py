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
    mock_client.model = "gemini-2.5-flash-lite"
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
    assert c_still_flagged.status == CellStatus.RULE_VIOLATION
    assert c_match.second_pass_value == "9.50"
    assert c_match.status == CellStatus.OK
    assert c_high_conf.second_pass_value == "11.2"
    assert c_high_conf.status == CellStatus.OK
