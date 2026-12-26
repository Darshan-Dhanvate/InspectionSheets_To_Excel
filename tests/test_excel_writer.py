"""Unit tests for app/pipeline/excel_writer.py."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from openpyxl import load_workbook
from sqlmodel import Session, SQLModel

from app.database import create_db_engine
from app.models import Cell, CellStatus, Job, JobStatus
from app.pipeline import excel_writer


@pytest.fixture()
def session():
    engine = create_db_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    try:
        with Session(engine) as db:
            yield db
    finally:
        engine.dispose()


def test_export_job_creates_multipage_workbook_with_flagged_and_audit(
    session: Session,
    tmp_path: Path,
) -> None:
    job = Job(
        template_name="pump daily",
        source_file="uploads/pump.pdf",
        cleaned_file="uploads/cleaned/pump/page_1.png",
        page_count=2,
        status=JobStatus.NEEDS_REVIEW,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    now = datetime.now(timezone.utc)
    cells = [
        # Page 1, row 0, col 0 -> plain value
        Cell(
            job_id=job.id,
            page=1,
            row_index=0,
            col_index=0,
            value="Pump A",
            raw_text="Pump A",
            confidence=0.98,
            status=CellStatus.OK,
        ),
        # Page 1, row 0, col 1 -> second_pass_value wins because status == ok
        Cell(
            job_id=job.id,
            page=1,
            row_index=0,
            col_index=1,
            value="10.0",
            second_pass_value="10.4",
            raw_text="10.4",
            confidence=0.96,
            status=CellStatus.OK,
        ),
        # Page 1, row 1, col 1 -> confirmed_value wins over second_pass_value and value
        Cell(
            job_id=job.id,
            page=1,
            row_index=1,
            col_index=1,
            value="7.1",
            second_pass_value="7.3",
            confirmed_value="8.2",
            raw_text="7.1",
            confidence=0.60,
            status=CellStatus.OK,
            reviewed=True,
            reviewed_by="alice",
            reviewed_at=now,
        ),
        # Page 2, row 0, col 1 -> flagged & unreviewed (yellow fill + comment)
        Cell(
            job_id=job.id,
            page=2,
            row_index=0,
            col_index=1,
            value="13.5",
            second_pass_value="13.9",  # ignored because status != ok
            raw_text="13,5",
            confidence=0.58,
            status=CellStatus.RULE_VIOLATION,
            reviewed=False,
        ),
    ]
    session.add_all(cells)
    session.commit()

    rules = {"columns": [{"index": 0, "name": "Item"}, {"index": 1, "name": "thickness_mm"}]}
    out_dir = tmp_path / "output"
    xlsx_path = excel_writer.export_job(job, output_dir=out_dir, rules=rules, session=session)

    assert xlsx_path == out_dir / f"{job.id}_pump_daily.xlsx"
    assert xlsx_path.is_file()
    # Atomic write leaves no .tmp files behind
    assert list(out_dir.glob("*.tmp")) == []

    wb = load_workbook(str(xlsx_path))
    assert wb.sheetnames == ["Page 1", "Page 2", "Flagged", "Audit"]

    # Page 1 checks (header row + value priority)
    ws1 = wb["Page 1"]
    assert ws1.cell(1, 1).value == "Item"
    assert ws1.cell(1, 2).value == "thickness_mm"
    assert ws1.cell(2, 1).value == "Pump A"
    assert ws1.cell(2, 2).value == "10.4"  # second_pass_value used
    assert ws1.cell(3, 2).value == "8.2"   # confirmed_value used
    assert ws1.cell(3, 2).comment is None

    # Page 2 checks (flagged unreviewed -> yellow fill + comment, keeps value not second_pass)
    ws2 = wb["Page 2"]
    flagged_xl = ws2.cell(2, 2)
    assert flagged_xl.value == "13.5"
    assert flagged_xl.fill.fill_type == "solid"
    assert flagged_xl.fill.start_color.rgb.endswith("FFF59D")
    assert flagged_xl.comment is not None
    assert "raw_text: 13,5" in flagged_xl.comment.text
    assert "confidence: 0.58" in flagged_xl.comment.text
    assert "status: rule_violation" in flagged_xl.comment.text

    # Flagged sheet checks
    ws_flagged = wb["Flagged"]
    headers = [ws_flagged.cell(1, c).value for c in range(1, 8)]
    assert headers == ["row", "col", "value", "status", "reviewed_by", "reviewed_at", "page"]
    assert ws_flagged.max_row == 3  # 1 reviewed + 1 currently flagged
    row_values = [
        [ws_flagged.cell(r, c).value for c in range(1, 8)]
        for r in range(2, 4)
    ]
    assert any(r[2] == "8.2" and r[4] == "alice" and r[6] == 1 for r in row_values)
    assert any(r[2] == "13.5" and r[3] == "rule_violation" and r[6] == 2 for r in row_values)

    # Audit sheet checks
    ws_audit = wb["Audit"]
    audit_text = "\n".join(
        str(val) for row in ws_audit.iter_rows(values_only=True) for val in row if val is not None
    )
    assert job.id in audit_text
    assert "job_created" in audit_text
    assert "cell_created" in audit_text
    assert "audit_event_count" in audit_text
    wb.close()
