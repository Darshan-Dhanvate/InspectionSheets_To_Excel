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
    assert "first_pass: 13.5" in flagged_xl.comment.text
    assert "second_pass: 13.9" in flagged_xl.comment.text

    # Flagged sheet checks
    ws_flagged = wb["Flagged"]
    headers = [ws_flagged.cell(1, c).value for c in range(1, 9)]
    assert headers == [
        "row",
        "col",
        "value",
        "status",
        "reviewed_by",
        "reviewed_at",
        "page",
        "second_pass_value",
    ]
    assert ws_flagged.max_row == 3  # 1 reviewed + 1 currently flagged
    row_values = [
        [ws_flagged.cell(r, c).value for c in range(1, 9)]
        for r in range(2, 4)
    ]
    assert any(r[2] == "8.2" and r[4] == "alice" and r[6] == 1 and r[7] == "7.3" for r in row_values)
    assert any(r[2] == "13.5" and r[3] == "rule_violation" and r[6] == 2 and r[7] == "13.9" for r in row_values)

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


def test_export_job_writes_extracted_metadata_and_headers_from_sidecar(
    session: Session,
    tmp_path: Path,
) -> None:
    from app.pipeline.gemini_reader import save_page_metadata

    cleaned_page = tmp_path / "cleaned" / "page_1.png"
    cleaned_page.parent.mkdir(parents=True, exist_ok=True)
    cleaned_page.write_bytes(b"png")
    save_page_metadata(
        cleaned_page,
        metadata={"Supplier Name": "Aakar Foundry Pvt Ltd", "Part No": "776547"},
        headers=["Item", "B no", "CTQ", "Remark"],
    )

    job = Job(
        template_name="pdi",
        source_file=str(cleaned_page),
        cleaned_file=str(cleaned_page),
        page_count=1,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    session.add_all(
        [
            Cell(job_id=job.id, page=1, row_index=0, col_index=0, value="1", status=CellStatus.OK),
            Cell(job_id=job.id, page=1, row_index=0, col_index=1, value="10", status=CellStatus.OK),
            Cell(job_id=job.id, page=1, row_index=0, col_index=2, value=None, status=CellStatus.EMPTY),
            Cell(job_id=job.id, page=1, row_index=0, col_index=3, value="ok", status=CellStatus.OK),
        ]
    )
    session.commit()

    xlsx_path = excel_writer.export_job(job, output_dir=tmp_path / "output", rules={}, session=session)
    wb = load_workbook(str(xlsx_path))
    ws = wb["Page 1"]
    # Metadata rows 1..2, blank spacer row 3, headers row 4, data row 5
    assert ws.cell(1, 1).value == "Supplier Name"
    assert ws.cell(1, 2).value == "Aakar Foundry Pvt Ltd"
    assert ws.cell(2, 1).value == "Part No"
    assert ws.cell(2, 2).value == "776547"
    assert [ws.cell(4, c).value for c in range(1, 5)] == ["Item", "B no", "CTQ", "Remark"]
    assert ws.cell(5, 1).value == "1"
    assert ws.cell(5, 4).value == "ok"
    wb.close()


def test_export_job_merges_spanning_sample_rows_from_grid_image(
    session: Session,
    tmp_path: Path,
) -> None:
    """Rows without internal vertical dividers across sample cols merge into one centered Excel cell."""
    import cv2
    import numpy as np

    from app.pipeline.gemini_reader import save_page_metadata

    width, height = 1000, 420
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    # 1 header row + 3 data rows
    y_lines = [60, 110, 180, 250, 320]
    # 6 columns: Item, Parameter, Method, 1, 2, 3, Remark -> wait 7 columns (8 lines)
    x_lines = [40, 100, 300, 420, 560, 700, 840, 960]

    for y in y_lines:
        cv2.line(img, (x_lines[0], y), (x_lines[-1], y), (0, 0, 0), 2)
    # Outer + non-sample vertical borders run full height
    for x in (x_lines[0], x_lines[1], x_lines[2], x_lines[3], x_lines[6], x_lines[7]):
        cv2.line(img, (x, y_lines[0]), (x, y_lines[-1]), (0, 0, 0), 2)
    # Internal sample dividers (x_lines[4], x_lines[5]) drawn for header, row 0, and row 2 ONLY
    # (omitted on row 1, so row 1 visually spans all 3 sample columns!)
    for x in (x_lines[4], x_lines[5]):
        cv2.line(img, (x, y_lines[0]), (x, y_lines[2]), (0, 0, 0), 2)
        cv2.line(img, (x, y_lines[3]), (x, y_lines[4]), (0, 0, 0), 2)

    cleaned_page = tmp_path / "cleaned" / "page_1.png"
    cleaned_page.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(cleaned_page), img)
    save_page_metadata(
        cleaned_page,
        metadata={},
        headers=["Item", "Parameter", "Method", "1", "2", "3", "Remark"],
    )

    job = Job(
        template_name="merge_test",
        source_file=str(cleaned_page),
        cleaned_file=str(cleaned_page),
        page_count=1,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    cells = [
        # Row 0: normal split row (10.1, 10.2, 10.3)
        Cell(job_id=job.id, page=1, row_index=0, col_index=0, value="16", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=0, col_index=1, value="Dim", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=0, col_index=2, value="Vernier", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=0, col_index=3, value="10.1", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=0, col_index=4, value="10.2", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=0, col_index=5, value="10.3", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=0, col_index=6, value="ok", status=CellStatus.OK),
        # Row 1: merged spanning row with single reading placed in middle col (col_index=4)
        Cell(job_id=job.id, page=1, row_index=1, col_index=0, value="17", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=1, col_index=1, value="Finish", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=1, col_index=2, value="SRT", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=1, col_index=3, value=None, status=CellStatus.EMPTY),
        Cell(job_id=job.id, page=1, row_index=1, col_index=4, value="0.712", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=1, col_index=5, value=None, status=CellStatus.EMPTY),
        Cell(job_id=job.id, page=1, row_index=1, col_index=6, value="ok", status=CellStatus.OK),
        # Row 2: empty split row (must NOT merge)
        Cell(job_id=job.id, page=1, row_index=2, col_index=0, value="18", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=2, col_index=1, value="Hole", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=2, col_index=2, value="CMM", status=CellStatus.OK),
    ]
    session.add_all(cells)
    session.commit()

    xlsx_path = excel_writer.export_job(job, output_dir=tmp_path / "output", rules={}, session=session)
    wb = load_workbook(str(xlsx_path))
    ws = wb["Page 1"]
    merged_ranges = {str(rng) for rng in ws.merged_cells.ranges}
    # Row 1 = header, Row 2 = data row 0, Row 3 = data row 1 (sample cols D..F)
    assert "D3:F3" in merged_ranges
    assert ws.cell(3, 4).value == "0.712"
    assert ws.cell(3, 4).alignment.horizontal == "center"
    # Row 2 (data row 0) and Row 4 (data row 2) stay unmerged
    assert "D2:F2" not in merged_ranges
    assert "D4:F4" not in merged_ranges
    wb.close()


def test_export_job_merges_spec_upper_and_lower_cells_from_grid_image(
    session: Session,
    tmp_path: Path,
) -> None:
    """Rows without a vertical divider between Spec Upper and Spec Lower merge D:E in Excel."""
    import cv2
    import numpy as np

    from app.pipeline.gemini_reader import save_page_metadata

    width, height = 900, 320
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    y_lines = [40, 100, 180, 260]
    x_lines = [40, 120, 360, 520, 680, 860]
    for y in y_lines:
        cv2.line(img, (x_lines[0], y), (x_lines[-1], y), (0, 0, 0), 2)
    for x in (x_lines[0], x_lines[1], x_lines[2], x_lines[4], x_lines[5]):
        cv2.line(img, (x, y_lines[0]), (x, y_lines[-1]), (0, 0, 0), 2)
    # Draw divider between Spec Upper (col 2) and Spec Lower (col 3) on header & row 1 ONLY
    cv2.line(img, (x_lines[3], y_lines[0]), (x_lines[3], y_lines[1]), (0, 0, 0), 2)
    cv2.line(img, (x_lines[3], y_lines[2]), (x_lines[3], y_lines[3]), (0, 0, 0), 2)
    cv2.putText(img, "0.04 Max", (425, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    cleaned_page = tmp_path / "cleaned" / "page_1.png"
    cleaned_page.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(cleaned_page), img)
    save_page_metadata(
        cleaned_page,
        metadata={},
        headers=["Item", "Parameter", "Spec Upper", "Spec Lower", "Remark"],
    )

    job = Job(
        template_name="spec_merge_xlsx",
        source_file=str(cleaned_page),
        cleaned_file=str(cleaned_page),
        page_count=1,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    cells = [
        # Row 0: merged spec cell
        Cell(job_id=job.id, page=1, row_index=0, col_index=0, value="1", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=0, col_index=1, value="Flatness", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=0, col_index=2, value="0.04 Max", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=0, col_index=3, value=None, status=CellStatus.EMPTY),
        Cell(job_id=job.id, page=1, row_index=0, col_index=4, value="ok", status=CellStatus.OK),
        # Row 1: split spec cell
        Cell(job_id=job.id, page=1, row_index=1, col_index=0, value="2", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=1, col_index=1, value="Hole", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=1, col_index=2, value="16.11", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=1, col_index=3, value="16.00", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=1, col_index=4, value="ok", status=CellStatus.OK),
    ]
    session.add_all(cells)
    session.commit()

    xlsx_path = excel_writer.export_job(job, output_dir=tmp_path / "output", rules={}, session=session)
    wb = load_workbook(str(xlsx_path))
    ws = wb["Page 1"]
    merged_ranges = {str(rng) for rng in ws.merged_cells.ranges}
    # Row 1 = header, Row 2 = data row 0 (Spec Upper=C, Spec Lower=D)
    assert "C2:D2" in merged_ranges
    assert ws.cell(2, 3).value == "0.04 Max"
    assert ws.cell(2, 3).alignment.horizontal == "center"
    assert "C3:D3" not in merged_ranges
    wb.close()


def test_export_job_applies_vertical_merge_for_spanning_item_and_bno_cells(
    session: Session,
    tmp_path: Path,
) -> None:
    """Missing horizontal borders in Item / B NO columns produce vertical Excel merges."""
    import cv2
    import numpy as np

    from app.pipeline.gemini_reader import save_page_metadata

    width, height = 900, 380
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    # 1 header (40..100) + 3 data rows (100..180, 180..260, 260..340)
    y_lines = [40, 100, 180, 260, 340]
    x_lines = [40, 120, 200, 500, 680, 860]
    for x in x_lines:
        cv2.line(img, (x, y_lines[0]), (x, y_lines[-1]), (0, 0, 0), 2)
    # Header top/bottom and final row bottom span full width
    cv2.line(img, (x_lines[0], y_lines[0]), (x_lines[-1], y_lines[0]), (0, 0, 0), 2)
    cv2.line(img, (x_lines[0], y_lines[1]), (x_lines[-1], y_lines[1]), (0, 0, 0), 2)
    cv2.line(img, (x_lines[0], y_lines[4]), (x_lines[-1], y_lines[4]), (0, 0, 0), 2)
    # Border between row 0 and row 1 spans full width
    cv2.line(img, (x_lines[0], y_lines[2]), (x_lines[-1], y_lines[2]), (0, 0, 0), 2)
    # Border between row 1 and row 2 (y=260) is OMITTED in cols 0 & 1 (Item, B NO) ONLY!
    cv2.line(img, (x_lines[2], y_lines[3]), (x_lines[-1], y_lines[3]), (0, 0, 0), 2)

    cleaned_page = tmp_path / "cleaned" / "page_1.png"
    cleaned_page.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(cleaned_page), img)
    save_page_metadata(
        cleaned_page,
        metadata={"Date": "22/08/24"},
        headers=["Item", "B NO", "Parameters", "Spec Upper", "Spec Lower"],
    )

    job = Job(
        template_name="vmerge_test",
        source_file=str(cleaned_page),
        cleaned_file=str(cleaned_page),
        page_count=1,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    cells = [
        # Header Date cell flagged with second pass
        Cell(
            job_id=job.id,
            page=1,
            row_index=-1,
            col_index=0,
            value="22/08/24",
            second_pass_value="22/08/26",
            status=CellStatus.LOW_CONFIDENCE,
        ),
        Cell(job_id=job.id, page=1, row_index=0, col_index=0, value="2", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=0, col_index=1, value="2", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=0, col_index=2, value="Drill depth", status=CellStatus.OK),
        # Item 3 spans row 1 and row 2 vertically
        Cell(job_id=job.id, page=1, row_index=1, col_index=0, value="3", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=1, col_index=1, value="3", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=1, col_index=2, value="Chamfer width", status=CellStatus.OK),
        Cell(job_id=job.id, page=1, row_index=2, col_index=0, value=None, status=CellStatus.EMPTY),
        Cell(job_id=job.id, page=1, row_index=2, col_index=1, value=None, status=CellStatus.EMPTY),
        Cell(job_id=job.id, page=1, row_index=2, col_index=2, value="Chamfer Angle", status=CellStatus.OK),
        Cell(
            job_id=job.id,
            page=1,
            row_index=2,
            col_index=3,
            value="45.0°",
            second_pass_value="46.0°",
            status=CellStatus.LOW_CONFIDENCE,
        ),
    ]
    session.add_all(cells)
    session.commit()

    xlsx_path = excel_writer.export_job(job, output_dir=tmp_path / "output", rules={}, session=session)
    wb = load_workbook(str(xlsx_path))
    ws = wb["Page 1"]
    merged_ranges = {str(rng) for rng in ws.merged_cells.ranges}
    # Row 1 = Date metadata, Row 2 = blank, Row 3 = header, Row 4 = row 0, Row 5 = row 1, Row 6 = row 2
    assert "A5:A6" in merged_ranges
    assert "B5:B6" in merged_ranges
    assert ws.cell(5, 1).value == "3"
    assert ws.cell(5, 1).alignment.vertical == "center"
    assert ws.cell(1, 2).value == "22/08/24"
    assert ws.cell(1, 2).fill.start_color.rgb == "00FFF59D"

    flagged_ws = wb["Flagged"]
    flagged_rows = [flagged_ws.cell(r, 1).value for r in range(2, flagged_ws.max_row + 1)]
    assert "Header: Date" in flagged_rows
    assert 2 in flagged_rows
    wb.close()
