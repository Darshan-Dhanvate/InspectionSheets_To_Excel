"""Unit tests (and skipped manual live test) for app/pipeline/gemini_reader.py."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlmodel import Session, SQLModel, select

from app.database import create_db_engine
from app.models import AuditLog, Cell, CellStatus, Job
from app.pipeline.gemini_reader import (
    TABLE_EXTRACTION_PROMPT,
    build_extraction_prompt,
    extract_column_headers,
    extract_table,
)
from app.services.gemini_client import GeminiClient, GeminiError


@pytest.fixture()
def session():
    engine = create_db_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    try:
        with Session(engine) as db:
            yield db
    finally:
        engine.dispose()


def test_prompt_constant_and_column_headers() -> None:
    assert "metadata" in TABLE_EXTRACTION_PROMPT
    assert "headers" in TABLE_EXTRACTION_PROMPT
    assert "0.95\"" not in TABLE_EXTRACTION_PROMPT  # avoid parroted example confidence
    assert build_extraction_prompt(None) == TABLE_EXTRACTION_PROMPT

    rules_headers = {"column_headers": ["Item", "Measured Value", "Spec Range", "Status"]}
    prompt = build_extraction_prompt(rules_headers)
    assert "col_index 0: Item" in prompt
    assert "col_index 1: Measured Value" in prompt
    assert "col_index 2: Spec Range" in prompt
    assert "col_index 3: Status" in prompt

    assert extract_column_headers({"columns": ["A", "B"]}) == ["A", "B"]
    assert extract_column_headers({"fields": [{"name": "temp"}, {"header": "pressure"}]}) == [
        "temp",
        "pressure",
    ]
    assert extract_column_headers({}) == []


def test_extract_table_maps_and_persists_cells(session: Session, tmp_path: Path) -> None:
    job = Job(template_name="pump_log", source_file="uploads/pump.jpg")
    session.add(job)
    session.commit()
    session.refresh(job)

    cleaned_page = tmp_path / "page_1.png"
    cleaned_page.write_bytes(b"fake-png")

    mock_client = MagicMock(spec=GeminiClient)
    mock_client.model = "gemini-3.5-flash-lite"
    mock_client.generate_json.return_value = {
        "metadata": {"Supplier Name": "Aakar Foundry", "Part No": "776547"},
        "headers": ["Temp", "Pressure"],
        "rows": [
            {
                "row_index": 0,
                "cells": [
                    {"col_index": 0, "value": "62.4", "raw_text": "62.4", "confidence": 0.96},
                    {"col_index": 1, "value": 4.18, "raw_text": "4.18", "confidence": 0.72},
                ],
            },
            {
                "row_index": 1,
                "cells": [
                    {"col_index": 0, "value": None, "raw_text": None, "confidence": 0.99},
                    {"col_index": 1, "value": "145.0", "raw_text": "145,0", "confidence": 0.91},
                ],
            },
        ]
    }

    rules = {
        "column_headers": ["Temp", "Pressure"],
        "confidence_threshold": 0.85,
    }
    cells = extract_table(
        job,
        cleaned_page,
        page=2,
        rules=rules,
        gemini_client=mock_client,
        session=session,
    )

    assert len(cells) == 4
    mock_client.generate_json.assert_called_once()
    sent_prompt = mock_client.generate_json.call_args.args[0]
    assert "col_index 0: Temp" in sent_prompt
    assert "col_index 1: Pressure" in sent_prompt

    # Verify DB persistence & statuses
    stored = session.exec(
        select(Cell).where(Cell.job_id == job.id).order_by(Cell.row_index.asc(), Cell.col_index.asc())
    ).all()
    assert len(stored) == 4
    assert all(c.page == 2 for c in stored)

    assert stored[0].value == "62.4"
    assert stored[0].status == CellStatus.OK

    assert stored[1].value == "4.18"  # coerced to string
    assert stored[1].confidence == pytest.approx(0.72)
    assert stored[1].status == CellStatus.LOW_CONFIDENCE

    assert stored[2].value is None
    assert stored[2].raw_text is None
    assert stored[2].status == CellStatus.EMPTY

    assert stored[3].value == "145.0"
    assert stored[3].raw_text == "145,0"
    assert stored[3].status == CellStatus.OK

    # Every created Cell wrote an AuditLog row
    cell_logs = session.exec(
        select(AuditLog).where(AuditLog.job_id == job.id, AuditLog.action == "cell_created")
    ).all()
    assert len(cell_logs) == 4


def test_extract_table_invalid_payload_raises(session: Session, tmp_path: Path) -> None:
    job = Job(template_name="bad", source_file="uploads/bad.png")
    session.add(job)
    session.commit()
    session.refresh(job)

    mock_client = MagicMock(spec=GeminiClient)
    mock_client.model = "gemini-3.5-flash-lite"
    mock_client.generate_json.return_value = {"unexpected": []}

    with pytest.raises(GeminiError, match="missing a 'rows' list"):
        extract_table(job, tmp_path / "page_1.png", gemini_client=mock_client, session=session)


def test_extract_table_reconciles_merged_spec_split_into_upper_and_lower(
    session: Session,
    tmp_path: Path,
) -> None:
    """When Spec Upper and Spec Lower share one merged box, split fragments collapse back to Upper."""
    import cv2
    import numpy as np

    # Build a 2-data-row + 1-header-row, 5-column grid:
    # Item | Parameter | Spec Upper | Spec Lower | Remark
    width, height = 900, 320
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    y_lines = [40, 100, 180, 260]
    x_lines = [40, 120, 360, 520, 680, 860]
    for y in y_lines:
        cv2.line(img, (x_lines[0], y), (x_lines[-1], y), (0, 0, 0), 2)
    for x in (x_lines[0], x_lines[1], x_lines[2], x_lines[4], x_lines[5]):
        cv2.line(img, (x, y_lines[0]), (x, y_lines[-1]), (0, 0, 0), 2)
    # Divider between Spec Upper (col 2) and Spec Lower (col 3) drawn on header & row 1 ONLY
    cv2.line(img, (x_lines[3], y_lines[0]), (x_lines[3], y_lines[1]), (0, 0, 0), 2)
    cv2.line(img, (x_lines[3], y_lines[2]), (x_lines[3], y_lines[3]), (0, 0, 0), 2)

    # Draw text across the missing divider on row 0 to ensure morph opening ignores it
    cv2.putText(img, "Ra 1.60 Max", (385, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    page_path = tmp_path / "page_1.png"
    assert cv2.imwrite(str(page_path), img)

    job = Job(template_name="spec_merge", source_file=str(page_path), cleaned_file=str(page_path))
    session.add(job)
    session.commit()
    session.refresh(job)

    mock_client = MagicMock(spec=GeminiClient)
    mock_client.model = "gemini-3.5-flash-lite"
    mock_client.generate_json.return_value = {
        "headers": ["Item", "Parameter", "Spec Upper", "Spec Lower", "Remark"],
        "rows": [
            {
                "row_index": 0,
                "cells": [
                    {"col_index": 0, "value": "1", "raw_text": "1", "confidence": 0.99},
                    {"col_index": 1, "value": "Finish", "raw_text": "Finish", "confidence": 0.98},
                    {"col_index": 2, "value": "Ra 1.60", "raw_text": "Ra 1.60 Max", "confidence": 0.95},
                    {"col_index": 3, "value": "Max", "raw_text": "", "confidence": 0.0},
                    {"col_index": 4, "value": "ok", "raw_text": "ok", "confidence": 0.90},
                ],
            },
            {
                "row_index": 1,
                "cells": [
                    {"col_index": 0, "value": "2", "raw_text": "2", "confidence": 0.99},
                    {"col_index": 1, "value": "Hole", "raw_text": "Hole", "confidence": 0.98},
                    {"col_index": 2, "value": "16.11", "raw_text": "16.11", "confidence": 0.95},
                    {"col_index": 3, "value": "16.00", "raw_text": "16.00", "confidence": 0.95},
                    {"col_index": 4, "value": None, "raw_text": "", "confidence": 1.0},
                ],
            },
        ],
    }

    extract_table(job, page_path, page=1, gemini_client=mock_client, session=session)
    stored = {
        (c.row_index, c.col_index): c
        for c in session.exec(select(Cell).where(Cell.job_id == job.id)).all()
    }
    assert stored[(0, 2)].value == "Ra 1.60 Max"
    assert stored[(0, 2)].status == CellStatus.OK
    assert stored[(0, 3)].value is None
    assert stored[(0, 3)].status == CellStatus.EMPTY

    # Split row 1 remains unchanged
    assert stored[(1, 2)].value == "16.11"
    assert stored[(1, 3)].value == "16.00"


def test_extract_table_moves_unclosed_paren_continuation_back_into_parameter(
    session: Session,
    tmp_path: Path,
) -> None:
    """An unmatched '(' fragment landing in Spec Upper is merged back into Parameter."""
    job = Job(template_name="wrap_paren", source_file=str(tmp_path / "page_1.png"))
    session.add(job)
    session.commit()
    session.refresh(job)

    mock_client = MagicMock(spec=GeminiClient)
    mock_client.model = "gemini-3.5-flash-lite"
    mock_client.generate_json.return_value = {
        "headers": ["Item", "Parameter", "Spec Upper", "Spec Lower", "Remark"],
        "rows": [
            {
                "row_index": 0,
                "cells": [
                    {"col_index": 0, "value": "10", "raw_text": "10", "confidence": 0.98},
                    {
                        "col_index": 1,
                        "value": "Material ref P/N 100 OR 200\nGrade B per Std)",
                        "raw_text": "Material ref P/N 100 OR 200\nGrade B per Std)",
                        "confidence": 0.95,
                    },
                    {"col_index": 2, "value": "(TypeX-", "raw_text": "(TypeX-", "confidence": 0.95},
                    {"col_index": 3, "value": None, "raw_text": "", "confidence": 1.0},
                    {"col_index": 4, "value": "ok", "raw_text": "ok", "confidence": 0.9},
                ],
            },
            {
                "row_index": 1,
                "cells": [
                    {"col_index": 0, "value": "11", "raw_text": "11", "confidence": 0.98},
                    {"col_index": 1, "value": "Thread", "raw_text": "Thread", "confidence": 0.95},
                    {"col_index": 2, "value": "M8 x 1.0 - 6H", "raw_text": "M8 x 1.0 - 6H", "confidence": 0.95},
                    {"col_index": 3, "value": None, "raw_text": "", "confidence": 1.0},
                    {"col_index": 4, "value": "ok", "raw_text": "ok", "confidence": 0.9},
                ],
            },
        ],
    }

    extract_table(job, tmp_path / "page_1.png", page=1, gemini_client=mock_client, session=session)
    stored = {
        (c.row_index, c.col_index): c
        for c in session.exec(select(Cell).where(Cell.job_id == job.id)).all()
    }
    assert stored[(0, 1)].value == "Material ref P/N 100 OR 200 (TypeX-\nGrade B per Std)"
    assert stored[(0, 2)].value is None
    assert stored[(0, 2)].status == CellStatus.EMPTY
    # Normal non-parenthesized spec stays in Spec Upper
    assert stored[(1, 2)].value == "M8 x 1.0 - 6H"


def test_extract_table_creates_reviewable_header_date_cell(
    session: Session,
    tmp_path: Path,
) -> None:
    """Extracted metadata Date becomes a row_index=-1 Cell always flagged for human review."""
    job = Job(template_name="header_date", source_file=str(tmp_path / "page_1.png"))
    session.add(job)
    session.commit()
    session.refresh(job)

    mock_client = MagicMock(spec=GeminiClient)
    mock_client.model = "gemini-3.5-flash-lite"
    mock_client.generate_json.return_value = {
        "metadata": {"Date": "10/07/21", "Part No": "146079"},
        "headers": ["Item", "Parameter"],
        "rows": [
            {
                "row_index": 0,
                "cells": [
                    {"col_index": 0, "value": "1", "raw_text": "1", "confidence": 0.99},
                    {"col_index": 1, "value": "Dim", "raw_text": "Dim", "confidence": 0.98},
                ],
            }
        ],
    }

    extract_table(job, tmp_path / "page_1.png", page=1, gemini_client=mock_client, session=session)
    date_cells = session.exec(
        select(Cell).where(Cell.job_id == job.id, Cell.row_index == -1)
    ).all()
    assert len(date_cells) == 1
    assert date_cells[0].value == "10/07/21"
    assert date_cells[0].status == CellStatus.LOW_CONFIDENCE


@pytest.mark.skip(reason="Manual live test: set GEMINI_API_KEY and place images in sample_images/")
def test_extract_table_live_sample_images(session: Session) -> None:
    sample_dir = Path("sample_images")
    images = sorted(
        p for p in sample_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ) if sample_dir.is_dir() else []
    assert images, "Place at least one inspection sheet image in sample_images/"
    assert os.getenv("GEMINI_API_KEY"), "GEMINI_API_KEY must be set for live test"

    job = Job(template_name="manual_sample", source_file=str(images[0]))
    session.add(job)
    session.commit()
    session.refresh(job)

    client = GeminiClient()
    cells = extract_table(job, images[0], page=1, gemini_client=client, session=session)
    assert len(cells) > 0
