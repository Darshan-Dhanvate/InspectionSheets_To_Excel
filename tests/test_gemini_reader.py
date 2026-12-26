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
    assert "Extract the full table as JSON" in TABLE_EXTRACTION_PROMPT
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
    mock_client.model = "gemini-2.5-flash-lite"
    mock_client.generate_json.return_value = {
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
    mock_client.model = "gemini-2.5-flash-lite"
    mock_client.generate_json.return_value = {"unexpected": []}

    with pytest.raises(GeminiError, match="missing a 'rows' list"):
        extract_table(job, tmp_path / "page_1.png", gemini_client=mock_client, session=session)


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
