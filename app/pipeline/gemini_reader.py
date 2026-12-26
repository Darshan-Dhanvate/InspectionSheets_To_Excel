"""Stage 2: Gemini multimodal table extraction.

Calls `GeminiClient.generate_json()` on each preprocessed page image, maps the
extracted table into `Cell` SQLModel records (preserving row/column layout),
and persists them to SQLite.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from sqlmodel import Session

from app.logging_config import get_stage_logger, log_pipeline_event
from app.models import Cell, CellStatus, Job
from app.services.gemini_client import GeminiClient, GeminiError

STAGE = "gemini_reader"
logger = get_stage_logger(STAGE)

DEFAULT_CONFIDENCE_THRESHOLD = 0.85

# Tunable extraction prompt kept as a module-level constant.
TABLE_EXTRACTION_PROMPT = (
    'This is a scanned inspection sheet containing a table with handwritten '
    'numeric values. Extract the full table as JSON: {"rows": [{"row_index": '
    '0, "cells": [{"col_index": 0, "value": "12.5", "raw_text": "12.5", '
    '"confidence": 0.95}]}]}. Rules: value is the number as a string; use '
    'null for empty cells; raw_text is exactly what is written; confidence '
    'is your certainty 0-1 for that cell; preserve the sheet\'s row and '
    'column layout exactly; output ONLY valid JSON.'
)


def extract_column_headers(rules: dict[str, Any] | None) -> list[str]:
    """Extract ordered column header names from a rules JSON dict, if defined."""
    if not isinstance(rules, dict):
        return []

    for key in ("column_headers", "columns", "headers", "fields"):
        raw = rules.get(key)
        if not isinstance(raw, list) or not raw:
            continue
        headers: list[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                headers.append(item.strip())
            elif isinstance(item, dict):
                label = item.get("header") or item.get("label") or item.get("name")
                if isinstance(label, str) and label.strip():
                    headers.append(label.strip())
        if headers:
            return headers
    return []


def build_extraction_prompt(rules: dict[str, Any] | None = None) -> str:
    """Build the extraction prompt, appending ordered column headers when present."""
    headers = extract_column_headers(rules)
    if not headers:
        return TABLE_EXTRACTION_PROMPT

    header_lines = "\n".join(f"  col_index {idx}: {name}" for idx, name in enumerate(headers))
    return (
        f"{TABLE_EXTRACTION_PROMPT}\n\n"
        "The table uses these exact column headers in order (keep col_index aligned and do not drift):\n"
        f"{header_lines}"
    )


def _normalize_value(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    return text if text != "" else None


def _normalize_confidence(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, value))


def _cell_status(
    value: str | None,
    raw_text: str | None,
    confidence: float | None,
    threshold: float,
) -> CellStatus:
    if value is None and (raw_text is None or not raw_text.strip()):
        return CellStatus.EMPTY
    if confidence is not None and confidence < threshold:
        return CellStatus.LOW_CONFIDENCE
    return CellStatus.OK


def _persist_cells(cells: list[Cell], session: Session | None) -> list[Cell]:
    if not cells:
        return cells

    if session is not None:
        session.add_all(cells)
        session.commit()
        for cell in cells:
            session.refresh(cell)
        return cells

    from app.database import get_engine

    with Session(get_engine()) as db:
        db.add_all(cells)
        db.commit()
        for cell in cells:
            db.refresh(cell)
    return cells


def extract_table(
    job: Job,
    page_image_path: str | Path,
    *,
    page: int = 1,
    rules: dict[str, Any] | None = None,
    gemini_client: GeminiClient | None = None,
    session: Session | None = None,
) -> list[Cell]:
    """Extract a full table from a single inspection page image and persist `Cell` rows.

    Args:
        job: Parent `Job` record owning the extracted cells.
        page_image_path: Path to the cleaned page PNG image.
        page: 1-indexed page number within the job document.
        rules: Optional loaded rules dictionary (column headers and confidence threshold).
        gemini_client: Optional shared `GeminiClient`; defaults to a fresh env-based client.
        session: Optional SQLModel `Session` to persist cells into.

    Returns:
        List of persisted `Cell` rows created for the page.

    Raises:
        GeminiError: If the Gemini API call fails or returns an unexpected table structure.
    """
    client = gemini_client or GeminiClient()
    prompt = build_extraction_prompt(rules)
    threshold_raw = (rules or {}).get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
    try:
        threshold = float(threshold_raw)
    except (TypeError, ValueError):
        threshold = DEFAULT_CONFIDENCE_THRESHOLD

    start = time.monotonic()
    log_pipeline_event(
        logger,
        STAGE,
        "start",
        job_id=job.id,
        page=page,
        model=client.model,
        image_path=str(page_image_path),
        header_count=len(extract_column_headers(rules)),
    )

    payload = client.generate_json(
        prompt,
        str(page_image_path),
        job_id=job.id,
        stage=STAGE,
    )

    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise GeminiError("Gemini JSON response is missing a 'rows' list.")

    cells: list[Cell] = []
    for row_pos, row_data in enumerate(rows):
        if not isinstance(row_data, dict):
            raise GeminiError(f"Expected row object at index {row_pos}, got {type(row_data).__name__}.")
        row_index = int(row_data.get("row_index", row_pos))
        row_cells = row_data.get("cells")
        if not isinstance(row_cells, list):
            raise GeminiError(f"Expected 'cells' list in row {row_index}.")

        for col_pos, cell_data in enumerate(row_cells):
            if not isinstance(cell_data, dict):
                raise GeminiError(
                    f"Expected cell object at row {row_index}, index {col_pos}, "
                    f"got {type(cell_data).__name__}."
                )
            col_index = int(cell_data.get("col_index", col_pos))
            value = _normalize_value(cell_data.get("value"))
            raw_text_val = cell_data.get("raw_text")
            raw_text = None if raw_text_val is None else str(raw_text_val)
            confidence = _normalize_confidence(cell_data.get("confidence"))
            status = _cell_status(value, raw_text, confidence, threshold)

            cells.append(
                Cell(
                    job_id=job.id,
                    page=page,
                    row_index=row_index,
                    col_index=col_index,
                    value=value,
                    raw_text=raw_text,
                    confidence=confidence,
                    status=status,
                )
            )

    persisted = _persist_cells(cells, session)
    duration_ms = (time.monotonic() - start) * 1000
    log_pipeline_event(
        logger,
        STAGE,
        "completed",
        job_id=job.id,
        page=page,
        duration_ms=duration_ms,
        row_count=len(rows),
        cell_count=len(persisted),
    )
    return persisted


def extract_inspection_data(
    image_paths: list[Path],
    sheet_type: str,
    rules: dict[str, Any],
    gemini_client: GeminiClient,
    *,
    job: Job | None = None,
    session: Session | None = None,
    job_id: int | str | None = None,
) -> list[Cell]:
    """Extract and persist table cells for all preprocessed pages of a job."""
    if job is None:
        if job_id is None:
            raise ValueError("Either 'job' or 'job_id' must be provided.")
        from app.database import get_engine

        with Session(get_engine()) as db:
            loaded_job = db.get(Job, str(job_id))
            if loaded_job is None:
                raise ValueError(f"Job {job_id} not found.")
            all_cells: list[Cell] = []
            for page_num, image_path in enumerate(image_paths, start=1):
                all_cells.extend(
                    extract_table(
                        loaded_job,
                        image_path,
                        page=page_num,
                        rules=rules,
                        gemini_client=gemini_client,
                        session=db,
                    )
                )
            return all_cells

    all_cells = []
    for page_num, image_path in enumerate(image_paths, start=1):
        all_cells.extend(
            extract_table(
                job,
                image_path,
                page=page_num,
                rules=rules,
                gemini_client=gemini_client,
                session=session,
            )
        )
    return all_cells
