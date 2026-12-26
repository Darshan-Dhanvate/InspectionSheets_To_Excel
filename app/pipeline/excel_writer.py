"""Stage 5: Excel workbook generation via `openpyxl`.

Produces `output/<job_id>_<template>.xlsx` atomically (temp file + rename) with:
- One sheet per document page (`Page 1`, `Page 2`, ...), optional header row from
  the template rules JSON, value priority
  `confirmed_value -> second_pass_value (if status == ok) -> value`, and yellow
  fill + comment (`raw_text`, `confidence`, `status`) on flagged-but-unreviewed cells.
- A `Flagged` summary sheet (`row, col, value, status, reviewed_by, reviewed_at`).
- An `Audit` sheet containing job metadata, timestamps, and `AuditLog` action counts.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from sqlmodel import Session, select

from app.config import PROJECT_ROOT
from app.logging_config import get_stage_logger, log_pipeline_event
from app.models import AuditLog, Cell, CellStatus, Job
from app.pipeline.gemini_reader import extract_column_headers
from app.pipeline.validator import load_rules_for_job

STAGE = "excel_writer"
logger = get_stage_logger(STAGE)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"
FLAGGED_STATUSES = {CellStatus.LOW_CONFIDENCE, CellStatus.RULE_VIOLATION}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")
_HEADER_FONT = Font(bold=True)
_HEADER_FILL = PatternFill(fill_type="solid", start_color="DCE6F1", end_color="DCE6F1")
_FLAGGED_FILL = PatternFill(fill_type="solid", start_color="FFF59D", end_color="FFF59D")


def sanitize_template_name(template_name: str) -> str:
    """Sanitize a template name for safe use inside an output filename."""
    cleaned = _SAFE_NAME_RE.sub("_", (template_name or "default").strip()).strip("_")
    return cleaned or "default"


def build_output_path(job: Job, output_dir: Path | None = None) -> Path:
    """Return the canonical workbook path `output/<job_id>_<template>.xlsx`."""
    target_dir = output_dir or DEFAULT_OUTPUT_DIR
    safe_template = sanitize_template_name(job.template_name)
    return target_dir / f"{job.id}_{safe_template}.xlsx"


def resolve_cell_value(cell: Cell) -> str | None:
    """Resolve exported value priority: confirmed -> second_pass (if ok) -> value."""
    if cell.confirmed_value is not None:
        return cell.confirmed_value
    if cell.status == CellStatus.OK and cell.second_pass_value is not None:
        return cell.second_pass_value
    return cell.value


def _auto_size_columns(ws) -> None:
    for col_idx in range(1, ws.max_column + 1):
        max_len = 0
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 3, 10), 48)


def _format_iso(dt) -> str:
    return dt.isoformat() if dt is not None else ""


def _write_page_sheet(
    ws,
    page_cells: list[Cell],
    headers: list[str],
) -> None:
    row_offset = 1
    if headers:
        for col_idx, header in enumerate(headers, start=1):
            xl_cell = ws.cell(row=1, column=col_idx, value=header)
            xl_cell.font = _HEADER_FONT
            xl_cell.fill = _HEADER_FILL
        row_offset = 2

    for cell in page_cells:
        excel_row = cell.row_index + row_offset
        excel_col = cell.col_index + 1
        xl_cell = ws.cell(row=excel_row, column=excel_col, value=resolve_cell_value(cell))

        is_unreviewed_flagged = cell.status in FLAGGED_STATUSES and not cell.reviewed
        if is_unreviewed_flagged:
            xl_cell.fill = _FLAGGED_FILL
            conf_str = f"{cell.confidence:.2f}" if cell.confidence is not None else "n/a"
            raw_str = cell.raw_text if cell.raw_text is not None else ""
            comment_text = f"raw_text: {raw_str}\nconfidence: {conf_str}\nstatus: {cell.status.value}"
            xl_cell.comment = Comment(comment_text, "inspection-to-excel")

    _auto_size_columns(ws)


def _write_flagged_sheet(ws, cells: list[Cell]) -> None:
    headers = ["row", "col", "value", "status", "reviewed_by", "reviewed_at", "page"]
    for col_idx, header in enumerate(headers, start=1):
        xl_cell = ws.cell(row=1, column=col_idx, value=header)
        xl_cell.font = _HEADER_FONT
        xl_cell.fill = _HEADER_FILL

    flagged_or_reviewed = [
        c for c in cells if c.status in FLAGGED_STATUSES or c.reviewed
    ]
    for row_num, cell in enumerate(flagged_or_reviewed, start=2):
        ws.cell(row=row_num, column=1, value=cell.row_index)
        ws.cell(row=row_num, column=2, value=cell.col_index)
        ws.cell(row=row_num, column=3, value=resolve_cell_value(cell))
        ws.cell(row=row_num, column=4, value=cell.status.value)
        ws.cell(row=row_num, column=5, value=cell.reviewed_by or "")
        ws.cell(row=row_num, column=6, value=_format_iso(cell.reviewed_at))
        ws.cell(row=row_num, column=7, value=cell.page)
        if cell.status in FLAGGED_STATUSES and not cell.reviewed:
            ws.cell(row=row_num, column=3).fill = _FLAGGED_FILL

    _auto_size_columns(ws)


def _write_audit_sheet(ws, job: Job, audit_logs: list[AuditLog]) -> None:
    meta_rows = [
        ("job_id", job.id),
        ("template_name", job.template_name),
        ("status", job.status.value),
        ("source_file", job.source_file),
        ("cleaned_file", job.cleaned_file or ""),
        ("page_count", job.page_count),
        ("error", job.error or ""),
        ("created_at", _format_iso(job.created_at)),
        ("updated_at", _format_iso(job.updated_at)),
        ("audit_event_count", len(audit_logs)),
    ]
    ws.cell(row=1, column=1, value="Field").font = _HEADER_FONT
    ws.cell(row=1, column=1).fill = _HEADER_FILL
    ws.cell(row=1, column=2, value="Value").font = _HEADER_FONT
    ws.cell(row=1, column=2).fill = _HEADER_FILL

    row_cursor = 2
    for key, val in meta_rows:
        ws.cell(row=row_cursor, column=1, value=key)
        ws.cell(row=row_cursor, column=2, value=val)
        row_cursor += 1

    # Action counts summary from AuditLog
    row_cursor += 1
    ws.cell(row=row_cursor, column=1, value="Audit Action").font = _HEADER_FONT
    ws.cell(row=row_cursor, column=1).fill = _HEADER_FILL
    ws.cell(row=row_cursor, column=2, value="Count").font = _HEADER_FONT
    ws.cell(row=row_cursor, column=2).fill = _HEADER_FILL
    row_cursor += 1

    action_counts = Counter(entry.action for entry in audit_logs)
    for action_name, count in sorted(action_counts.items()):
        ws.cell(row=row_cursor, column=1, value=action_name)
        ws.cell(row=row_cursor, column=2, value=count)
        row_cursor += 1

    # Full AuditLog entries
    row_cursor += 1
    log_headers = ["created_at", "action", "cell_id", "detail"]
    for col_idx, header in enumerate(log_headers, start=1):
        xl_cell = ws.cell(row=row_cursor, column=col_idx, value=header)
        xl_cell.font = _HEADER_FONT
        xl_cell.fill = _HEADER_FILL
    row_cursor += 1

    for entry in audit_logs:
        ws.cell(row=row_cursor, column=1, value=_format_iso(entry.created_at))
        ws.cell(row=row_cursor, column=2, value=entry.action)
        ws.cell(row=row_cursor, column=3, value=entry.cell_id or "")
        ws.cell(row=row_cursor, column=4, value=entry.detail)
        row_cursor += 1

    _auto_size_columns(ws)


def _export_with_session(
    job: Job,
    session: Session,
    *,
    output_dir: Path | None = None,
    rules: dict[str, Any] | None = None,
    rules_dir: Path | None = None,
    upload_rules_dir: Path | None = None,
) -> Path:
    start = time.monotonic()
    target_path = build_output_path(job, output_dir=output_dir)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    loaded_rules = load_rules_for_job(
        job,
        rules=rules,
        rules_dir=rules_dir,
        upload_rules_dir=upload_rules_dir,
    )
    headers = extract_column_headers(loaded_rules)

    cells = list(
        session.exec(
            select(Cell)
            .where(Cell.job_id == job.id)
            .order_by(Cell.page.asc(), Cell.row_index.asc(), Cell.col_index.asc())
        ).all()
    )
    audit_logs = list(
        session.exec(
            select(AuditLog)
            .where(AuditLog.job_id == job.id)
            .order_by(AuditLog.created_at.asc(), AuditLog.id.asc())
        ).all()
    )

    page_map: dict[int, list[Cell]] = {}
    for cell in cells:
        page_map.setdefault(cell.page, []).append(cell)

    page_numbers = sorted(page_map.keys()) or list(range(1, max(1, job.page_count) + 1))

    wb = Workbook()
    # Replace default active sheet with Page 1..N sheets
    default_ws = wb.active
    for idx, page_num in enumerate(page_numbers):
        title = f"Page {page_num}"[:31]
        ws = default_ws if idx == 0 else wb.create_sheet(title=title)
        ws.title = title
        _write_page_sheet(ws, page_map.get(page_num, []), headers)

    flagged_ws = wb.create_sheet(title="Flagged")
    _write_flagged_sheet(flagged_ws, cells)

    audit_ws = wb.create_sheet(title="Audit")
    _write_audit_sheet(audit_ws, job, audit_logs)

    # Atomic write: write to temp file in the destination dir, then os.replace.
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=str(target_path.parent),
            prefix=f".{target_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
        wb.save(str(tmp_path))
        os.replace(str(tmp_path), str(target_path))
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    log_pipeline_event(
        logger,
        STAGE,
        "completed",
        job_id=job.id,
        duration_ms=(time.monotonic() - start) * 1000,
        output_path=str(target_path),
        page_count=len(page_numbers),
        cell_count=len(cells),
        audit_count=len(audit_logs),
    )
    return target_path


def export_job(
    job: Job,
    *,
    output_dir: Path | None = None,
    rules: dict[str, Any] | None = None,
    rules_dir: Path | None = None,
    upload_rules_dir: Path | None = None,
    session: Session | None = None,
) -> Path:
    """Generate and atomically save `output/<job_id>_<template>.xlsx` for `job`."""
    if session is not None:
        return _export_with_session(
            job,
            session,
            output_dir=output_dir,
            rules=rules,
            rules_dir=rules_dir,
            upload_rules_dir=upload_rules_dir,
        )

    from app.database import get_engine

    with Session(get_engine()) as db:
        loaded_job = db.get(Job, job.id)
        if loaded_job is None:
            raise ValueError(f"Job {job.id} not found.")
        return _export_with_session(
            loaded_job,
            db,
            output_dir=output_dir,
            rules=rules,
            rules_dir=rules_dir,
            upload_rules_dir=upload_rules_dir,
        )


def write_excel_report(
    fields: list[dict[str, Any]],
    output_path: Path,
    *,
    job: Job | None = None,
    session: Session | None = None,
    rules: dict[str, Any] | None = None,
    job_id: int | str | None = None,
    sheet_type: str = "default",
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Pipeline wrapper delegating to `export_job(job)`."""
    if job is not None:
        return export_job(job, output_dir=output_path.parent, rules=rules, session=session)
    if job_id is not None:
        from app.database import get_engine

        with Session(get_engine()) as db:
            found = db.get(Job, str(job_id))
            if found is None:
                raise ValueError(f"Job {job_id} not found.")
            return export_job(found, output_dir=output_path.parent, rules=rules, session=db)
    raise ValueError("Either 'job' or 'job_id' must be provided.")
