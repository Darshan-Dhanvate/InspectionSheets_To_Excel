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
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sqlmodel import Session, select

from app.config import PROJECT_ROOT
from app.logging_config import get_stage_logger, log_pipeline_event
from app.models import AuditLog, Cell, CellStatus, Job
from app.pipeline.gemini_reader import (
    extract_column_headers,
    is_header_date_cell,
    load_page_metadata,
)
from app.pipeline.grid_utils import (
    detect_merged_column_pair_rows,
    detect_merged_sample_rows,
    detect_vertical_merge_groups,
)
from app.pipeline.validator import _detect_spec_columns, load_rules_for_job

STAGE = "excel_writer"
logger = get_stage_logger(STAGE)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"
FLAGGED_STATUSES = {CellStatus.LOW_CONFIDENCE, CellStatus.RULE_VIOLATION}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")
_HEADER_FONT = Font(bold=True)
_HEADER_FILL = PatternFill(fill_type="solid", start_color="DCE6F1", end_color="DCE6F1")
_FLAGGED_FILL = PatternFill(fill_type="solid", start_color="FFF59D", end_color="FFF59D")
_MERGED_CENTER_ALIGN = Alignment(horizontal="center", vertical="center", wrap_text=True)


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
    merged_coords: set[tuple[int, int]] = set()
    for rng in ws.merged_cells.ranges:
        if rng.max_col > rng.min_col:
            for r in range(rng.min_row, rng.max_row + 1):
                for c in range(rng.min_col, rng.max_col + 1):
                    merged_coords.add((r, c))

    for col_idx in range(1, ws.max_column + 1):
        max_len = 0
        for row_idx in range(1, ws.max_row + 1):
            if (row_idx, col_idx) in merged_coords:
                continue
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 3, 10), 48)


def _build_flagged_comment(cell: Cell) -> Comment:
    conf_str = f"{cell.confidence:.2f}" if cell.confidence is not None else "n/a"
    raw_str = cell.raw_text if cell.raw_text is not None else ""
    lines = [
        f"raw_text: {raw_str}",
        f"confidence: {conf_str}",
        f"status: {cell.status.value}",
    ]
    if cell.second_pass_value is not None:
        lines.append(f"first_pass: {cell.value or ''}")
        lines.append(f"second_pass: {cell.second_pass_value}")
    return Comment("\n".join(lines), "inspection-to-excel")


def _format_iso(dt) -> str:
    return dt.isoformat() if dt is not None else ""


def _write_page_sheet(
    ws,
    page_cells: list[Cell],
    headers: list[str],
    metadata: dict[str, str] | None = None,
    page_image_path: Path | None = None,
) -> None:
    header_date_cell = next((c for c in page_cells if is_header_date_cell(c)), None)
    data_cells = [c for c in page_cells if c.row_index >= 0]

    row_offset = 1
    if metadata:
        for meta_key, meta_val in metadata.items():
            key_cell = ws.cell(row=row_offset, column=1, value=meta_key)
            key_cell.font = _HEADER_FONT
            key_cell.fill = _HEADER_FILL
            if header_date_cell is not None and meta_key.strip().lower() == "date":
                val_cell = ws.cell(row=row_offset, column=2, value=resolve_cell_value(header_date_cell))
                if header_date_cell.status in FLAGGED_STATUSES and not header_date_cell.reviewed:
                    val_cell.fill = _FLAGGED_FILL
                    val_cell.comment = _build_flagged_comment(header_date_cell)
            else:
                ws.cell(row=row_offset, column=2, value=meta_val)
            row_offset += 1
        row_offset += 1  # Blank spacer row between metadata block and table
    elif header_date_cell is not None:
        key_cell = ws.cell(row=row_offset, column=1, value="Date")
        key_cell.font = _HEADER_FONT
        key_cell.fill = _HEADER_FILL
        val_cell = ws.cell(row=row_offset, column=2, value=resolve_cell_value(header_date_cell))
        if header_date_cell.status in FLAGGED_STATUSES and not header_date_cell.reviewed:
            val_cell.fill = _FLAGGED_FILL
            val_cell.comment = _build_flagged_comment(header_date_cell)
        row_offset += 2

    if headers:
        for col_idx, header in enumerate(headers, start=1):
            xl_cell = ws.cell(row=row_offset, column=col_idx, value=header)
            xl_cell.font = _HEADER_FONT
            xl_cell.fill = _HEADER_FILL
        row_offset += 1

    sample_span: tuple[int, int] | None = None
    merged_rows: set[int] = set()
    spec_span: tuple[int, int] | None = None
    merged_spec_rows: set[int] = set()
    vertical_merges: list[tuple[int, int, int]] = []
    if data_cells and headers:
        upper_col, lower_col, sample_cols = _detect_spec_columns(headers)
        total_rows = max(c.row_index for c in data_cells) + 1
        total_cols = max(len(headers), max(c.col_index for c in data_cells) + 1)

        if upper_col is not None and lower_col is not None and lower_col == upper_col + 1:
            spec_detected = detect_merged_column_pair_rows(
                page_image_path,
                total_rows=total_rows,
                total_cols=total_cols,
                left_col=upper_col,
                right_col=lower_col,
            )
            if spec_detected:
                spec_span = (upper_col, lower_col)
                merged_spec_rows = spec_detected

        if len(sample_cols) >= 2:
            s_start = min(sample_cols)
            s_end = max(sample_cols)
            detected = detect_merged_sample_rows(
                page_image_path,
                total_rows=total_rows,
                total_cols=total_cols,
                sample_start_col=s_start,
                sample_end_col=s_end,
            )
            if detected:
                sample_span = (s_start, s_end)
                merged_rows = detected

        # Detect vertical merges in leading ID columns (before Parameter/Parameters).
        lead_cols: list[int] = []
        for idx, hdr in enumerate(headers):
            low = (hdr or "").strip().lower()
            if "parameter" in low or "spec" in low or "method" in low:
                break
            lead_cols.append(idx)
        if not lead_cols:
            lead_cols = [0] if total_cols >= 1 else []
        vertical_merges = detect_vertical_merge_groups(
            page_image_path,
            total_rows=total_rows,
            total_cols=total_cols,
            cols_to_check=lead_cols,
        )

    cells_by_row: dict[int, list[Cell]] = {}
    for cell in data_cells:
        cells_by_row.setdefault(cell.row_index, []).append(cell)

    for row_index, row_cells in sorted(cells_by_row.items()):
        excel_row = row_index + row_offset

        merge_anchor: Cell | None = None
        if sample_span is not None and row_index in merged_rows:
            s_start, s_end = sample_span
            non_empty_in_span = [
                c
                for c in row_cells
                if s_start <= c.col_index <= s_end and (resolve_cell_value(c) or "").strip()
            ]
            if len(non_empty_in_span) == 1:
                merge_anchor = non_empty_in_span[0]

        spec_merge_anchor: Cell | None = None
        if spec_span is not None and row_index in merged_spec_rows:
            sp_start, sp_end = spec_span
            non_empty_spec = [
                c
                for c in row_cells
                if sp_start <= c.col_index <= sp_end and (resolve_cell_value(c) or "").strip()
            ]
            if len(non_empty_spec) == 1:
                spec_merge_anchor = non_empty_spec[0]

        for cell in row_cells:
            if sample_span is not None and merge_anchor is not None:
                s_start, s_end = sample_span
                if s_start <= cell.col_index <= s_end:
                    continue
            if spec_span is not None and spec_merge_anchor is not None:
                sp_start, sp_end = spec_span
                if sp_start <= cell.col_index <= sp_end:
                    continue
            excel_col = cell.col_index + 1
            xl_cell = ws.cell(row=excel_row, column=excel_col, value=resolve_cell_value(cell))

            is_unreviewed_flagged = cell.status in FLAGGED_STATUSES and not cell.reviewed
            if is_unreviewed_flagged:
                xl_cell.fill = _FLAGGED_FILL
                xl_cell.comment = _build_flagged_comment(cell)

        if spec_span is not None and spec_merge_anchor is not None:
            sp_start, sp_end = spec_span
            start_col_xl = sp_start + 1
            end_col_xl = sp_end + 1
            anchor_xl = ws.cell(
                row=excel_row,
                column=start_col_xl,
                value=resolve_cell_value(spec_merge_anchor),
            )
            anchor_xl.alignment = _MERGED_CENTER_ALIGN
            if spec_merge_anchor.status in FLAGGED_STATUSES and not spec_merge_anchor.reviewed:
                anchor_xl.fill = _FLAGGED_FILL
                anchor_xl.comment = _build_flagged_comment(spec_merge_anchor)
            ws.merge_cells(
                start_row=excel_row,
                start_column=start_col_xl,
                end_row=excel_row,
                end_column=end_col_xl,
            )

        if sample_span is not None and merge_anchor is not None:
            s_start, s_end = sample_span
            start_col_xl = s_start + 1
            end_col_xl = s_end + 1
            anchor_xl = ws.cell(
                row=excel_row,
                column=start_col_xl,
                value=resolve_cell_value(merge_anchor),
            )
            anchor_xl.alignment = _MERGED_CENTER_ALIGN
            if merge_anchor.status in FLAGGED_STATUSES and not merge_anchor.reviewed:
                anchor_xl.fill = _FLAGGED_FILL
                anchor_xl.comment = _build_flagged_comment(merge_anchor)
            ws.merge_cells(
                start_row=excel_row,
                start_column=start_col_xl,
                end_row=excel_row,
                end_column=end_col_xl,
            )

    # Apply vertical merges (e.g. Item / B NO spanning two sub-rows) when the group
    # contains exactly one non-empty value.
    cells_by_rc = {(c.row_index, c.col_index): c for c in data_cells}
    for v_col, r_start, r_end in vertical_merges:
        group_cells = [
            cells_by_rc[(r, v_col)]
            for r in range(r_start, r_end + 1)
            if (r, v_col) in cells_by_rc and (resolve_cell_value(cells_by_rc[(r, v_col)]) or "").strip()
        ]
        if len(group_cells) != 1:
            continue
        anchor = group_cells[0]
        start_xl_row = r_start + row_offset
        end_xl_row = r_end + row_offset
        xl_col = v_col + 1
        anchor_xl = ws.cell(row=start_xl_row, column=xl_col, value=resolve_cell_value(anchor))
        anchor_xl.alignment = _MERGED_CENTER_ALIGN
        if anchor.status in FLAGGED_STATUSES and not anchor.reviewed:
            anchor_xl.fill = _FLAGGED_FILL
            anchor_xl.comment = _build_flagged_comment(anchor)
        ws.merge_cells(
            start_row=start_xl_row,
            start_column=xl_col,
            end_row=end_xl_row,
            end_column=xl_col,
        )

    _auto_size_columns(ws)


def _write_flagged_sheet(ws, cells: list[Cell]) -> None:
    headers = ["row", "col", "value", "status", "reviewed_by", "reviewed_at", "page", "second_pass_value"]
    for col_idx, header in enumerate(headers, start=1):
        xl_cell = ws.cell(row=1, column=col_idx, value=header)
        xl_cell.font = _HEADER_FONT
        xl_cell.fill = _HEADER_FILL

    flagged_or_reviewed = [
        c for c in cells if c.status in FLAGGED_STATUSES or c.reviewed
    ]
    for row_num, cell in enumerate(flagged_or_reviewed, start=2):
        row_label: int | str = "Header: Date" if is_header_date_cell(cell) else cell.row_index
        col_label: int | str = "Header" if is_header_date_cell(cell) else cell.col_index
        ws.cell(row=row_num, column=1, value=row_label)
        ws.cell(row=row_num, column=2, value=col_label)
        ws.cell(row=row_num, column=3, value=resolve_cell_value(cell))
        ws.cell(row=row_num, column=4, value=cell.status.value)
        ws.cell(row=row_num, column=5, value=cell.reviewed_by or "")
        ws.cell(row=row_num, column=6, value=_format_iso(cell.reviewed_at))
        ws.cell(row=row_num, column=7, value=cell.page)
        ws.cell(row=row_num, column=8, value=cell.second_pass_value or "")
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

        page_meta: dict[str, str] = {}
        page_headers = headers
        page_img_path: Path | None = None
        if job.cleaned_file:
            candidate_img = Path(job.cleaned_file).parent / f"page_{page_num}.png"
            if candidate_img.is_file():
                page_img_path = candidate_img
            sidecar = load_page_metadata(candidate_img)
            raw_meta = sidecar.get("metadata")
            if isinstance(raw_meta, dict):
                page_meta = {str(k): str(v) for k, v in raw_meta.items() if v is not None and str(v).strip()}
            if not page_headers:
                raw_hdrs = sidecar.get("headers")
                if isinstance(raw_hdrs, list) and any(str(h).strip() for h in raw_hdrs):
                    page_headers = [str(h).strip() for h in raw_hdrs]

        _write_page_sheet(
            ws,
            page_map.get(page_num, []),
            page_headers,
            metadata=page_meta,
            page_image_path=page_img_path,
        )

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
