"""Human review API endpoints."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlmodel import Session, select

from app.config import Settings
from app.database import get_session
from app.logging_config import log_pipeline_event
from app.models import AuditLog, Cell, CellStatus, Job, JobStatus, utc_now
from app.pipeline import excel_writer
from app.pipeline.gemini_reader import (
    extract_column_headers,
    is_header_date_cell,
    load_page_metadata,
)
from app.pipeline.grid_utils import build_merged_cell_spans, values_match, values_match_strict
from app.pipeline.second_pass import (
    FLAGGED_STATUSES,
    cell_has_checkable_symbol,
    crop_cell_region,
    crop_header_date_region,
    resolve_page_image_path,
)
from app.pipeline.validator import (
    _index_column_rules,
    compute_row_spec_bounds_map,
    load_rules_for_job,
)
from app.schemas import (
    AuditLogRead,
    CellRead,
    CellReviewRequest,
    CellReviewResponse,
    ConfirmAllRequest,
    JobReviewResponse,
    JobSummary,
    ReviewSubmission,
)

router = APIRouter(prefix="/api", tags=["reviews"])
logger = logging.getLogger("inspection.api.reviews")


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _ensure_cell_crop(
    job: Job,
    cell: Cell,
    page_dims: dict[int, tuple[int, int]],
    settings: Settings,
    *,
    col_span: tuple[int, int] | None = None,
) -> str | None:
    """Return `/crops/<job_id>/<cell_id>.png`, generating the crop on demand if missing."""
    crops_root = settings.upload_dir / "crops"
    crop_path = crops_root / job.id / f"{cell.id}.png"
    if not crop_path.is_file():
        page_path = resolve_page_image_path(job, cell.page)
        if page_path is None:
            return None
        total_rows, total_cols = page_dims.get(cell.page, (1, 1))
        try:
            if is_header_date_cell(cell):
                crop_header_date_region(
                    page_path,
                    total_rows=total_rows,
                    total_cols=total_cols,
                    output_path=crop_path,
                    upscale=2.5,
                )
            else:
                crop_cell_region(
                    page_path,
                    row_index=cell.row_index,
                    col_index=cell.col_index,
                    total_rows=total_rows,
                    total_cols=total_cols,
                    output_path=crop_path,
                    col_span=col_span,
                )
        except Exception as exc:
            logger.warning(
                f"Failed to generate crop for cell {cell.id}: {exc}",
                extra={"stage": "review", "event": "crop_generation_failed", "job_id": job.id},
            )
            return None
    return f"/crops/{job.id}/{cell.id}.png"


def _compute_page_dims(cells: list[Cell]) -> dict[int, tuple[int, int]]:
    page_dims: dict[int, tuple[int, int]] = {}
    for cell in cells:
        if cell.row_index < 0:
            continue
        max_r, max_c = page_dims.get(cell.page, (0, 0))
        page_dims[cell.page] = (max(max_r, cell.row_index + 1), max(max_c, cell.col_index + 1))
    return page_dims


def _format_limit_text(
    col_rule: dict | None,
    row_bounds: tuple[float | None, float | None] | None,
) -> str | None:
    low: float | None = None
    high: float | None = None
    if col_rule:
        if col_rule.get("min") is not None:
            low = float(col_rule["min"])
        if col_rule.get("max") is not None:
            high = float(col_rule["max"])
    if row_bounds is not None:
        r_low, r_high = row_bounds
        if low is None and r_low is not None:
            low = r_low
        if high is None and r_high is not None:
            high = r_high
    if low is None and high is None:
        return None
    if low is not None and high is not None:
        return f"{low:g} – {high:g}"
    if high is not None:
        return f"Max {high:g}"
    return f"Min {low:g}"


def _build_page_review_context(
    job: Job,
    all_cells: list[Cell],
    page_dims: dict[int, tuple[int, int]],
    settings: Settings,
) -> tuple[
    dict[int, list[str]],
    dict[int, dict[tuple[int, int], tuple[int, int]]],
    dict[int, dict],
    dict[str, tuple[float | None, float | None]],
]:
    loaded_rules = load_rules_for_job(
        job,
        rules_dir=settings.rules_dir,
        upload_rules_dir=settings.upload_dir / "rules",
    )
    fallback_headers = extract_column_headers(loaded_rules)
    col_rules = _index_column_rules(loaded_rules)
    row_bounds_map = compute_row_spec_bounds_map(job, all_cells, loaded_rules=loaded_rules)

    page_headers: dict[int, list[str]] = {}
    page_spans: dict[int, dict[tuple[int, int], tuple[int, int]]] = {}
    for page_num, (total_rows, total_cols) in page_dims.items():
        page_path = resolve_page_image_path(job, page_num)
        headers: list[str] = list(fallback_headers)
        if page_path is not None:
            meta = load_page_metadata(page_path)
            raw_hdrs = meta.get("headers")
            if isinstance(raw_hdrs, list) and any(str(h).strip() for h in raw_hdrs):
                headers = [str(h).strip() for h in raw_hdrs]
        page_headers[page_num] = headers
        if page_path is not None and headers:
            page_spans[page_num] = build_merged_cell_spans(
                page_path,
                headers=headers,
                total_rows=total_rows,
                total_cols=max(total_cols, len(headers)),
            )
    return page_headers, page_spans, col_rules, row_bounds_map


def _serialize_cell(
    job: Job,
    cell: Cell,
    page_dims: dict[int, tuple[int, int]],
    settings: Settings,
    *,
    include_crop: bool,
    page_headers: dict[int, list[str]] | None = None,
    page_spans: dict[int, dict[tuple[int, int], tuple[int, int]]] | None = None,
    col_rules: dict[int, dict] | None = None,
    row_bounds_map: dict[str, tuple[float | None, float | None]] | None = None,
) -> CellRead:
    data = CellRead.model_validate(cell)
    col_span = (page_spans or {}).get(cell.page, {}).get((cell.row_index, cell.col_index))
    data.merged_span = bool(col_span is not None and col_span[1] > col_span[0])

    if is_header_date_cell(cell):
        data.column_name = "Header: Date"
    else:
        headers = (page_headers or {}).get(cell.page, [])
        if 0 <= cell.col_index < len(headers) and headers[cell.col_index]:
            data.column_name = headers[cell.col_index]

    data.limit_text = _format_limit_text(
        (col_rules or {}).get(cell.col_index),
        (row_bounds_map or {}).get(cell.id),
    )

    first = (cell.value or "").strip()
    second = (cell.second_pass_value or "").strip()
    use_strict = is_header_date_cell(cell) or cell_has_checkable_symbol(first) or cell_has_checkable_symbol(second)
    if first and second:
        data.reads_differ = not (values_match_strict(first, second) if use_strict else values_match(first, second))
    else:
        data.reads_differ = False

    if include_crop:
        data.crop_url = _ensure_cell_crop(job, cell, page_dims, settings, col_span=col_span)
    return data


def _try_regenerate_excel(job: Job, all_cells: list[Cell], settings: Settings) -> bool:
    """Regenerate the job Excel workbook with confirmed values."""
    try:
        excel_writer.export_job(
            job,
            output_dir=settings.output_dir,
            rules_dir=settings.rules_dir,
            upload_rules_dir=settings.upload_dir / "rules",
        )
        return True
    except Exception as exc:
        log_pipeline_event(
            logger,
            "review",
            "excel_regeneration_failed",
            job_id=job.id,
            level=logging.WARNING,
            error=str(exc),
        )
        return False


def _build_review_response(
    session: Session,
    job: Job,
    settings: Settings,
    *,
    flagged_only: bool = True,
) -> JobReviewResponse:
    all_cells = list(
        session.exec(
            select(Cell)
            .where(Cell.job_id == job.id)
            .order_by(Cell.page.asc(), Cell.row_index.asc(), Cell.col_index.asc())
        ).all()
    )
    page_dims = _compute_page_dims(all_cells)
    page_headers, page_spans, col_rules, row_bounds_map = _build_page_review_context(
        job, all_cells, page_dims, settings
    )
    flagged_cells = [c for c in all_cells if c.status in FLAGGED_STATUSES and not c.reviewed]
    reviewed_count = sum(1 for c in all_cells if c.reviewed)
    visible_cells = flagged_cells if flagged_only else all_cells

    audit_logs = session.exec(
        select(AuditLog)
        .where(AuditLog.job_id == job.id)
        .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
    ).all()

    return JobReviewResponse(
        job=JobSummary.model_validate(job),
        cells=[
            _serialize_cell(
                job,
                cell,
                page_dims,
                settings,
                include_crop=(cell.status in FLAGGED_STATUSES and not cell.reviewed)
                or (settings.upload_dir / "crops" / job.id / f"{cell.id}.png").is_file(),
                page_headers=page_headers,
                page_spans=page_spans,
                col_rules=col_rules,
                row_bounds_map=row_bounds_map,
            )
            for cell in visible_cells
        ],
        flagged_count=len(flagged_cells),
        reviewed_count=reviewed_count,
        total_flagged=len(flagged_cells) + reviewed_count,
        audit_logs=[AuditLogRead.model_validate(entry) for entry in audit_logs],
    )


def _finalize_if_complete(job: Job, session: Session, settings: Settings) -> tuple[int, bool]:
    all_cells = list(
        session.exec(
            select(Cell)
            .where(Cell.job_id == job.id)
            .order_by(Cell.page.asc(), Cell.row_index.asc(), Cell.col_index.asc())
        ).all()
    )
    remaining = sum(1 for c in all_cells if c.status in FLAGGED_STATUSES and not c.reviewed)
    excel_generated = False
    if remaining == 0:
        job.status = JobStatus.COMPLETED
        job.error = None
        session.add(job)
        session.commit()
        session.refresh(job)
        excel_generated = _try_regenerate_excel(job, all_cells, settings)
    return remaining, excel_generated


@router.get("/jobs/{job_id}/review", response_model=JobReviewResponse)
def get_job_review(
    job_id: str,
    request: Request,
    response: Response,
    flagged_only: bool = Query(default=True),
    session: Session = Depends(get_session),
) -> JobReviewResponse:
    """Retrieve flagged cells (with crop image URLs) and audit log history for a job."""
    response.headers["Cache-Control"] = "no-store"
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")
    return _build_review_response(session, job, _get_settings(request), flagged_only=flagged_only)


@router.post("/reviews/{cell_id}", response_model=CellReviewResponse)
def review_single_cell(
    cell_id: str,
    payload: CellReviewRequest,
    request: Request,
    session: Session = Depends(get_session),
) -> CellReviewResponse:
    """Confirm or correct a single flagged cell and complete the job if none remain."""
    cell = session.get(Cell, cell_id)
    if cell is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Cell {cell_id} not found.")

    job = session.get(Job, cell.job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {cell.job_id} not found.")

    now = utc_now()
    cell.confirmed_value = payload.confirmed_value
    cell.reviewed = True
    cell.reviewed_by = payload.reviewer
    cell.reviewed_at = now
    cell.status = CellStatus.OK
    session.add(cell)
    session.commit()
    session.refresh(cell)

    settings = _get_settings(request)
    remaining, excel_generated = _finalize_if_complete(job, session, settings)

    all_cells = list(session.exec(select(Cell).where(Cell.job_id == job.id)).all())
    page_dims = _compute_page_dims(all_cells)
    log_pipeline_event(
        logger,
        "review",
        "cell_confirmed",
        job_id=job.id,
        cell_id=cell.id,
        reviewer=payload.reviewer,
        remaining_flagged=remaining,
        excel_generated=excel_generated,
    )

    return CellReviewResponse(
        cell=_serialize_cell(job, cell, page_dims, settings, include_crop=False),
        job=JobSummary.model_validate(job),
        remaining_flagged=remaining,
        excel_generated=excel_generated,
    )


@router.post("/jobs/{job_id}/confirm-all", response_model=JobReviewResponse)
def confirm_all_flagged_cells(
    job_id: str,
    payload: ConfirmAllRequest,
    request: Request,
    session: Session = Depends(get_session),
) -> JobReviewResponse:
    """Accept every unreviewed flagged cell's AI reading (second pass preferred) at once."""
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")

    settings = _get_settings(request)
    now = utc_now()
    flagged_cells = list(
        session.exec(
            select(Cell)
            .where(Cell.job_id == job_id)
            .order_by(Cell.page.asc(), Cell.row_index.asc(), Cell.col_index.asc())
        ).all()
    )
    confirmed_count = 0
    for cell in flagged_cells:
        if cell.status in FLAGGED_STATUSES and not cell.reviewed:
            cell.confirmed_value = (
                cell.second_pass_value if cell.second_pass_value is not None else cell.value
            )
            cell.reviewed = True
            cell.reviewed_by = payload.reviewer
            cell.reviewed_at = now
            cell.status = CellStatus.OK
            session.add(cell)
            confirmed_count += 1

    session.commit()
    remaining, excel_generated = _finalize_if_complete(job, session, settings)

    log_pipeline_event(
        logger,
        "review",
        "confirm_all",
        job_id=job_id,
        reviewer=payload.reviewer,
        confirmed_count=confirmed_count,
        remaining_flagged=remaining,
        excel_generated=excel_generated,
    )
    return _build_review_response(session, job, settings, flagged_only=True)


@router.post("/jobs/{job_id}/review", response_model=JobReviewResponse)
def submit_job_review(
    job_id: str,
    payload: ReviewSubmission,
    request: Request,
    session: Session = Depends(get_session),
) -> JobReviewResponse:
    """Record bulk human reviewer confirmations/corrections on extracted job cells."""
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")

    settings = _get_settings(request)
    now = utc_now()
    for item in payload.updates:
        cell = session.get(Cell, item.cell_id)
        if cell is None or cell.job_id != job_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cell {item.cell_id} not found for job {job_id}.",
            )
        if item.confirmed_value is not None:
            cell.confirmed_value = item.confirmed_value
        cell.status = CellStatus.OK
        cell.reviewed = True
        cell.reviewed_by = payload.reviewer
        cell.reviewed_at = now
        session.add(cell)

    if payload.mark_completed:
        job.status = JobStatus.COMPLETED
        session.add(job)

    session.commit()
    session.refresh(job)

    remaining, excel_generated = _finalize_if_complete(job, session, settings)
    log_pipeline_event(
        logger,
        "review",
        "review_submitted",
        job_id=job_id,
        reviewer=payload.reviewer,
        update_count=len(payload.updates),
        remaining_flagged=remaining,
        excel_generated=excel_generated,
    )
    return _build_review_response(session, job, settings, flagged_only=False)
