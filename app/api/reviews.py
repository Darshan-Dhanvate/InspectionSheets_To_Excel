"""Human review API endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlmodel import Session, select

from app.database import get_session
from app.logging_config import log_pipeline_event
from app.models import AuditLog, Cell, CellStatus, Job, JobStatus, utc_now
from app.schemas import (
    AuditLogRead,
    CellRead,
    JobReviewResponse,
    JobSummary,
    ReviewSubmission,
)

router = APIRouter(prefix="/api/jobs", tags=["reviews"])
logger = logging.getLogger("inspection.api.reviews")

_FLAGGED_STATUSES = {CellStatus.LOW_CONFIDENCE, CellStatus.RULE_VIOLATION}


def _build_review_response(
    session: Session,
    job: Job,
    *,
    flagged_only: bool = False,
) -> JobReviewResponse:
    all_cells = session.exec(
        select(Cell)
        .where(Cell.job_id == job.id)
        .order_by(Cell.page.asc(), Cell.row_index.asc(), Cell.col_index.asc())
    ).all()
    flagged_count = sum(1 for cell in all_cells if cell.status in _FLAGGED_STATUSES and not cell.reviewed)
    visible_cells = (
        [cell for cell in all_cells if cell.status in _FLAGGED_STATUSES and not cell.reviewed]
        if flagged_only
        else all_cells
    )
    audit_logs = session.exec(
        select(AuditLog)
        .where(AuditLog.job_id == job.id)
        .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
    ).all()

    return JobReviewResponse(
        job=JobSummary.model_validate(job),
        cells=[CellRead.model_validate(cell) for cell in visible_cells],
        flagged_count=flagged_count,
        audit_logs=[AuditLogRead.model_validate(entry) for entry in audit_logs],
    )


@router.get("/{job_id}/review", response_model=JobReviewResponse)
def get_job_review(
    job_id: str,
    flagged_only: bool = Query(default=False),
    session: Session = Depends(get_session),
) -> JobReviewResponse:
    """Retrieve extracted cells and audit log history for a job."""
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")
    return _build_review_response(session, job, flagged_only=flagged_only)


@router.post("/{job_id}/review", response_model=JobReviewResponse)
def submit_job_review(
    job_id: str,
    payload: ReviewSubmission,
    session: Session = Depends(get_session),
) -> JobReviewResponse:
    """Record human reviewer confirmations/corrections on extracted job cells."""
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")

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

    log_pipeline_event(
        logger,
        "review",
        "review_submitted",
        job_id=job_id,
        reviewer=payload.reviewer,
        update_count=len(payload.updates),
        mark_completed=payload.mark_completed,
    )

    return _build_review_response(session, job)
