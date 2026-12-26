"""Human review API endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlmodel import Session, select

from app.database import get_session
from app.logging_config import log_pipeline_event
from app.models import (
    ExtractedField,
    FieldStatus,
    InspectionJob,
    JobStatus,
    ReviewEntry,
    utc_now,
)
from app.schemas import (
    ExtractedFieldRead,
    JobReviewResponse,
    JobSummary,
    ReviewEntryRead,
    ReviewSubmission,
)

router = APIRouter(prefix="/api/jobs", tags=["reviews"])
logger = logging.getLogger("inspection.api.reviews")


def _build_review_response(
    session: Session,
    job: InspectionJob,
    *,
    flagged_only: bool = False,
) -> JobReviewResponse:
    all_fields = session.exec(
        select(ExtractedField)
        .where(ExtractedField.job_id == job.id)
        .order_by(ExtractedField.row_index.asc(), ExtractedField.id.asc())
    ).all()
    flagged_count = sum(
        1 for field in all_fields if field.status in {FieldStatus.FLAGGED, FieldStatus.LOW_CONFIDENCE}
    )
    visible_fields = (
        [field for field in all_fields if field.status in {FieldStatus.FLAGGED, FieldStatus.LOW_CONFIDENCE}]
        if flagged_only
        else all_fields
    )
    reviews = session.exec(
        select(ReviewEntry)
        .where(ReviewEntry.job_id == job.id)
        .order_by(ReviewEntry.created_at.desc(), ReviewEntry.id.desc())
    ).all()

    return JobReviewResponse(
        job=JobSummary.model_validate(job),
        fields=[ExtractedFieldRead.model_validate(field) for field in visible_fields],
        flagged_count=flagged_count,
        reviews=[ReviewEntryRead.model_validate(entry) for entry in reviews],
    )


@router.get("/{job_id}/review", response_model=JobReviewResponse)
def get_job_review(
    job_id: int,
    flagged_only: bool = Query(default=False),
    session: Session = Depends(get_session),
) -> JobReviewResponse:
    """Retrieve extracted fields and review audit history for a job."""
    job = session.get(InspectionJob, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")
    return _build_review_response(session, job, flagged_only=flagged_only)


@router.post("/{job_id}/review", response_model=JobReviewResponse)
def submit_job_review(
    job_id: int,
    payload: ReviewSubmission,
    session: Session = Depends(get_session),
) -> JobReviewResponse:
    """Record human reviewer corrections/approvals for extracted job fields."""
    job = session.get(InspectionJob, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")

    now = utc_now()
    for item in payload.updates:
        field = session.get(ExtractedField, item.field_id)
        if field is None or field.job_id != job_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Field {item.field_id} not found for job {job_id}.",
            )

        previous_value = field.normalized_value if field.normalized_value is not None else field.raw_value
        if item.corrected_value is not None:
            field.normalized_value = item.corrected_value
            field.status = FieldStatus.OVERRIDDEN
            field.validation_error = None
        elif item.approved:
            field.status = FieldStatus.OK
            field.validation_error = None
        field.updated_at = now
        session.add(field)

        session.add(
            ReviewEntry(
                job_id=job_id,
                field_id=field.id,
                reviewer=payload.reviewer,
                previous_value=previous_value,
                corrected_value=item.corrected_value,
                approved=item.approved,
                note=item.note or payload.note,
                created_at=now,
            )
        )

    if not payload.updates and payload.note:
        session.add(
            ReviewEntry(
                job_id=job_id,
                field_id=None,
                reviewer=payload.reviewer,
                previous_value=None,
                corrected_value=None,
                approved=True,
                note=payload.note,
                created_at=now,
            )
        )

    if payload.mark_completed:
        job.status = JobStatus.COMPLETED
        job.updated_at = now
        session.add(job)
    elif payload.updates or payload.note:
        job.updated_at = now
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
