"""Upload and job management API endpoints."""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from sqlmodel import Session, func, select

from app.config import Settings
from app.database import get_session
from app.logging_config import log_pipeline_event
from app.models import ExtractedField, InspectionJob, InspectionPage, JobStatus
from app.schemas import (
    ExtractedFieldRead,
    JobCreateResponse,
    JobDetail,
    JobListResponse,
    JobPageRead,
    JobSummary,
)

router = APIRouter(prefix="/api", tags=["uploads"])
logger = logging.getLogger("inspection.api.uploads")

_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_SAFE_SHEET_TYPE_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _sanitize_filename(filename: str) -> str:
    base = Path(filename or "upload").name.strip()
    return base[:255] if base else "upload"


@router.post("/upload", response_model=JobCreateResponse, status_code=status.HTTP_201_CREATED)
async def upload_inspection_file(
    request: Request,
    file: UploadFile = File(...),
    sheet_type: str = Form("default"),
    session: Session = Depends(get_session),
) -> JobCreateResponse:
    """Accept an inspection sheet image or PDF, store it, and create a job record.

    Processing pipeline stages are intentionally not triggered yet.
    """
    settings = _get_settings(request)
    clean_sheet_type = sheet_type.strip() or "default"
    if not _SAFE_SHEET_TYPE_RE.match(clean_sheet_type):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid sheet_type. Use 1-64 alphanumeric characters, hyphens, or underscores.",
        )

    original_filename = _sanitize_filename(file.filename or "")
    suffix = Path(original_filename).suffix.lower()
    if suffix not in settings.allowed_extensions:
        allowed = ", ".join(sorted(settings.allowed_extensions))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{suffix or 'unknown'}'. Allowed extensions: {allowed}.",
        )

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{uuid.uuid4().hex}{suffix}"
    destination = (settings.upload_dir / stored_filename).resolve()
    upload_root = settings.upload_dir.resolve()
    if destination.parent != upload_root:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid upload destination.")

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    total_bytes = 0
    try:
        with destination.open("wb") as out_file:
            while True:
                chunk = await file.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum size of {settings.max_upload_size_mb} MB.",
                    )
                out_file.write(chunk)
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    except OSError as exc:
        destination.unlink(missing_ok=True)
        logger.exception("Failed to write uploaded file", extra={"stage": "upload", "event": "write_error"})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist uploaded file.",
        ) from exc
    finally:
        await file.close()

    if total_bytes == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    job = InspectionJob(
        original_filename=original_filename,
        stored_path=str(destination),
        content_type=file.content_type or "application/octet-stream",
        file_size_bytes=total_bytes,
        sheet_type=clean_sheet_type,
        status=JobStatus.PENDING,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    log_pipeline_event(
        logger,
        "upload",
        "job_created",
        job_id=job.id,
        filename=original_filename,
        sheet_type=clean_sheet_type,
        size_bytes=total_bytes,
    )

    return JobCreateResponse(
        job=JobSummary.model_validate(job),
        message="File uploaded and queued (pipeline processing not yet implemented).",
    )


@router.get("/jobs", response_model=JobListResponse)
def list_jobs(
    status_filter: Optional[JobStatus] = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
) -> JobListResponse:
    """Return a paginated list of inspection jobs ordered newest first."""
    base_query = select(InspectionJob)
    count_query = select(func.count()).select_from(InspectionJob)

    if status_filter is not None:
        base_query = base_query.where(InspectionJob.status == status_filter)
        count_query = count_query.where(InspectionJob.status == status_filter)

    total = session.exec(count_query).one()
    jobs = session.exec(
        base_query.order_by(InspectionJob.created_at.desc(), InspectionJob.id.desc())
        .offset(offset)
        .limit(limit)
    ).all()

    return JobListResponse(
        items=[JobSummary.model_validate(job) for job in jobs],
        total=int(total),
        limit=limit,
        offset=offset,
    )


@router.get("/jobs/{job_id}", response_model=JobDetail)
def get_job(job_id: int, session: Session = Depends(get_session)) -> JobDetail:
    """Return full details for a single inspection job including pages and fields."""
    job = session.get(InspectionJob, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")

    pages = session.exec(
        select(InspectionPage)
        .where(InspectionPage.job_id == job_id)
        .order_by(InspectionPage.page_number.asc())
    ).all()
    fields = session.exec(
        select(ExtractedField)
        .where(ExtractedField.job_id == job_id)
        .order_by(ExtractedField.row_index.asc(), ExtractedField.id.asc())
    ).all()

    summary = JobSummary.model_validate(job)
    return JobDetail(
        **summary.model_dump(),
        pages=[JobPageRead.model_validate(page) for page in pages],
        fields=[ExtractedFieldRead.model_validate(field) for field in fields],
    )
