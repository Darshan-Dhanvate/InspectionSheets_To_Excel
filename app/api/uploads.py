"""Upload and job management API endpoints."""

from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from sqlmodel import Session, func, select

from app.config import Settings
from app.database import get_session
from app.logging_config import log_pipeline_event
from app.models import Cell, Job, JobStatus
from app.schemas import (
    CellRead,
    JobCreateResponse,
    JobDetail,
    JobListResponse,
    JobSummary,
)

router = APIRouter(prefix="/api", tags=["uploads"])
logger = logging.getLogger("inspection.api.uploads")

_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_SAFE_TEMPLATE_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_MAX_RULES_SIZE_BYTES = 1 * 1024 * 1024  # 1 MiB


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _sanitize_filename(filename: str) -> str:
    base = Path(filename or "upload").name.strip()
    return base[:255] if base else "upload"


def _resolve_safe_child(root: Path, filename: str) -> Path:
    root_resolved = root.resolve()
    target = (root_resolved / filename).resolve()
    if target.parent != root_resolved:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid upload destination.")
    return target


async def _stream_upload_to_path(upload: UploadFile, destination: Path, max_bytes: int, label: str) -> int:
    total_bytes = 0
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as out_file:
            while True:
                chunk = await upload.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    max_mb = max_bytes / (1024 * 1024)
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"{label} exceeds maximum size of {max_mb:g} MB.",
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
            detail=f"Failed to persist uploaded {label.lower()}.",
        ) from exc
    finally:
        await upload.close()

    if total_bytes == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Uploaded {label.lower()} is empty.")
    return total_bytes


@router.post("/upload", response_model=JobCreateResponse, status_code=status.HTTP_201_CREATED)
async def upload_inspection_file(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    template_name: str = Form("default"),
    rules_file: Optional[UploadFile] = File(default=None),
    session: Session = Depends(get_session),
) -> JobCreateResponse:
    """Accept an inspection sheet (JPG/PNG/PDF, max 15 MB), template name, and optional rules JSON.

    Persists the upload under `uploads/` with a UUID filename, creates a `Job` row
    with `status=uploaded`, schedules the background processing pipeline, and returns the job id.
    """
    settings = _get_settings(request)
    clean_template = template_name.strip() or "default"
    if not _SAFE_TEMPLATE_RE.match(clean_template):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid template_name. Use 1-64 alphanumeric characters, hyphens, or underscores.",
        )

    original_filename = _sanitize_filename(file.filename or "")
    suffix = Path(original_filename).suffix.lower()
    if suffix not in settings.allowed_extensions:
        allowed = ", ".join(sorted(settings.allowed_extensions))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{suffix or 'unknown'}'. Allowed extensions: {allowed}.",
        )

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    stored_filename = f"{uuid.uuid4().hex}{suffix}"
    destination = _resolve_safe_child(settings.upload_dir, stored_filename)
    total_bytes = await _stream_upload_to_path(file, destination, max_bytes, "File")

    saved_rules_path: Optional[Path] = None
    if rules_file is not None and (rules_file.filename or "").strip():
        rules_filename = _sanitize_filename(rules_file.filename or "")
        if Path(rules_filename).suffix.lower() != ".json":
            await rules_file.close()
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Rules file must be a .json file.",
            )
        rules_dir = settings.upload_dir / "rules"
        saved_rules_path = _resolve_safe_child(rules_dir, f"{uuid.uuid4().hex}.json")
        try:
            await _stream_upload_to_path(rules_file, saved_rules_path, _MAX_RULES_SIZE_BYTES, "Rules file")
            parsed = json.loads(saved_rules_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("Rules JSON root must be an object.")
        except HTTPException:
            destination.unlink(missing_ok=True)
            raise
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            saved_rules_path.unlink(missing_ok=True)
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid rules JSON file: {exc}",
            ) from exc

    job = Job(
        template_name=clean_template,
        source_file=str(destination),
        status=JobStatus.UPLOADED,
        page_count=1,
    )
    session.add(job)
    session.commit()
    session.refresh(job)

    # Rename per-job rules file to correlate cleanly with job.id if provided.
    if saved_rules_path is not None and saved_rules_path.exists():
        final_rules_path = _resolve_safe_child(settings.upload_dir / "rules", f"{job.id}.json")
        saved_rules_path.replace(final_rules_path)
        saved_rules_path = final_rules_path

    log_pipeline_event(
        logger,
        "upload",
        "job_created",
        job_id=job.id,
        filename=original_filename,
        template_name=clean_template,
        size_bytes=total_bytes,
        has_rules_file=saved_rules_path is not None,
    )

    pipeline_runner = getattr(request.app.state, "pipeline_runner", None)
    if pipeline_runner is not None:
        background_tasks.add_task(pipeline_runner, job.id, saved_rules_path)

    return JobCreateResponse(
        job_id=job.id,
        job=JobSummary.model_validate(job),
        message="File uploaded and queued for processing.",
    )


@router.get("/jobs", response_model=JobListResponse)
def list_jobs(
    status_filter: Optional[JobStatus] = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
) -> JobListResponse:
    """Return a paginated list of inspection jobs ordered newest first."""
    base_query = select(Job)
    count_query = select(func.count()).select_from(Job)

    if status_filter is not None:
        base_query = base_query.where(Job.status == status_filter)
        count_query = count_query.where(Job.status == status_filter)

    total = session.exec(count_query).one()
    jobs = session.exec(
        base_query.order_by(Job.created_at.desc(), Job.id.desc())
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
def get_job(job_id: str, session: Session = Depends(get_session)) -> JobDetail:
    """Return full details for a single inspection job including all cells."""
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")

    cells = session.exec(
        select(Cell)
        .where(Cell.job_id == job_id)
        .order_by(Cell.page.asc(), Cell.row_index.asc(), Cell.col_index.asc())
    ).all()

    summary = JobSummary.model_validate(job)
    return JobDetail(
        **summary.model_dump(),
        cells=[CellRead.model_validate(cell) for cell in cells],
    )
