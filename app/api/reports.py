"""Excel and Google Sheets report export API endpoints."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse
from sqlmodel import Session

from app.config import Settings
from app.database import get_session
from app.logging_config import log_pipeline_event
from app.models import Job
from app.schemas import SheetsExportStatusResponse
from app.services.google_sheets import GoogleSheetsService

router = APIRouter(prefix="/api/jobs", tags=["reports"])
logger = logging.getLogger("inspection.api.reports")

_XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _get_sheets_service(request: Request) -> GoogleSheetsService:
    return request.app.state.google_sheets_service


@router.get("/{job_id}/export.xlsx")
def export_job_excel(
    job_id: str,
    request: Request,
    session: Session = Depends(get_session),
) -> FileResponse:
    """Download the generated Excel workbook for a completed inspection job."""
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")

    settings = _get_settings(request)
    output_root = settings.output_dir.resolve()
    target_path = (output_root / f"{job.id}.xlsx").resolve()
    try:
        target_path.relative_to(output_root)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid report path.") from exc

    if not target_path.is_file():
        log_pipeline_event(logger, "excel_export", "not_ready", job_id=job_id, status=job.status.value)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Excel report for job {job_id} has not been generated yet.",
        )

    download_name = f"{job.template_name}-{job.id[:8]}.xlsx"
    log_pipeline_event(logger, "excel_export", "download_served", job_id=job_id, filename=download_name)
    return FileResponse(path=target_path, media_type=_XLSX_MEDIA_TYPE, filename=download_name)


@router.get("/{job_id}/sheets", response_model=SheetsExportStatusResponse)
def get_job_sheets_status(
    job_id: str,
    request: Request,
    session: Session = Depends(get_session),
) -> SheetsExportStatusResponse:
    """Return optional Google Sheets export status for a job (stub endpoint)."""
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")

    sheets_service = _get_sheets_service(request)
    configured = sheets_service.is_configured()
    log_pipeline_event(logger, "google_sheets", "status_checked", job_id=job_id, configured=configured)
    return SheetsExportStatusResponse(
        job_id=job_id,
        configured=configured,
        implemented=False,
        google_sheet_url=None,
        message=(
            "Google Sheets export is not implemented yet. Configure GOOGLE_SHEETS_CREDENTIALS_JSON "
            "when ready to enable Sheets integration."
        ),
    )
