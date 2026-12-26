"""Excel and optional Google Sheets report export API endpoints."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse
from openpyxl import load_workbook
from sqlmodel import Session

from app.config import Settings
from app.database import get_session
from app.logging_config import log_pipeline_event
from app.models import Job
from app.pipeline import excel_writer
from app.schemas import SheetsExportStatusResponse
from app.services.google_sheets import (
    GoogleSheetsError,
    GoogleSheetsNotConfiguredError,
    GoogleSheetsService,
)

router = APIRouter(prefix="/api/jobs", tags=["reports"])
logger = logging.getLogger("inspection.api.reports")

_XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _get_sheets_service(request: Request) -> GoogleSheetsService:
    return request.app.state.google_sheets_service


def _ensure_xlsx_path(job: Job, session: Session, settings: Settings):
    output_root = settings.output_dir.resolve()
    target_path = excel_writer.build_output_path(job, output_dir=output_root).resolve()
    try:
        target_path.relative_to(output_root)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid report path.") from exc

    if not target_path.is_file():
        target_path = excel_writer.export_job(
            job,
            output_dir=output_root,
            rules_dir=settings.rules_dir,
            upload_rules_dir=settings.upload_dir / "rules",
            session=session,
        )
    return target_path


@router.get("/{job_id}/export.xlsx")
def export_job_excel(
    job_id: str,
    request: Request,
    session: Session = Depends(get_session),
) -> FileResponse:
    """Download `output/<job_id>_<template>.xlsx`, generating it if not yet present."""
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")

    settings = _get_settings(request)
    target_path = _ensure_xlsx_path(job, session, settings)

    log_pipeline_event(
        logger,
        "excel_export",
        "download_served",
        job_id=job_id,
        filename=target_path.name,
    )
    return FileResponse(path=target_path, media_type=_XLSX_MEDIA_TYPE, filename=target_path.name)


@router.get("/{job_id}/sheets", response_model=SheetsExportStatusResponse)
def get_job_sheets_status(
    job_id: str,
    request: Request,
    session: Session = Depends(get_session),
) -> SheetsExportStatusResponse:
    """Return Google Sheets integration configuration status for a job."""
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")

    sheets_service = _get_sheets_service(request)
    configured = sheets_service.is_configured()
    return SheetsExportStatusResponse(
        job_id=job_id,
        configured=configured,
        implemented=True,
        google_sheet_url=None,
        message=(
            "Google Sheets export is ready. POST to this endpoint to upload."
            if configured
            else "GOOGLE_SHEETS_CREDENTIALS_JSON is not configured. See README.md for setup instructions."
        ),
    )


@router.post("/{job_id}/sheets", response_model=SheetsExportStatusResponse)
def export_job_to_sheets(
    job_id: str,
    request: Request,
    session: Session = Depends(get_session),
) -> SheetsExportStatusResponse:
    """Upload the job workbook tabs to Google Sheets and return the created sheet URL.

    Returns HTTP 400 with a clear message when `GOOGLE_SHEETS_CREDENTIALS_JSON` is unset.
    """
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")

    sheets_service = _get_sheets_service(request)
    if not sheets_service.is_configured():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Google Sheets export is not configured. Set GOOGLE_SHEETS_CREDENTIALS_JSON "
                "in your .env file (see README.md for service account setup instructions)."
            ),
        )

    settings = _get_settings(request)
    xlsx_path = _ensure_xlsx_path(job, session, settings)

    # Read tabs directly from the generated workbook so Sheets mirrors the Excel output.
    wb = load_workbook(str(xlsx_path), data_only=True)
    tabs: dict[str, list[list[Any]]] = {}
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        tabs[sheet_name] = [
            ["" if val is None else val for val in row]
            for row in ws.iter_rows(values_only=True)
        ]
    wb.close()

    title = f"{job.template_name}_{job.id[:8]}"
    try:
        url = sheets_service.export_sheets_data(job_id=job.id, title=title, tabs=tabs)
    except GoogleSheetsNotConfiguredError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except GoogleSheetsError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return SheetsExportStatusResponse(
        job_id=job_id,
        configured=True,
        implemented=True,
        google_sheet_url=url,
        message="Exported successfully to Google Sheets.",
    )
