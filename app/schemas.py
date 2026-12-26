"""Pydantic request and response schemas for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.models import CellStatus, JobStatus


class ErrorResponse(BaseModel):
    """Standard JSON error payload returned by all API error handlers."""

    error: str
    detail: Any = None
    status_code: int
    request_id: Optional[str] = None


class HealthResponse(BaseModel):
    """Service health and configuration summary."""

    status: str
    app: str
    version: str
    environment: str
    gemini_configured: bool
    gemini_model: str
    google_sheets_configured: bool


class CellRead(BaseModel):
    """Read schema for an extracted inspection cell."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    job_id: str
    page: int
    row_index: int
    col_index: int
    value: Optional[str] = None
    raw_text: Optional[str] = None
    confidence: Optional[float] = None
    status: CellStatus
    second_pass_value: Optional[str] = None
    confirmed_value: Optional[str] = None
    reviewed: bool
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[datetime] = None
    crop_url: Optional[str] = None
    column_name: Optional[str] = None
    limit_text: Optional[str] = None
    reads_differ: bool = False
    merged_span: bool = False


class JobSummary(BaseModel):
    """Compact representation of an inspection job for list views."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    updated_at: datetime
    status: JobStatus
    error: Optional[str] = None
    template_name: str
    source_file: str
    cleaned_file: Optional[str] = None
    page_count: int


class JobCreateResponse(BaseModel):
    """Response returned after accepting a document upload."""

    job_id: str
    job: JobSummary
    message: str


class JobListResponse(BaseModel):
    """Paginated list of inspection jobs."""

    items: list[JobSummary]
    total: int
    limit: int
    offset: int


class JobDetail(JobSummary):
    """Detailed representation of an inspection job including extracted cells."""

    cells: list[CellRead] = Field(default_factory=list)


class CellReviewRequest(BaseModel):
    """Payload for `POST /api/reviews/{cell_id}`."""

    confirmed_value: Optional[str] = None
    reviewer: str = Field(default="operator", min_length=1, max_length=128)


class CellReviewResponse(BaseModel):
    """Response returned after confirming or correcting a single cell."""

    cell: CellRead
    job: JobSummary
    remaining_flagged: int
    excel_generated: bool


class ConfirmAllRequest(BaseModel):
    """Payload for `POST /api/jobs/{job_id}/confirm-all`."""

    reviewer: str = Field(default="operator", min_length=1, max_length=128)


class ReviewItemUpdate(BaseModel):
    """Single cell confirmation or correction submitted by a reviewer."""

    cell_id: str
    confirmed_value: Optional[str] = None


class ReviewSubmission(BaseModel):
    """Payload for submitting bulk human review updates on a job."""

    reviewer: str = Field(default="operator", min_length=1, max_length=128)
    mark_completed: bool = False
    updates: list[ReviewItemUpdate] = Field(default_factory=list)


class AuditLogRead(BaseModel):
    """Read schema for an immutable audit log entry."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    job_id: str
    cell_id: Optional[str] = None
    action: str
    detail: str
    created_at: datetime


class JobReviewResponse(BaseModel):
    """Combined job review payload including flagged cells, crop URLs, and audit logs."""

    job: JobSummary
    cells: list[CellRead]
    flagged_count: int
    reviewed_count: int = 0
    total_flagged: int = 0
    audit_logs: list[AuditLogRead]


class SheetsExportStatusResponse(BaseModel):
    """Status payload for the optional Google Sheets export endpoint."""

    job_id: str
    configured: bool
    implemented: bool
    google_sheet_url: Optional[str] = None
    message: str
