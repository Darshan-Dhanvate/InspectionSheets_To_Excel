"""Pydantic request and response schemas for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.models import FieldStatus, JobStatus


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


class JobPageRead(BaseModel):
    """Read schema for an inspection page."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    job_id: int
    page_number: int
    image_path: str
    preprocessed_path: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    created_at: datetime


class ExtractedFieldRead(BaseModel):
    """Read schema for an extracted inspection field."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    job_id: int
    page_id: Optional[int] = None
    row_index: int
    field_name: str
    raw_value: Optional[str] = None
    normalized_value: Optional[str] = None
    second_pass_value: Optional[str] = None
    confidence: Optional[float] = None
    status: FieldStatus
    validation_error: Optional[str] = None
    bbox_json: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class JobSummary(BaseModel):
    """Compact representation of an inspection job for list views."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    original_filename: str
    content_type: str
    file_size_bytes: int
    sheet_type: str
    status: JobStatus
    page_count: int
    output_xlsx_path: Optional[str] = None
    google_sheet_url: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class JobCreateResponse(BaseModel):
    """Response returned after accepting a document upload."""

    job: JobSummary
    message: str


class JobListResponse(BaseModel):
    """Paginated list of inspection jobs."""

    items: list[JobSummary]
    total: int
    limit: int
    offset: int


class JobDetail(JobSummary):
    """Detailed representation of an inspection job including pages and fields."""

    pages: list[JobPageRead] = Field(default_factory=list)
    fields: list[ExtractedFieldRead] = Field(default_factory=list)


class ReviewItemUpdate(BaseModel):
    """Single field correction or approval submitted by a reviewer."""

    field_id: int
    corrected_value: Optional[str] = None
    approved: bool = True
    note: Optional[str] = Field(default=None, max_length=1000)


class ReviewSubmission(BaseModel):
    """Payload for submitting human review updates on a job."""

    reviewer: str = Field(default="operator", min_length=1, max_length=128)
    mark_completed: bool = False
    note: Optional[str] = Field(default=None, max_length=1000)
    updates: list[ReviewItemUpdate] = Field(default_factory=list)


class ReviewEntryRead(BaseModel):
    """Read schema for a persisted review audit entry."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    job_id: int
    field_id: Optional[int] = None
    reviewer: str
    previous_value: Optional[str] = None
    corrected_value: Optional[str] = None
    approved: bool
    note: Optional[str] = None
    created_at: datetime


class JobReviewResponse(BaseModel):
    """Combined job review payload including fields and audit entries."""

    job: JobSummary
    fields: list[ExtractedFieldRead]
    flagged_count: int
    reviews: list[ReviewEntryRead]


class SheetsExportStatusResponse(BaseModel):
    """Status payload for the optional Google Sheets export endpoint."""

    job_id: int
    configured: bool
    implemented: bool
    google_sheet_url: Optional[str] = None
    message: str
