"""SQLModel database tables for inspection-to-excel.

These models define the core Phase 1 persistence layer for jobs, pages,
extracted fields, and human review entries. Extend as Phase 1 rules finalize.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class JobStatus(str, Enum):
    """Lifecycle states for an inspection processing job."""

    PENDING = "pending"
    PREPROCESSING = "preprocessing"
    EXTRACTING = "extracting"
    VALIDATING = "validating"
    SECOND_PASS = "second_pass"
    NEEDS_REVIEW = "needs_review"
    COMPLETED = "completed"
    FAILED = "failed"


class FieldStatus(str, Enum):
    """Validation and review state of an extracted inspection field."""

    OK = "ok"
    FLAGGED = "flagged"
    LOW_CONFIDENCE = "low_confidence"
    OVERRIDDEN = "overridden"


class InspectionJob(SQLModel, table=True):
    """Represents a single uploaded inspection sheet document (image or PDF)."""

    __tablename__ = "inspection_jobs"

    id: Optional[int] = Field(default=None, primary_key=True)
    original_filename: str = Field(max_length=255)
    stored_path: str = Field(max_length=1024)
    content_type: str = Field(max_length=128)
    file_size_bytes: int = Field(default=0, ge=0)
    sheet_type: str = Field(default="default", index=True, max_length=128)
    status: JobStatus = Field(default=JobStatus.PENDING, index=True)
    error_message: Optional[str] = Field(default=None)
    page_count: int = Field(default=0, ge=0)
    output_xlsx_path: Optional[str] = Field(default=None, max_length=1024)
    google_sheet_url: Optional[str] = Field(default=None, max_length=1024)
    metadata_json: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now, index=True)
    updated_at: datetime = Field(default_factory=utc_now)


class InspectionPage(SQLModel, table=True):
    """Represents an individual image page belonging to an inspection job."""

    __tablename__ = "inspection_pages"

    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: int = Field(foreign_key="inspection_jobs.id", index=True)
    page_number: int = Field(ge=1)
    image_path: str = Field(max_length=1024)
    preprocessed_path: Optional[str] = Field(default=None, max_length=1024)
    width: Optional[int] = Field(default=None, ge=0)
    height: Optional[int] = Field(default=None, ge=0)
    created_at: datetime = Field(default_factory=utc_now)


class ExtractedField(SQLModel, table=True):
    """Represents a single extracted cell or field from an inspection sheet."""

    __tablename__ = "extracted_fields"

    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: int = Field(foreign_key="inspection_jobs.id", index=True)
    page_id: Optional[int] = Field(default=None, foreign_key="inspection_pages.id", index=True)
    row_index: int = Field(default=0, ge=0)
    field_name: str = Field(index=True, max_length=255)
    raw_value: Optional[str] = Field(default=None)
    normalized_value: Optional[str] = Field(default=None)
    second_pass_value: Optional[str] = Field(default=None)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    status: FieldStatus = Field(default=FieldStatus.OK, index=True)
    validation_error: Optional[str] = Field(default=None)
    bbox_json: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ReviewEntry(SQLModel, table=True):
    """Audit record of a human reviewer approval or correction."""

    __tablename__ = "review_entries"

    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: int = Field(foreign_key="inspection_jobs.id", index=True)
    field_id: Optional[int] = Field(default=None, foreign_key="extracted_fields.id", index=True)
    reviewer: str = Field(default="operator", max_length=128)
    previous_value: Optional[str] = Field(default=None)
    corrected_value: Optional[str] = Field(default=None)
    approved: bool = Field(default=True)
    note: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)
