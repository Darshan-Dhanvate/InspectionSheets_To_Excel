"""SQLModel database tables for inspection-to-excel.

Tables:
- Job: Tracks an uploaded inspection document and its processing state.
- Cell: Stores extracted cell values, validation status, and human review fields.
- AuditLog: Immutable append-only audit trail written automatically on every
  create or update of a Job or Cell.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from sqlalchemy import Enum as SAEnum, event, inspect
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Mapper
from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    """Generate a new UUID4 string suitable for primary keys."""
    return str(uuid.uuid4())


def _enum_type(enum_cls: type[Enum], name: str) -> SAEnum:
    """Create a portable SQLAlchemy Enum storing lowercase `.value` strings."""
    return SAEnum(
        enum_cls,
        name=name,
        native_enum=False,
        values_callable=lambda members: [m.value for m in members],
    )


def _serialize_value(value: Any) -> Any:
    """Convert model attribute values into JSON-serializable primitives."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    return value


class JobStatus(str, Enum):
    """Lifecycle states for an inspection processing job."""

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    NEEDS_REVIEW = "needs_review"
    COMPLETED = "completed"
    FAILED = "failed"


class CellStatus(str, Enum):
    """Validation and extraction status of an individual cell."""

    OK = "ok"
    LOW_CONFIDENCE = "low_confidence"
    RULE_VIOLATION = "rule_violation"
    EMPTY = "empty"


class Job(SQLModel, table=True):
    """Represents a single uploaded inspection document (image or PDF)."""

    __tablename__ = "jobs"

    id: str = Field(default_factory=new_uuid, primary_key=True, max_length=36)
    created_at: datetime = Field(default_factory=utc_now, nullable=False)
    updated_at: datetime = Field(default_factory=utc_now, nullable=False)
    status: JobStatus = Field(
        default=JobStatus.UPLOADED,
        sa_type=_enum_type(JobStatus, "job_status"),
        nullable=False,
        index=True,
    )
    error: Optional[str] = Field(default=None)
    template_name: str = Field(max_length=128)
    source_file: str = Field(max_length=1024)
    cleaned_file: Optional[str] = Field(default=None, max_length=1024)
    page_count: int = Field(default=1, ge=1)


class Cell(SQLModel, table=True):
    """Represents a single extracted cell from an inspection sheet."""

    __tablename__ = "cells"

    id: str = Field(default_factory=new_uuid, primary_key=True, max_length=36)
    job_id: str = Field(foreign_key="jobs.id", nullable=False, index=True, max_length=36)
    page: int = Field(ge=1)
    row_index: int = Field(ge=0)
    col_index: int = Field(ge=0)
    value: Optional[str] = Field(default=None)
    raw_text: Optional[str] = Field(default=None)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    status: CellStatus = Field(
        default=CellStatus.EMPTY,
        sa_type=_enum_type(CellStatus, "cell_status"),
        nullable=False,
        index=True,
    )
    second_pass_value: Optional[str] = Field(default=None)
    confirmed_value: Optional[str] = Field(default=None)
    reviewed: bool = Field(default=False, nullable=False)
    reviewed_by: Optional[str] = Field(default=None, max_length=128)
    reviewed_at: Optional[datetime] = Field(default=None)


class AuditLog(SQLModel, table=True):
    """Audit trail record emitted on every create or update of a Job or Cell."""

    __tablename__ = "audit_logs"

    id: str = Field(default_factory=new_uuid, primary_key=True, max_length=36)
    job_id: str = Field(foreign_key="jobs.id", nullable=False, index=True, max_length=36)
    cell_id: Optional[str] = Field(default=None, foreign_key="cells.id", index=True, max_length=36)
    action: str = Field(max_length=64)
    detail: str = Field(default="")
    created_at: datetime = Field(default_factory=utc_now, nullable=False)


# ---------------------------------------------------------------------------
# Automatic AuditLog hooks (run inside the same DB transaction via Core SQL)
# ---------------------------------------------------------------------------

def _write_audit_row(
    connection: Connection,
    *,
    job_id: str,
    cell_id: Optional[str],
    action: str,
    detail: dict[str, Any],
) -> None:
    connection.execute(
        AuditLog.__table__.insert().values(
            id=new_uuid(),
            job_id=job_id,
            cell_id=cell_id,
            action=action,
            detail=json.dumps(detail, default=_serialize_value, sort_keys=True),
            created_at=utc_now(),
        )
    )


def _collect_changes(target: SQLModel, *, ignore: frozenset[str] = frozenset()) -> dict[str, dict[str, Any]]:
    state = inspect(target)
    changes: dict[str, dict[str, Any]] = {}
    for attr in state.mapper.column_attrs:
        key = attr.key
        if key in ignore:
            continue
        history = state.attrs[key].history
        if not history.has_changes():
            continue
        old_value = history.deleted[0] if history.deleted else None
        new_value = history.added[0] if history.added else getattr(target, key)
        if old_value != new_value:
            changes[key] = {
                "old": _serialize_value(old_value),
                "new": _serialize_value(new_value),
            }
    return changes


def _job_before_update(_mapper: Mapper[Job], _connection: Connection, target: Job) -> None:
    state = inspect(target)
    if not state.attrs["updated_at"].history.has_changes():
        target.updated_at = utc_now()


def _job_after_insert(_mapper: Mapper[Job], connection: Connection, target: Job) -> None:
    action = getattr(target, "_audit_action", None) or "job_created"
    detail = {
        "status": _serialize_value(target.status),
        "template_name": target.template_name,
        "source_file": target.source_file,
        "cleaned_file": target.cleaned_file,
        "page_count": target.page_count,
        "error": target.error,
    }
    _write_audit_row(connection, job_id=target.id, cell_id=None, action=action, detail=detail)


def _job_after_update(_mapper: Mapper[Job], connection: Connection, target: Job) -> None:
    changes = _collect_changes(target, ignore=frozenset({"updated_at"}))
    if not changes:
        return
    action = getattr(target, "_audit_action", None) or "job_updated"
    _write_audit_row(
        connection,
        job_id=target.id,
        cell_id=None,
        action=action,
        detail={"changes": changes},
    )


def _cell_after_insert(_mapper: Mapper[Cell], connection: Connection, target: Cell) -> None:
    action = getattr(target, "_audit_action", None) or "cell_created"
    detail = {
        "page": target.page,
        "row_index": target.row_index,
        "col_index": target.col_index,
        "value": target.value,
        "raw_text": target.raw_text,
        "confidence": target.confidence,
        "status": _serialize_value(target.status),
        "second_pass_value": target.second_pass_value,
        "confirmed_value": target.confirmed_value,
        "reviewed": target.reviewed,
        "reviewed_by": target.reviewed_by,
        "reviewed_at": _serialize_value(target.reviewed_at),
    }
    _write_audit_row(connection, job_id=target.job_id, cell_id=target.id, action=action, detail=detail)


def _cell_after_update(_mapper: Mapper[Cell], connection: Connection, target: Cell) -> None:
    changes = _collect_changes(target)
    if not changes:
        return
    action = getattr(target, "_audit_action", None) or "cell_updated"
    _write_audit_row(
        connection,
        job_id=target.job_id,
        cell_id=target.id,
        action=action,
        detail={"changes": changes},
    )


_LISTENERS_REGISTERED = False


def register_audit_listeners() -> None:
    """Attach SQLAlchemy event listeners for automatic AuditLog recording."""
    global _LISTENERS_REGISTERED
    if _LISTENERS_REGISTERED:
        return
    event.listen(Job, "before_update", _job_before_update)
    event.listen(Job, "after_insert", _job_after_insert)
    event.listen(Job, "after_update", _job_after_update)
    event.listen(Cell, "after_insert", _cell_after_insert)
    event.listen(Cell, "after_update", _cell_after_update)
    _LISTENERS_REGISTERED = True


register_audit_listeners()
