"""Unit tests for Job, Cell, and AuditLog SQLModel tables using in-memory SQLite."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, SQLModel, select

from app.database import DEFAULT_DB_PATH, create_db_engine
from app.models import AuditLog, Cell, CellStatus, Job, JobStatus


@pytest.fixture()
def engine():
    eng = create_db_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(eng)
    try:
        yield eng
    finally:
        eng.dispose()


@pytest.fixture()
def session(engine):
    with Session(engine) as db:
        yield db


def _indexed_columns(engine, table_name: str) -> set[str]:
    indexed: set[str] = set()
    with engine.connect() as conn:
        indexes = conn.execute(text(f"PRAGMA index_list('{table_name}')")).mappings().all()
        for idx in indexes:
            cols = conn.execute(text(f"PRAGMA index_info('{idx['name']}')")).mappings().all()
            for col in cols:
                indexed.add(col["name"])
    return indexed


def test_default_database_path_is_app_data_db() -> None:
    assert DEFAULT_DB_PATH.name == "data.db"
    assert DEFAULT_DB_PATH.parent.name == "app"


def test_schema_columns_and_indexes(engine) -> None:
    with engine.connect() as conn:
        job_cols = {row["name"] for row in conn.execute(text("PRAGMA table_info('jobs')")).mappings()}
        cell_cols = {row["name"] for row in conn.execute(text("PRAGMA table_info('cells')")).mappings()}
        audit_cols = {row["name"] for row in conn.execute(text("PRAGMA table_info('audit_logs')")).mappings()}

    assert job_cols == {
        "id",
        "created_at",
        "updated_at",
        "status",
        "error",
        "template_name",
        "source_file",
        "cleaned_file",
        "page_count",
    }
    assert cell_cols == {
        "id",
        "job_id",
        "page",
        "row_index",
        "col_index",
        "value",
        "raw_text",
        "confidence",
        "status",
        "second_pass_value",
        "confirmed_value",
        "reviewed",
        "reviewed_by",
        "reviewed_at",
    }
    assert audit_cols == {"id", "job_id", "cell_id", "action", "detail", "created_at"}

    assert "status" in _indexed_columns(engine, "jobs")
    cell_indexed = _indexed_columns(engine, "cells")
    assert "job_id" in cell_indexed
    assert "status" in cell_indexed
    assert "job_id" in _indexed_columns(engine, "audit_logs")


def test_job_create_and_update_write_audit_logs(session: Session, engine) -> None:
    job = Job(template_name="daily_safety", source_file="uploads/sheet1.png")
    session.add(job)
    session.commit()
    session.refresh(job)

    # UUID string PK and defaults
    assert uuid.UUID(job.id)
    assert job.status == JobStatus.UPLOADED
    assert job.page_count == 1
    assert job.error is None
    assert job.cleaned_file is None
    assert job.created_at is not None
    assert job.updated_at is not None

    # Verify lowercase enum value stored in SQLite
    with engine.connect() as conn:
        stored_status = conn.execute(
            text("SELECT status FROM jobs WHERE id = :id"), {"id": job.id}
        ).scalar_one()
    assert stored_status == "uploaded"

    # AuditLog created on insert
    logs = session.exec(select(AuditLog).where(AuditLog.job_id == job.id)).all()
    assert len(logs) == 1
    assert logs[0].action == "job_created"
    assert logs[0].cell_id is None
    assert json.loads(logs[0].detail)["status"] == "uploaded"

    # Update job and confirm second AuditLog row captures changes
    previous_updated_at = job.updated_at
    job.status = JobStatus.PROCESSING
    job.cleaned_file = "uploads/sheet1_clean.png"
    job.page_count = 2
    session.add(job)
    session.commit()
    session.refresh(job)

    assert job.status == JobStatus.PROCESSING
    assert job.updated_at >= previous_updated_at

    logs = session.exec(
        select(AuditLog).where(AuditLog.job_id == job.id).order_by(AuditLog.created_at.asc())
    ).all()
    assert len(logs) == 2
    assert logs[1].action == "job_updated"
    changes = json.loads(logs[1].detail)["changes"]
    assert changes["status"] == {"old": "uploaded", "new": "processing"}
    assert changes["cleaned_file"] == {"old": None, "new": "uploads/sheet1_clean.png"}
    assert changes["page_count"] == {"old": 1, "new": 2}


def test_cell_create_and_update_write_audit_logs(session: Session) -> None:
    job = Job(template_name="qc_form", source_file="uploads/qc.pdf", page_count=3)
    session.add(job)
    session.commit()

    cell = Cell(
        job_id=job.id,
        page=1,
        row_index=2,
        col_index=4,
        value="12.3",
        raw_text="12,3",
        confidence=0.61,
        status=CellStatus.LOW_CONFIDENCE,
    )
    session.add(cell)
    session.commit()
    session.refresh(cell)

    assert uuid.UUID(cell.id)
    assert cell.reviewed is False
    assert cell.reviewed_by is None
    assert cell.reviewed_at is None
    assert cell.status == CellStatus.LOW_CONFIDENCE

    review_time = datetime.now(timezone.utc)
    cell.second_pass_value = "12.5"
    cell.confirmed_value = "12.5"
    cell.status = CellStatus.OK
    cell.reviewed = True
    cell.reviewed_by = "alice"
    cell.reviewed_at = review_time
    session.add(cell)
    session.commit()

    cell_logs = session.exec(
        select(AuditLog)
        .where(AuditLog.cell_id == cell.id)
        .order_by(AuditLog.created_at.asc())
    ).all()
    assert len(cell_logs) == 2
    assert cell_logs[0].action == "cell_created"
    assert json.loads(cell_logs[0].detail)["status"] == "low_confidence"
    assert cell_logs[1].action == "cell_updated"
    changes = json.loads(cell_logs[1].detail)["changes"]
    assert changes["status"] == {"old": "low_confidence", "new": "ok"}
    assert changes["confirmed_value"] == {"old": None, "new": "12.5"}
    assert changes["reviewed"] == {"old": False, "new": True}
    assert changes["reviewed_by"] == {"old": None, "new": "alice"}


def test_all_enum_values_persist(session: Session) -> None:
    for status in JobStatus:
        job = Job(template_name="enum_check", source_file=f"{status.value}.png", status=status)
        session.add(job)
    session.commit()
    stored_job_statuses = {job.status for job in session.exec(select(Job)).all()}
    assert stored_job_statuses == set(JobStatus)

    sample_job = session.exec(select(Job)).first()
    assert sample_job is not None
    for idx, cstatus in enumerate(CellStatus):
        session.add(Cell(job_id=sample_job.id, page=1, row_index=idx, col_index=0, status=cstatus))
    session.commit()
    stored_cell_statuses = {cell.status for cell in session.exec(select(Cell)).all()}
    assert stored_cell_statuses == set(CellStatus)


def test_cell_requires_valid_job_foreign_key(session: Session) -> None:
    orphan = Cell(job_id="00000000-0000-0000-0000-000000000000", page=1, row_index=0, col_index=0)
    session.add(orphan)
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
    assert session.exec(select(AuditLog)).all() == []


def test_rollback_reverts_audit_log_atomically(session: Session) -> None:
    job = Job(template_name="rollback_test", source_file="uploads/r.png")
    session.add(job)
    session.flush()
    assert len(session.exec(select(AuditLog).where(AuditLog.job_id == job.id)).all()) == 1

    session.rollback()
    assert session.exec(select(Job)).all() == []
    assert session.exec(select(AuditLog)).all() == []
