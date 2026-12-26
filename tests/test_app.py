"""Smoke and contract tests for the inspection-to-excel web scaffold."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from app.config import Settings
from app.database import get_engine
from app.main import create_app
from app.models import ExtractedField, FieldStatus, InspectionJob
from app.pipeline import excel_writer, gemini_reader, preprocess, second_pass, validator
from app.services.gemini_client import GeminiClient, GeminiNotConfiguredError
from app.services.google_sheets import GoogleSheetsService


@pytest.fixture()
def client(tmp_path: Path):
    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        upload_dir=tmp_path / "uploads",
        output_dir=tmp_path / "output",
        rules_dir=tmp_path / "rules",
        templates_dir=tmp_path / "templates",
        log_dir=tmp_path / "logs",
        gemini_api_key="",
        google_sheets_credentials_json="",
    )
    app = create_app(settings)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_pages_and_health(client: TestClient) -> None:
    index_res = client.get("/")
    assert index_res.status_code == 200
    assert "text/html" in index_res.headers["content-type"]
    assert "inspection-to-excel" in index_res.text

    review_res = client.get("/review")
    assert review_res.status_code == 200
    assert "text/html" in review_res.headers["content-type"]

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    payload = health_res.json()
    assert payload["status"] == "ok"
    assert payload["gemini_model"] == "gemini-2.5-flash-lite"
    assert payload["gemini_configured"] is False
    assert payload["google_sheets_configured"] is False
    assert "x-request-id" in health_res.headers


def test_upload_list_get_and_review_round_trip(client: TestClient) -> None:
    upload_res = client.post(
        "/api/upload",
        files={"file": ("sheet_01.png", b"\x89PNG\r\n\x1a\nfake", "image/png")},
        data={"sheet_type": "daily_check"},
    )
    assert upload_res.status_code == 201
    created = upload_res.json()["job"]
    job_id = created["id"]
    assert created["original_filename"] == "sheet_01.png"
    assert created["sheet_type"] == "daily_check"
    assert created["status"] == "pending"

    list_res = client.get("/api/jobs")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1

    detail_res = client.get(f"/api/jobs/{job_id}")
    assert detail_res.status_code == 200
    assert detail_res.json()["id"] == job_id

    # Seed one flagged field to verify review endpoint behavior.
    with Session(get_engine()) as session:
        field = ExtractedField(
            job_id=job_id,
            row_index=1,
            field_name="temperature_c",
            raw_value="24.?",
            confidence=0.52,
            status=FieldStatus.FLAGGED,
            validation_error="Non-numeric reading",
        )
        session.add(field)
        session.commit()
        session.refresh(field)
        field_id = field.id

    review_get = client.get(f"/api/jobs/{job_id}/review?flagged_only=true")
    assert review_get.status_code == 200
    assert review_get.json()["flagged_count"] == 1
    assert len(review_get.json()["fields"]) == 1

    review_post = client.post(
        f"/api/jobs/{job_id}/review",
        json={
            "reviewer": "alice",
            "mark_completed": True,
            "note": "Verified against original scan",
            "updates": [{"field_id": field_id, "corrected_value": "24.5", "approved": True}],
        },
    )
    assert review_post.status_code == 200
    review_data = review_post.json()
    assert review_data["flagged_count"] == 0
    assert review_data["job"]["status"] == "completed"
    assert review_data["fields"][0]["normalized_value"] == "24.5"
    assert review_data["fields"][0]["status"] == "overridden"
    assert len(review_data["reviews"]) == 1


def test_json_error_responses(client: TestClient) -> None:
    missing_job = client.get("/api/jobs/9999")
    assert missing_job.status_code == 404
    body = missing_job.json()
    assert body["error"] == "HTTP Error"
    assert body["status_code"] == 404
    assert "Traceback" not in missing_job.text

    bad_ext = client.post(
        "/api/upload",
        files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400
    assert bad_ext.json()["status_code"] == 400

    empty_file = client.post(
        "/api/upload",
        files={"file": ("blank.png", b"", "image/png")},
    )
    assert empty_file.status_code == 400

    export_missing = client.get("/api/jobs/9999/export.xlsx")
    assert export_missing.status_code == 404
    assert export_missing.json()["status_code"] == 404

    sheets_missing = client.get("/api/jobs/9999/sheets")
    assert sheets_missing.status_code == 404

    # Validation error returns structured JSON 422
    bad_id = client.get("/api/jobs/not-an-int")
    assert bad_id.status_code == 422
    assert bad_id.json()["error"] == "Validation Error"


def test_export_and_sheets_on_existing_job(client: TestClient) -> None:
    with Session(get_engine()) as session:
        job = InspectionJob(
            original_filename="scan.pdf",
            stored_path="unused.pdf",
            content_type="application/pdf",
            file_size_bytes=128,
        )
        session.add(job)
        session.commit()
        session.refresh(job)
        job_id = job.id

    export_res = client.get(f"/api/jobs/{job_id}/export.xlsx")
    assert export_res.status_code == 404
    assert "not been generated yet" in export_res.json()["detail"]

    sheets_res = client.get(f"/api/jobs/{job_id}/sheets")
    assert sheets_res.status_code == 200
    assert sheets_res.json()["implemented"] is False


def test_unhandled_exception_hides_traceback(client: TestClient) -> None:
    @client.app.get("/api/_boom")
    def _boom() -> None:
        raise RuntimeError("sensitive internal detail")

    res = client.get("/api/_boom")
    assert res.status_code == 500
    body = res.json()
    assert body["error"] == "Internal Server Error"
    assert "sensitive internal detail" not in res.text
    assert "Traceback" not in res.text
    assert body["request_id"]


def test_pipeline_and_service_stubs(tmp_path: Path) -> None:
    gemini = GeminiClient(api_key="", model="gemini-2.5-flash-lite")
    assert not gemini.is_configured()
    with pytest.raises(GeminiNotConfiguredError):
        gemini.generate_content("hello")

    sheets = GoogleSheetsService()
    assert not sheets.is_configured()
    with pytest.raises(NotImplementedError):
        sheets.export_job(job_id=1, rows=[], spreadsheet_title="Test")

    with pytest.raises(NotImplementedError):
        preprocess.preprocess_document(tmp_path / "in.pdf", tmp_path / "out", job_id=1)

    with pytest.raises(NotImplementedError):
        gemini_reader.extract_inspection_data([], "default", {}, gemini, job_id=1)

    with pytest.raises(NotImplementedError):
        validator.validate_extracted_data([], {}, job_id=1)

    with pytest.raises(NotImplementedError):
        second_pass.run_second_pass([], [], {}, gemini, job_id=1)

    with pytest.raises(NotImplementedError):
        excel_writer.write_excel_report([], tmp_path / "out.xlsx", job_id=1)
