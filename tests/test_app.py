"""Smoke and contract tests for the inspection-to-excel web app."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from app.config import Settings
from app.database import get_engine
from app.main import create_app
from app.models import Cell, CellStatus, Job
from app.pipeline import excel_writer, gemini_reader, second_pass, validator
from app.services.gemini_client import GeminiClient, GeminiNotConfiguredError
from app.services.google_sheets import GoogleSheetsService


def _encode_png_bytes(width: int = 400, height: int = 300) -> bytes:
    img = np.full((height, width, 3), 240, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (width - 40, height - 40), (20, 20, 20), 2)
    cv2.line(img, (40, 120), (width - 40, 120), (30, 30, 30), 2)
    cv2.putText(img, "TEST LOG", (80, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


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
        max_upload_size_mb=15,
    )
    app = create_app(settings)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client, settings


def test_pages_and_health(client) -> None:
    test_client, _ = client
    index_res = test_client.get("/")
    assert index_res.status_code == 200
    assert "text/html" in index_res.headers["content-type"]
    assert "inspection-to-excel" in index_res.text
    assert "rules_file" in index_res.text
    assert "drop-zone" in index_res.text

    review_res = test_client.get("/review")
    assert review_res.status_code == 200
    assert "text/html" in review_res.headers["content-type"]

    health_res = test_client.get("/api/health")
    assert health_res.status_code == 200
    payload = health_res.json()
    assert payload["status"] == "ok"
    assert payload["gemini_model"] == "gemini-2.5-flash-lite"
    assert payload["gemini_configured"] is False
    assert payload["google_sheets_configured"] is False
    assert "x-request-id" in health_res.headers


def test_upload_triggers_preprocess_and_transitions_status(client) -> None:
    test_client, settings = client
    rules_payload = json.dumps({"sheet_type": "daily_check", "fields": []}).encode("utf-8")

    upload_res = test_client.post(
        "/api/upload",
        files={
            "file": ("sheet_01.png", _encode_png_bytes(), "image/png"),
            "rules_file": ("daily_rules.json", rules_payload, "application/json"),
        },
        data={"template_name": "daily_check"},
    )
    assert upload_res.status_code == 201
    body = upload_res.json()
    job_id = body["job_id"]
    assert body["job"]["id"] == job_id
    assert body["job"]["template_name"] == "daily_check"
    assert body["job"]["status"] == "uploaded"

    # Rules file saved cleanly under uploads/rules/<job_id>.json
    assert (settings.upload_dir / "rules" / f"{job_id}.json").is_file()

    # TestClient runs FastAPI BackgroundTasks before returning:
    # Stage 1 (preprocess) should have created page_1.png and updated Job.
    # Stage 2 (gemini_reader stub) raises NotImplementedError -> Job.status=failed.
    cleaned_page = settings.upload_dir / "cleaned" / job_id / "page_1.png"
    assert cleaned_page.is_file()

    detail_res = test_client.get(f"/api/jobs/{job_id}")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["cleaned_file"] == str(cleaned_page)
    assert detail["page_count"] == 1
    assert detail["status"] == "failed"
    assert "gemini_reader" in (detail["error"] or "")

    list_res = test_client.get("/api/jobs")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1

    # Verify review round-trip and AuditLog status transitions
    with Session(get_engine()) as session:
        cell = Cell(
            job_id=job_id,
            page=1,
            row_index=1,
            col_index=2,
            value="24.?",
            raw_text="24.?",
            confidence=0.52,
            status=CellStatus.LOW_CONFIDENCE,
        )
        session.add(cell)
        session.commit()
        session.refresh(cell)
        cell_id = cell.id

    review_get = test_client.get(f"/api/jobs/{job_id}/review?flagged_only=true")
    assert review_get.status_code == 200
    assert review_get.json()["flagged_count"] == 1

    review_post = test_client.post(
        f"/api/jobs/{job_id}/review",
        json={
            "reviewer": "alice",
            "mark_completed": True,
            "updates": [{"cell_id": cell_id, "confirmed_value": "24.5"}],
        },
    )
    assert review_post.status_code == 200
    review_data = review_post.json()
    assert review_data["flagged_count"] == 0
    assert review_data["job"]["status"] == "completed"
    assert review_data["cells"][0]["confirmed_value"] == "24.5"
    assert review_data["cells"][0]["reviewed"] is True
    assert review_data["cells"][0]["reviewed_by"] == "alice"

    status_transitions = []
    for entry in reversed(review_data["audit_logs"]):
        if entry["action"] == "job_created":
            status_transitions.append("uploaded")
        elif entry["action"] == "job_updated":
            changes = json.loads(entry["detail"]).get("changes", {})
            if "status" in changes:
                status_transitions.append(changes["status"]["new"])
    assert status_transitions == ["uploaded", "processing", "failed", "completed"]


def test_upload_validation_and_json_errors(client) -> None:
    test_client, _ = client

    missing_job = test_client.get("/api/jobs/nonexistent-id")
    assert missing_job.status_code == 404
    body = missing_job.json()
    assert body["error"] == "HTTP Error"
    assert body["status_code"] == 404
    assert "Traceback" not in missing_job.text

    bad_ext = test_client.post(
        "/api/upload",
        files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    tiff_disallowed = test_client.post(
        "/api/upload",
        files={"file": ("scan.tiff", b"II*\x00", "image/tiff")},
    )
    assert tiff_disallowed.status_code == 400

    empty_file = test_client.post(
        "/api/upload",
        files={"file": ("blank.png", b"", "image/png")},
    )
    assert empty_file.status_code == 400

    bad_rules = test_client.post(
        "/api/upload",
        files={
            "file": ("sheet.png", _encode_png_bytes(100, 100), "image/png"),
            "rules_file": ("rules.json", b"{not valid json", "application/json"),
        },
    )
    assert bad_rules.status_code == 400

    oversized = test_client.post(
        "/api/upload",
        files={"file": ("huge.png", b"x" * (15 * 1024 * 1024 + 1), "image/png")},
    )
    assert oversized.status_code == 413

    export_missing = test_client.get("/api/jobs/nonexistent-id/export.xlsx")
    assert export_missing.status_code == 404

    sheets_missing = test_client.get("/api/jobs/nonexistent-id/sheets")
    assert sheets_missing.status_code == 404

    bad_payload = test_client.post("/api/jobs/nonexistent-id/review", json={"updates": "not-a-list"})
    assert bad_payload.status_code == 422
    assert bad_payload.json()["error"] == "Validation Error"


def test_export_and_sheets_on_existing_job(client) -> None:
    test_client, _ = client
    with Session(get_engine()) as session:
        job = Job(template_name="scan_form", source_file="unused.pdf")
        session.add(job)
        session.commit()
        session.refresh(job)
        job_id = job.id

    export_res = test_client.get(f"/api/jobs/{job_id}/export.xlsx")
    assert export_res.status_code == 404
    assert "not been generated yet" in export_res.json()["detail"]

    sheets_res = test_client.get(f"/api/jobs/{job_id}/sheets")
    assert sheets_res.status_code == 200
    assert sheets_res.json()["implemented"] is False


def test_unhandled_exception_hides_traceback(client) -> None:
    test_client, _ = client

    @test_client.app.get("/api/_boom")
    def _boom() -> None:
        raise RuntimeError("sensitive internal detail")

    res = test_client.get("/api/_boom")
    assert res.status_code == 500
    body = res.json()
    assert body["error"] == "Internal Server Error"
    assert "sensitive internal detail" not in res.text
    assert "Traceback" not in res.text
    assert body["request_id"]


def test_ai_pipeline_and_service_stubs(tmp_path: Path) -> None:
    gemini = GeminiClient(api_key="", model="gemini-2.5-flash-lite")
    assert not gemini.is_configured()
    with pytest.raises(GeminiNotConfiguredError):
        gemini.generate_content("hello")

    sheets = GoogleSheetsService()
    assert not sheets.is_configured()
    with pytest.raises(NotImplementedError):
        sheets.export_job(job_id=1, rows=[], spreadsheet_title="Test")

    with pytest.raises(NotImplementedError):
        gemini_reader.extract_inspection_data([], "default", {}, gemini, job_id=1)

    with pytest.raises(NotImplementedError):
        validator.validate_extracted_data([], {}, job_id=1)

    with pytest.raises(NotImplementedError):
        second_pass.run_second_pass([], [], {}, gemini, job_id=1)

    with pytest.raises(NotImplementedError):
        excel_writer.write_excel_report([], tmp_path / "out.xlsx", job_id=1)
