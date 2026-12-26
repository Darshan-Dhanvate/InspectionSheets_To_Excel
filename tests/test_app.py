"""Smoke and end-to-end tests for the inspection-to-excel web app."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from sqlmodel import Session

from app.config import Settings
from app.database import get_engine
from app.main import create_app
from app.models import Cell, CellStatus, Job
from app.services.gemini_client import GeminiClient, GeminiNotConfiguredError
from app.services.google_sheets import GoogleSheetsService


def _encode_png_bytes(width: int = 600, height: int = 450) -> bytes:
    img = np.full((height, width, 3), 240, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (width - 40, height - 40), (20, 20, 20), 2)
    for y in (140, 240, 340):
        cv2.line(img, (40, y), (width - 40, y), (30, 30, 30), 2)
    for x in (200, 380):
        cv2.line(img, (x, 40), (x, height - 40), (30, 30, 30), 2)
    cv2.putText(img, "10.2", (230, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 80), 2)
    cv2.putText(img, "7.4", (230, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 80), 2)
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
    assert "confirm-all-btn" in review_res.text
    assert "export-sheets-btn" in review_res.text

    health_res = test_client.get("/api/health")
    assert health_res.status_code == 200
    payload = health_res.json()
    assert payload["status"] == "ok"
    assert payload["gemini_model"] == "gemini-2.5-flash-lite"
    assert payload["gemini_configured"] is False
    assert payload["google_sheets_configured"] is False
    assert "x-request-id" in health_res.headers


def test_upload_triggers_preprocess_and_fails_without_api_key(client) -> None:
    test_client, settings = client
    rules_payload = json.dumps(
        {"columns": [{"index": 1, "name": "thickness_mm", "min": 8.0, "max": 12.0}]}
    ).encode()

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
    assert body["job"]["status"] == "uploaded"
    assert (settings.upload_dir / "rules" / f"{job_id}.json").is_file()

    cleaned_page = settings.upload_dir / "cleaned" / job_id / "page_1.png"
    assert cleaned_page.is_file()

    detail = test_client.get(f"/api/jobs/{job_id}").json()
    assert detail["cleaned_file"] == str(cleaned_page)
    assert detail["page_count"] == 1
    assert detail["status"] == "failed"
    assert "GEMINI_API_KEY" in (detail["error"] or "")


def test_end_to_end_pipeline_review_and_excel_download(client) -> None:
    test_client, settings = client
    mock_gemini = MagicMock(spec=GeminiClient)
    mock_gemini.model = "gemini-2.5-flash-lite"
    mock_gemini.generate_json.side_effect = [
        {
            "rows": [
                {
                    "row_index": 0,
                    "cells": [
                        {"col_index": 0, "value": "Sample A", "raw_text": "Sample A", "confidence": 0.99},
                        {"col_index": 1, "value": "10.2", "raw_text": "10.2", "confidence": 0.96},
                    ],
                },
                {
                    "row_index": 1,
                    "cells": [
                        {"col_index": 0, "value": "Sample B", "raw_text": "Sample B", "confidence": 0.99},
                        {"col_index": 1, "value": "7.4", "raw_text": "7.4", "confidence": 0.62},
                    ],
                },
            ]
        },
        {"value": "7.8", "raw_text": "7.8", "confidence": 0.71},
    ]

    from app.main import run_job_pipeline

    test_client.app.state.pipeline_runner = lambda job_id, rules_path=None: run_job_pipeline(
        job_id, rules_path, settings, mock_gemini
    )

    rules = json.dumps(
        {
            "columns": [
                {"index": 0, "name": "Item"},
                {"index": 1, "name": "thickness_mm", "min": 8.0, "max": 12.0, "required": True},
            ]
        }
    ).encode("utf-8")

    upload_res = test_client.post(
        "/api/upload",
        files={
            "file": ("real_sheet.png", _encode_png_bytes(), "image/png"),
            "rules_file": ("rules.json", rules, "application/json"),
        },
        data={"template_name": "thickness"},
    )
    assert upload_res.status_code == 201
    job_id = upload_res.json()["job_id"]

    # Pipeline finished at needs_review with 1 flagged cell and generated initial workbook
    detail = test_client.get(f"/api/jobs/{job_id}").json()
    assert detail["status"] == "needs_review"
    assert (settings.output_dir / f"{job_id}_thickness.xlsx").is_file()

    review_data = test_client.get(f"/api/jobs/{job_id}/review").json()
    assert review_data["flagged_count"] == 1
    flagged_cell = review_data["cells"][0]
    crop_res = test_client.get(flagged_cell["crop_url"])
    assert crop_res.status_code == 200
    assert "image/png" in crop_res.headers["content-type"]

    # Confirm the flagged cell -> status completed + Excel regenerated with confirmed value
    confirm_body = test_client.post(
        f"/api/reviews/{flagged_cell['id']}",
        json={"confirmed_value": "8.1", "reviewer": "alice"},
    ).json()
    assert confirm_body["job"]["status"] == "completed"
    assert confirm_body["excel_generated"] is True

    # Download Excel and inspect all sheets & values
    xlsx_res = test_client.get(f"/api/jobs/{job_id}/export.xlsx")
    assert xlsx_res.status_code == 200
    assert "spreadsheetml.sheet" in xlsx_res.headers["content-type"]
    wb = load_workbook(io.BytesIO(xlsx_res.content))
    assert wb.sheetnames == ["Page 1", "Flagged", "Audit"]
    ws1 = wb["Page 1"]
    assert ws1.cell(1, 1).value == "Item"
    assert ws1.cell(1, 2).value == "thickness_mm"
    assert ws1.cell(2, 2).value == "10.2"
    assert ws1.cell(3, 2).value == "8.1"  # confirmed value written!

    ws_flagged = wb["Flagged"]
    assert ws_flagged.cell(2, 3).value == "8.1"
    assert ws_flagged.cell(2, 5).value == "alice"

    ws_audit = wb["Audit"]
    audit_text = "\n".join(
        str(val) for row in ws_audit.iter_rows(values_only=True) for val in row if val is not None
    )
    assert job_id in audit_text
    assert "validation_completed" in audit_text
    wb.close()

    # POST /api/jobs/{id}/sheets returns 400 when unconfigured
    sheets_unconfigured = test_client.post(f"/api/jobs/{job_id}/sheets")
    assert sheets_unconfigured.status_code == 400
    assert "GOOGLE_SHEETS_CREDENTIALS_JSON" in sheets_unconfigured.json()["detail"]

    # When configured (mocked), POST /api/jobs/{id}/sheets returns the sheet URL
    mock_sheets = MagicMock(spec=GoogleSheetsService)
    mock_sheets.is_configured.return_value = True
    mock_sheets.export_sheets_data.return_value = "https://docs.google.com/spreadsheets/d/fake123/edit"
    test_client.app.state.google_sheets_service = mock_sheets

    sheets_ok = test_client.post(f"/api/jobs/{job_id}/sheets")
    assert sheets_ok.status_code == 200
    assert sheets_ok.json()["google_sheet_url"] == "https://docs.google.com/spreadsheets/d/fake123/edit"


def test_confirm_all_accepts_all_flagged_cells(client) -> None:
    test_client, _ = client
    with Session(get_engine()) as session:
        job = Job(template_name="clean_sheet", source_file="unused.png", status="needs_review")
        session.add(job)
        session.commit()
        session.refresh(job)
        job_id = job.id

        session.add_all(
            [
                Cell(
                    job_id=job_id,
                    page=1,
                    row_index=0,
                    col_index=0,
                    value="5.0",
                    second_pass_value="5.2",
                    confidence=0.70,
                    status=CellStatus.LOW_CONFIDENCE,
                ),
                Cell(
                    job_id=job_id,
                    page=1,
                    row_index=1,
                    col_index=0,
                    value="9.1",
                    confidence=0.65,
                    status=CellStatus.RULE_VIOLATION,
                ),
            ]
        )
        session.commit()

    res = test_client.post(f"/api/jobs/{job_id}/confirm-all", json={"reviewer": "bob"})
    assert res.status_code == 200
    body = res.json()
    assert body["flagged_count"] == 0
    assert body["reviewed_count"] == 2
    assert body["job"]["status"] == "completed"

    detail = test_client.get(f"/api/jobs/{job_id}").json()
    confirmed = {c["row_index"]: c["confirmed_value"] for c in detail["cells"]}
    assert confirmed[0] == "5.2"
    assert confirmed[1] == "9.1"


def test_upload_validation_and_json_errors(client) -> None:
    test_client, _ = client

    missing_job = test_client.get("/api/jobs/nonexistent-id")
    assert missing_job.status_code == 404
    body = missing_job.json()
    assert body["error"] == "HTTP Error"
    assert body["status_code"] == 404
    assert "Traceback" not in missing_job.text

    assert test_client.post(
        "/api/upload",
        files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
    ).status_code == 400
    assert test_client.post(
        "/api/upload",
        files={"file": ("scan.tiff", b"II*\x00", "image/tiff")},
    ).status_code == 400
    assert test_client.post(
        "/api/upload",
        files={"file": ("blank.png", b"", "image/png")},
    ).status_code == 400
    assert test_client.post(
        "/api/upload",
        files={
            "file": ("sheet.png", _encode_png_bytes(100, 100), "image/png"),
            "rules_file": ("rules.json", b"{not valid json", "application/json"),
        },
    ).status_code == 400
    assert test_client.post(
        "/api/upload",
        files={"file": ("huge.png", b"x" * (15 * 1024 * 1024 + 1), "image/png")},
    ).status_code == 413

    assert test_client.post("/api/reviews/missing-cell", json={"reviewer": "alice"}).status_code == 404
    assert test_client.get("/api/jobs/nonexistent-id/export.xlsx").status_code == 404
    assert test_client.get("/api/jobs/nonexistent-id/sheets").status_code == 404
    assert test_client.post("/api/jobs/nonexistent-id/sheets").status_code == 404

    bad_payload = test_client.post("/api/jobs/nonexistent-id/review", json={"updates": "not-a-list"})
    assert bad_payload.status_code == 422
    assert bad_payload.json()["error"] == "Validation Error"


def test_export_generates_xlsx_on_demand_and_sheets_status(client) -> None:
    test_client, _ = client
    with Session(get_engine()) as session:
        job = Job(template_name="scan_form", source_file="unused.pdf")
        session.add(job)
        session.commit()
        session.refresh(job)
        job_id = job.id

    export_res = test_client.get(f"/api/jobs/{job_id}/export.xlsx")
    assert export_res.status_code == 200
    wb = load_workbook(io.BytesIO(export_res.content))
    assert wb.sheetnames == ["Page 1", "Flagged", "Audit"]
    wb.close()

    sheets_res = test_client.get(f"/api/jobs/{job_id}/sheets")
    assert sheets_res.status_code == 200
    assert sheets_res.json()["implemented"] is True
    assert sheets_res.json()["configured"] is False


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


def test_unconfigured_clients() -> None:
    gemini = GeminiClient(api_key="", model="gemini-2.5-flash-lite")
    assert not gemini.is_configured()
    with pytest.raises(GeminiNotConfiguredError):
        gemini.generate_content("hello")

    sheets = GoogleSheetsService()
    assert not sheets.is_configured()
