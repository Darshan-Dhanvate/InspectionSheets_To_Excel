"""Optional Google Sheets export service using `google-api-python-client`.

Reads service account credentials from `GOOGLE_SHEETS_CREDENTIALS_JSON` (either a
path to a JSON key file or the raw JSON key string). If not configured, raises
`GoogleSheetsNotConfiguredError`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from app.logging_config import log_pipeline_event

logger = logging.getLogger("inspection.services.google_sheets")

_SHEETS_SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]


class GoogleSheetsError(RuntimeError):
    """Raised when Google Sheets export fails."""


class GoogleSheetsNotConfiguredError(GoogleSheetsError):
    """Raised when `GOOGLE_SHEETS_CREDENTIALS_JSON` is not configured."""


class GoogleSheetsService:
    """Wrapper for optional Google Sheets report exports."""

    def __init__(self, credentials_json: str = "") -> None:
        self.credentials_json = credentials_json.strip()

    def is_configured(self) -> bool:
        """Return True if a credentials file path or JSON string is configured."""
        return bool(self.credentials_json)

    def _build_credentials(self):
        if not self.is_configured():
            raise GoogleSheetsNotConfiguredError(
                "GOOGLE_SHEETS_CREDENTIALS_JSON is not set. Add a service account JSON path "
                "or JSON content to your .env file (see README.md for setup instructions)."
            )
        from google.oauth2 import service_account

        cred_path = Path(self.credentials_json)
        if cred_path.is_file():
            return service_account.Credentials.from_service_account_file(
                str(cred_path),
                scopes=_SHEETS_SCOPES,
            )
        try:
            info = json.loads(self.credentials_json)
        except json.JSONDecodeError as exc:
            raise GoogleSheetsError(
                "GOOGLE_SHEETS_CREDENTIALS_JSON is neither an existing file path nor valid JSON."
            ) from exc
        if not isinstance(info, dict):
            raise GoogleSheetsError("GOOGLE_SHEETS_CREDENTIALS_JSON must contain a JSON object.")
        return service_account.Credentials.from_service_account_info(info, scopes=_SHEETS_SCOPES)

    def export_sheets_data(
        self,
        *,
        job_id: str,
        title: str,
        tabs: dict[str, list[list[Any]]],
    ) -> str:
        """Create a Google Sheet with the provided tabs and return its URL."""
        credentials = self._build_credentials()
        from googleapiclient.discovery import build

        service = build("sheets", "v4", credentials=credentials, cache_discovery=False)
        body = {
            "properties": {"title": title},
            "sheets": [{"properties": {"title": tab_name[:100]}} for tab_name in tabs.keys()],
        }
        try:
            created = service.spreadsheets().create(
                body=body,
                fields="spreadsheetId,spreadsheetUrl",
            ).execute()
            spreadsheet_id = created["spreadsheetId"]
            spreadsheet_url = created["spreadsheetUrl"]

            value_data = [
                {"range": f"'{tab_name[:100]}'!A1", "values": rows}
                for tab_name, rows in tabs.items()
                if rows
            ]
            if value_data:
                service.spreadsheets().values().batchUpdate(
                    spreadsheetId=spreadsheet_id,
                    body={"valueInputOption": "USER_ENTERED", "data": value_data},
                ).execute()
        except Exception as exc:
            log_pipeline_event(
                logger,
                "google_sheets",
                "export_failed",
                job_id=job_id,
                level=logging.ERROR,
                error=str(exc),
            )
            raise GoogleSheetsError(f"Failed to export job {job_id} to Google Sheets: {exc}") from exc

        log_pipeline_event(
            logger,
            "google_sheets",
            "export_succeeded",
            job_id=job_id,
            spreadsheet_url=spreadsheet_url,
            tab_count=len(tabs),
        )
        return spreadsheet_url

    def export_job(
        self,
        *,
        job_id: int | str,
        rows: list[dict[str, Any]],
        spreadsheet_title: str,
        xlsx_fallback_path: Path | None = None,
    ) -> str:
        """Convenience wrapper exporting a flat list of rows to a single-tab sheet."""
        if not rows:
            tabs = {"Sheet1": []}
        else:
            headers = list(rows[0].keys())
            tabs = {
                "Sheet1": [headers] + [[row.get(h, "") for h in headers] for row in rows]
            }
        return self.export_sheets_data(
            job_id=str(job_id),
            title=spreadsheet_title,
            tabs=tabs,
        )
