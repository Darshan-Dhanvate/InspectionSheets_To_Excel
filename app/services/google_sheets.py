"""Optional Google Sheets export service (stub).

Uses `google-api-python-client` when credentials are configured via
`GOOGLE_SHEETS_CREDENTIALS_JSON`. Export logic will be implemented in a later phase.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.logging_config import log_pipeline_event

logger = logging.getLogger("inspection.services.google_sheets")


class GoogleSheetsService:
    """Stub wrapper for optional Google Sheets report exports."""

    def __init__(self, credentials_json_path: str = "") -> None:
        self.credentials_json_path = credentials_json_path.strip()

    def is_configured(self) -> bool:
        """Return True if a credentials path or JSON string is configured."""
        return bool(self.credentials_json_path)

    def export_job(
        self,
        *,
        job_id: int,
        rows: list[dict[str, Any]],
        spreadsheet_title: str,
        xlsx_fallback_path: Path | None = None,
    ) -> str:
        """Export validated inspection rows to a Google Sheet.

        Args:
            job_id: Database ID of the inspection job.
            rows: Normalized inspection rows to write.
            spreadsheet_title: Title for the target or newly created spreadsheet.
            xlsx_fallback_path: Optional path to the generated Excel workbook.

        Returns:
            URL of the created or updated Google Sheet.

        Raises:
            NotImplementedError: Always raised until Google Sheets integration is implemented.
        """
        log_pipeline_event(
            logger,
            "google_sheets",
            "stub_invoked",
            job_id=job_id,
            configured=self.is_configured(),
            row_count=len(rows),
            spreadsheet_title=spreadsheet_title,
        )
        raise NotImplementedError(
            "Google Sheets export is not implemented yet. Use Excel export once the pipeline is built."
        )
