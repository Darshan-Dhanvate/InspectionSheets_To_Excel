"""Stage 5: Excel workbook generation (stub).

Intended responsibilities:
- Generate formatted `.xlsx` reports using `openpyxl`.
- Highlight overridden, flagged, or low-confidence cells and include summary metadata.
- Save workbooks under `output/` and return the resulting path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.logging_config import get_stage_logger, log_pipeline_event

STAGE = "excel_writer"
logger = get_stage_logger(STAGE)


def write_excel_report(
    fields: list[dict[str, Any]],
    output_path: Path,
    *,
    job_id: int | str | None = None,
    sheet_type: str = "default",
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write validated and reviewed inspection data to an Excel workbook.

    Args:
        fields: Finalized inspection field records for the job.
        output_path: Target `.xlsx` file path inside the configured output directory.
        job_id: Optional job ID for structured logging.
        sheet_type: Sheet type identifier used to select formatting/columns.
        metadata: Optional report metadata (source filename, reviewer, timestamps).

    Returns:
        Path to the generated `.xlsx` workbook.

    Raises:
        NotImplementedError: Pipeline logic is intentionally deferred.
    """
    log_pipeline_event(
        logger,
        STAGE,
        "stub_invoked",
        job_id=job_id,
        sheet_type=sheet_type,
        field_count=len(fields),
        output_path=str(output_path),
        has_metadata=bool(metadata),
    )
    raise NotImplementedError("Pipeline stage 'excel_writer' is not implemented yet.")
