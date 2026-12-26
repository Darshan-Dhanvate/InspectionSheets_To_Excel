"""Stage 2: Gemini multimodal extraction (stub).

Intended responsibilities:
- Load sheet-specific prompt/schema instructions from `rules/`.
- Call `GeminiClient.generate_content()` with preprocessed page images.
- Parse structured inspection fields and confidence metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.logging_config import get_stage_logger, log_pipeline_event
from app.services.gemini_client import GeminiClient

STAGE = "gemini_reader"
logger = get_stage_logger(STAGE)


def extract_inspection_data(
    image_paths: list[Path],
    sheet_type: str,
    rules: dict[str, Any],
    gemini_client: GeminiClient,
    *,
    job_id: int | str | None = None,
) -> list[dict[str, Any]]:
    """Extract structured inspection fields from page images via Gemini.

    Args:
        image_paths: Ordered paths to preprocessed inspection sheet page images.
        sheet_type: Identifier selecting prompt/schema configuration in `rules/`.
        rules: Loaded JSON rule definition for the given `sheet_type`.
        gemini_client: Shared `GeminiClient` wrapper handling retries and rate limits.
        job_id: Optional job ID for structured logging.

    Returns:
        List of extracted field dictionaries including raw value, page, and confidence.

    Raises:
        NotImplementedError: Pipeline logic is intentionally deferred.
    """
    log_pipeline_event(
        logger,
        STAGE,
        "stub_invoked",
        job_id=job_id,
        sheet_type=sheet_type,
        page_count=len(image_paths),
        model=gemini_client.model,
        rule_keys=sorted(rules.keys()),
    )
    raise NotImplementedError("Pipeline stage 'gemini_reader' is not implemented yet.")
