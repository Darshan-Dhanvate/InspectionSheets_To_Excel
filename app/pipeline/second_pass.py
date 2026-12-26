"""Stage 4: Targeted second-pass verification (stub).

Intended responsibilities:
- Re-examine flagged or low-confidence regions (e.g., cropped cells/fields).
- Re-query Gemini with focused prompts through `GeminiClient`.
- Record second-pass candidates and escalate unresolved items for human review.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.logging_config import get_stage_logger, log_pipeline_event
from app.services.gemini_client import GeminiClient

STAGE = "second_pass"
logger = get_stage_logger(STAGE)


def run_second_pass(
    flagged_fields: list[dict[str, Any]],
    image_paths: list[Path],
    rules: dict[str, Any],
    gemini_client: GeminiClient,
    *,
    job_id: int | str | None = None,
) -> list[dict[str, Any]]:
    """Run targeted Gemini re-verification for flagged or low-confidence fields.

    Args:
        flagged_fields: Fields flagged by Stage 3 validation.
        image_paths: Preprocessed page images for cropping or focused re-reading.
        rules: Loaded JSON rule definition for the target sheet type.
        gemini_client: Shared `GeminiClient` wrapper handling retries and rate limits.
        job_id: Optional job ID for structured logging.

    Returns:
        Updated field dictionaries annotated with `second_pass_value` and status.

    Raises:
        NotImplementedError: Pipeline logic is intentionally deferred.
    """
    log_pipeline_event(
        logger,
        STAGE,
        "stub_invoked",
        job_id=job_id,
        flagged_count=len(flagged_fields),
        page_count=len(image_paths),
        model=gemini_client.model,
        rule_keys=sorted(rules.keys()),
    )
    raise NotImplementedError("Pipeline stage 'second_pass' is not implemented yet.")
