"""Stage 3: Rule-based validation (stub).

Intended responsibilities:
- Validate extracted values against per-sheet-type `rules/*.json` definitions.
- Check data types, ranges, required fields, regex patterns, and cross-field rules.
- Mark fields as OK, FLAGGED, or LOW_CONFIDENCE for second-pass or human review.
"""

from __future__ import annotations

from typing import Any

from app.logging_config import get_stage_logger, log_pipeline_event

STAGE = "validator"
logger = get_stage_logger(STAGE)


def validate_extracted_data(
    extracted_fields: list[dict[str, Any]],
    rules: dict[str, Any],
    *,
    job_id: int | str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate extracted fields against sheet-specific rules.

    Args:
        extracted_fields: Raw extracted field dictionaries from `gemini_reader`.
        rules: Loaded JSON rule definition for the target sheet type.
        job_id: Optional job ID for structured logging.

    Returns:
        A tuple of `(validated_fields, flagged_fields)` where flagged items require
        second-pass verification or human review.

    Raises:
        NotImplementedError: Pipeline logic is intentionally deferred.
    """
    log_pipeline_event(
        logger,
        STAGE,
        "stub_invoked",
        job_id=job_id,
        field_count=len(extracted_fields),
        rule_keys=sorted(rules.keys()),
    )
    raise NotImplementedError("Pipeline stage 'validator' is not implemented yet.")
