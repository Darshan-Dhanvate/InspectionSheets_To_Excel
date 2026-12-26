"""Stage 3: Rule-based validation.

Evaluates every extracted `Cell` for a `Job` against its template rules JSON:
    {
        "columns": [
            {"index": 2, "name": "thickness_mm", "min": 8.0, "max": 12.0, "required": true}
        ],
        "confidence_threshold": 0.85
    }

Marks each cell as one of:
- `empty`          — blank cell and not marked required
- `ok`             — passes column rules and meets confidence threshold
- `low_confidence` — non-empty, passes column rules, confidence < 0.85
- `rule_violation` — outside [min, max], non-numeric when min/max set, or missing when required

Writes a summary `AuditLog` entry with the counts for each status.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from sqlmodel import Session, select

from app.config import PROJECT_ROOT
from app.logging_config import get_stage_logger, log_pipeline_event
from app.models import AuditLog, Cell, CellStatus, Job, new_uuid, utc_now

STAGE = "validator"
logger = get_stage_logger(STAGE)

DEFAULT_CONFIDENCE_THRESHOLD = 0.85
DEFAULT_RULES_DIR = PROJECT_ROOT / "rules"
DEFAULT_UPLOAD_RULES_DIR = PROJECT_ROOT / "uploads" / "rules"


def load_rules_for_job(
    job: Job,
    *,
    rules: dict[str, Any] | None = None,
    rules_path: Path | None = None,
    rules_dir: Path | None = None,
    upload_rules_dir: Path | None = None,
) -> dict[str, Any]:
    """Load rules JSON for a job from explicit dict/path, uploaded override, or `rules/`."""
    if rules is not None:
        return rules

    base_rules_dir = rules_dir or DEFAULT_RULES_DIR
    base_upload_rules_dir = upload_rules_dir or DEFAULT_UPLOAD_RULES_DIR

    candidates: list[Path] = []
    if rules_path is not None:
        candidates.append(rules_path)
    candidates.append(base_upload_rules_dir / f"{job.id}.json")
    candidates.append(base_rules_dir / f"{job.template_name}.json")
    candidates.append(base_rules_dir / "default.json")

    for candidate in candidates:
        if candidate.is_file():
            try:
                parsed = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    return parsed
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning(
                    f"Failed to parse rules file {candidate}: {exc}",
                    extra={"stage": STAGE, "event": "rules_load_warning", "job_id": job.id},
                )
    return {}


def _index_column_rules(rules: dict[str, Any]) -> dict[int, dict[str, Any]]:
    indexed: dict[int, dict[str, Any]] = {}
    columns = rules.get("columns")
    if not isinstance(columns, list):
        return indexed
    for pos, col in enumerate(columns):
        if not isinstance(col, dict):
            continue
        raw_index = col.get("index", pos)
        try:
            col_index = int(raw_index)
        except (TypeError, ValueError):
            continue
        indexed[col_index] = col
    return indexed


def _parse_number(value: str) -> float | None:
    cleaned = value.strip().replace(",", "")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _evaluate_cell_status(
    cell: Cell,
    col_rule: dict[str, Any] | None,
    confidence_threshold: float,
) -> CellStatus:
    text = (cell.value or "").strip()
    is_empty = text == ""
    required = bool(col_rule.get("required")) if col_rule else False

    if is_empty:
        return CellStatus.RULE_VIOLATION if required else CellStatus.EMPTY

    if col_rule:
        min_val = col_rule.get("min")
        max_val = col_rule.get("max")
        if min_val is not None or max_val is not None:
            numeric = _parse_number(text)
            if numeric is None:
                return CellStatus.RULE_VIOLATION
            if min_val is not None and numeric < float(min_val):
                return CellStatus.RULE_VIOLATION
            if max_val is not None and numeric > float(max_val):
                return CellStatus.RULE_VIOLATION

    if cell.confidence is not None and cell.confidence < confidence_threshold:
        return CellStatus.LOW_CONFIDENCE

    return CellStatus.OK


def _run_validation(
    job: Job,
    session: Session,
    *,
    rules: dict[str, Any] | None = None,
    rules_path: Path | None = None,
    rules_dir: Path | None = None,
    upload_rules_dir: Path | None = None,
) -> dict[str, int]:
    start = time.monotonic()
    loaded_rules = load_rules_for_job(
        job,
        rules=rules,
        rules_path=rules_path,
        rules_dir=rules_dir,
        upload_rules_dir=upload_rules_dir,
    )
    col_rules = _index_column_rules(loaded_rules)

    threshold_raw = loaded_rules.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
    try:
        threshold = float(threshold_raw)
    except (TypeError, ValueError):
        threshold = DEFAULT_CONFIDENCE_THRESHOLD

    cells = session.exec(
        select(Cell)
        .where(Cell.job_id == job.id)
        .order_by(Cell.page.asc(), Cell.row_index.asc(), Cell.col_index.asc())
    ).all()

    counts: dict[str, int] = {
        CellStatus.OK.value: 0,
        CellStatus.EMPTY.value: 0,
        CellStatus.LOW_CONFIDENCE.value: 0,
        CellStatus.RULE_VIOLATION.value: 0,
    }

    for cell in cells:
        col_rule = col_rules.get(cell.col_index)
        new_status = _evaluate_cell_status(cell, col_rule, threshold)
        counts[new_status.value] += 1
        if cell.status != new_status:
            cell.status = new_status
            session.add(cell)

    summary_log = AuditLog(
        id=new_uuid(),
        job_id=job.id,
        cell_id=None,
        action="validation_completed",
        detail=json.dumps(
            {
                "counts": counts,
                "total": len(cells),
                "confidence_threshold": threshold,
                "rule_columns": sorted(col_rules.keys()),
            },
            sort_keys=True,
        ),
        created_at=utc_now(),
    )
    session.add(summary_log)
    session.commit()

    duration_ms = (time.monotonic() - start) * 1000
    log_pipeline_event(
        logger,
        STAGE,
        "completed",
        job_id=job.id,
        duration_ms=duration_ms,
        total_cells=len(cells),
        counts=counts,
    )
    return counts


def validate(
    job: Job,
    *,
    rules: dict[str, Any] | None = None,
    rules_path: Path | None = None,
    rules_dir: Path | None = None,
    upload_rules_dir: Path | None = None,
    session: Session | None = None,
) -> dict[str, int]:
    """Validate all extracted `Cell` rows for `job` against its template rules JSON.

    Updates cell statuses in the database and writes a summary `AuditLog` row.
    """
    if session is not None:
        return _run_validation(
            job,
            session,
            rules=rules,
            rules_path=rules_path,
            rules_dir=rules_dir,
            upload_rules_dir=upload_rules_dir,
        )

    from app.database import get_engine

    with Session(get_engine()) as db:
        loaded_job = db.get(Job, job.id)
        if loaded_job is None:
            raise ValueError(f"Job {job.id} not found.")
        return _run_validation(
            loaded_job,
            db,
            rules=rules,
            rules_path=rules_path,
            rules_dir=rules_dir,
            upload_rules_dir=upload_rules_dir,
        )


def validate_extracted_data(
    extracted_fields: list[Cell],
    rules: dict[str, Any],
    *,
    job: Job | None = None,
    session: Session | None = None,
    job_id: int | str | None = None,
) -> tuple[list[Cell], list[Cell]]:
    """Pipeline wrapper calling `validate(job)` and returning `(all_cells, flagged_cells)`."""
    if job is not None:
        target_job = job
    elif job_id is not None:
        from app.database import get_engine

        with Session(get_engine()) as db:
            found = db.get(Job, str(job_id))
            if found is None:
                raise ValueError(f"Job {job_id} not found.")
            validate(found, rules=rules, session=db)
            all_cells = db.exec(select(Cell).where(Cell.job_id == found.id)).all()
            flagged = [c for c in all_cells if c.status in {CellStatus.LOW_CONFIDENCE, CellStatus.RULE_VIOLATION}]
            return list(all_cells), flagged
    else:
        raise ValueError("Either 'job' or 'job_id' must be provided.")

    validate(target_job, rules=rules, session=session)
    if session is not None:
        all_cells = list(session.exec(select(Cell).where(Cell.job_id == target_job.id)).all())
    else:
        all_cells = list(extracted_fields)
    flagged = [c for c in all_cells if c.status in {CellStatus.LOW_CONFIDENCE, CellStatus.RULE_VIOLATION}]
    return all_cells, flagged
