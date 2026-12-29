"""Stage 3: Rule-based + sheet-aware validation.

Evaluates every extracted `Cell` for a `Job` against:
1. Explicit template rules JSON:
       {"columns": [{"index": 2, "name": "thickness_mm", "min": 8.0, "max": 12.0, "required": true}]}
2. Sheet's own printed Upper / Lower specification columns (auto-detected from
   per-page `page_N.meta.json` headers when present) — so out-of-spec values like
   `21.85` in a `21.70–21.80` row are flagged even without an uploaded rules file.
3. Row-wise numeric outlier detection (flags extreme outliers in multi-sample rows
   as `low_confidence` so `second_pass` and human review inspect them).
4. Constant-confidence detection (logs a warning if >= 90% of non-empty cells share
   an identical confidence value, indicating uncalibrated model output).

Writes a summary `AuditLog` entry with the counts for each status.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from sqlmodel import Session, select

from app.config import PROJECT_ROOT
from app.logging_config import get_stage_logger, log_pipeline_event
from app.models import AuditLog, Cell, CellStatus, Job, new_uuid, utc_now
from app.pipeline.gemini_reader import is_header_date_cell, load_page_metadata
from app.pipeline.grid_utils import (
    build_merged_cell_spans,
    detect_spec_columns as _detect_spec_columns,
    find_blank_ink_cells,
)

STAGE = "validator"
logger = get_stage_logger(STAGE)

DEFAULT_CONFIDENCE_THRESHOLD = 0.85
DEFAULT_RULES_DIR = PROJECT_ROOT / "rules"
DEFAULT_UPLOAD_RULES_DIR = PROJECT_ROOT / "uploads" / "rules"

_MAX_SPEC_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*max", re.IGNORECASE)
_MIN_SPEC_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*min", re.IGNORECASE)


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


def _parse_number(value: str | None) -> float | None:
    if value is None:
        return None
    cleaned = value.strip().replace(",", "")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _extract_row_spec_bounds(
    row_by_col: dict[int, Cell],
    upper_col: int | None,
    lower_col: int | None,
) -> tuple[float | None, float | None]:
    upper_val: float | None = None
    lower_val: float | None = None

    if upper_col is not None and upper_col in row_by_col:
        raw_upper = (row_by_col[upper_col].value or "").strip()
        upper_val = _parse_number(raw_upper)
        if upper_val is None:
            m_max = _MAX_SPEC_RE.search(raw_upper)
            if m_max:
                upper_val = float(m_max.group(1))
            m_min = _MIN_SPEC_RE.search(raw_upper)
            if m_min:
                lower_val = float(m_min.group(1))

    if lower_col is not None and lower_col in row_by_col:
        raw_lower = (row_by_col[lower_col].value or "").strip()
        parsed_lower = _parse_number(raw_lower)
        if parsed_lower is not None:
            lower_val = parsed_lower

    return lower_val, upper_val


def _find_row_outliers(
    row_by_col: dict[int, Cell],
    sample_cols: set[int],
) -> set[str]:
    """Return cell IDs of extreme numeric outliers in a row with >= 5 numeric samples."""
    numeric_cells: list[tuple[str, float]] = []
    for col_idx in sorted(sample_cols):
        cell = row_by_col.get(col_idx)
        if cell is None:
            continue
        num = _parse_number(cell.value)
        if num is not None:
            numeric_cells.append((cell.id, num))

    if len(numeric_cells) < 5:
        return set()

    values = sorted(v for _, v in numeric_cells)
    mid = len(values) // 2
    median = values[mid] if len(values) % 2 == 1 else (values[mid - 1] + values[mid]) / 2.0
    abs_devs = sorted(abs(v - median) for v in values)
    mad = abs_devs[mid] if len(abs_devs) % 2 == 1 else (abs_devs[mid - 1] + abs_devs[mid]) / 2.0
    # Use a minimum scale floor so tight clusters still catch large misreads (e.g. 58.04 vs 59.00).
    scale = max(mad, 0.05)

    flagged: set[str] = set()
    for cell_id, value in numeric_cells:
        if abs(value - median) > 6.0 * scale:
            flagged.add(cell_id)
    return flagged


def _is_sequence_column(label: str) -> bool:
    norm = re.sub(r"[\s._-]+", " ", (label or "").strip().lower())
    return norm in {"item", "item no", "b no", "bubble", "bubble no", "sr no", "sl no", "sno", "no"}


def _find_sequence_anomalies(
    rows_map: dict[int, dict[int, Cell]],
    headers: list[str],
) -> set[str]:
    """Flag out-of-order entries in mostly-ascending ID columns (e.g. B no: 96 -> 57 -> 99)."""
    flagged: set[str] = set()
    if not rows_map or not headers:
        return flagged

    sorted_rows = sorted(rows_map.keys())
    for col_idx, header in enumerate(headers):
        if not _is_sequence_column(header):
            continue
        series: list[tuple[str, float]] = []
        for r_idx in sorted_rows:
            cell = rows_map[r_idx].get(col_idx)
            if cell is None:
                continue
            num = _parse_number(cell.value)
            if num is not None:
                series.append((cell.id, num))
        if len(series) < 4:
            continue

        inc_pairs = sum(1 for i in range(len(series) - 1) if series[i + 1][1] > series[i][1])
        if inc_pairs / (len(series) - 1) < 0.75:
            continue

        for i, (cell_id, val) in enumerate(series):
            prev_val = series[i - 1][1] if i > 0 else None
            next_val = series[i + 1][1] if i + 1 < len(series) else None
            if prev_val is not None and next_val is not None:
                # Only flag clear local anomalies where neighbors themselves are ascending.
                if prev_val < next_val and not (prev_val < val < next_val):
                    flagged.add(cell_id)
            elif prev_val is not None and val <= prev_val:
                flagged.add(cell_id)
            elif next_val is not None and val >= next_val:
                flagged.add(cell_id)

    return flagged


def _value_within_numeric_bounds(
    value: str | None,
    min_val: float | None,
    max_val: float | None,
) -> bool:
    """Return True if `value` satisfies numeric `[min_val, max_val]` bounds (or no bounds set)."""
    if min_val is None and max_val is None:
        return True
    numeric = _parse_number(value)
    if numeric is None:
        return False
    if min_val is not None and numeric < float(min_val):
        return False
    if max_val is not None and numeric > float(max_val):
        return False
    return True


def compute_row_spec_bounds_map(
    job: Job,
    cells: list[Cell],
    *,
    loaded_rules: dict[str, Any] | None = None,
) -> dict[str, tuple[float | None, float | None]]:
    """Map each sample `cell.id` to its sheet-printed `(lower, upper)` bounds when present."""
    by_page_row: dict[int, dict[int, dict[int, Cell]]] = {}
    for cell in cells:
        if cell.row_index < 0:
            continue
        by_page_row.setdefault(cell.page, {}).setdefault(cell.row_index, {})[cell.col_index] = cell

    fallback_headers: list[str] = []
    if isinstance(loaded_rules, dict):
        if isinstance(loaded_rules.get("column_headers"), list):
            fallback_headers = [str(h).strip() for h in loaded_rules["column_headers"]]
        elif isinstance(loaded_rules.get("headers"), list):
            fallback_headers = [str(h).strip() for h in loaded_rules["headers"]]

    bounds_map: dict[str, tuple[float | None, float | None]] = {}
    for page_num, rows_map in by_page_row.items():
        headers = _load_page_headers(job, page_num, fallback_headers)
        upper_col, lower_col, sample_cols = _detect_spec_columns(headers)
        if not sample_cols:
            continue
        for row_by_col in rows_map.values():
            low, high = _extract_row_spec_bounds(row_by_col, upper_col, lower_col)
            if low is None and high is None:
                continue
            for col_idx in sample_cols:
                cell = row_by_col.get(col_idx)
                if cell is not None:
                    bounds_map[cell.id] = (low, high)
    return bounds_map


def is_value_within_limits(
    cell: Cell,
    value: str | None,
    *,
    col_rule: dict[str, Any] | None = None,
    row_bounds: tuple[float | None, float | None] | None = None,
) -> bool:
    """Validate `value` against both explicit `col_rule` limits and printed `row_bounds`."""
    text = (value or "").strip()
    if col_rule:
        if not text:
            if col_rule.get("required"):
                return False
        else:
            min_raw = col_rule.get("min")
            max_raw = col_rule.get("max")
            min_val = float(min_raw) if min_raw is not None else None
            max_val = float(max_raw) if max_raw is not None else None
            if not _value_within_numeric_bounds(text, min_val, max_val):
                return False

    if row_bounds is not None and text:
        low, high = row_bounds
        if not _value_within_numeric_bounds(text, low, high):
            return False

    return True


def _load_page_headers(job: Job, page: int, fallback_headers: list[str]) -> list[str]:
    if job.cleaned_file:
        page_path = Path(job.cleaned_file).parent / f"page_{page}.png"
        meta = load_page_metadata(page_path)
        raw_headers = meta.get("headers")
        if isinstance(raw_headers, list) and any(str(h).strip() for h in raw_headers):
            return [str(h).strip() for h in raw_headers]
    return fallback_headers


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

    cells = list(
        session.exec(
            select(Cell)
            .where(Cell.job_id == job.id)
            .order_by(Cell.page.asc(), Cell.row_index.asc(), Cell.col_index.asc())
        ).all()
    )

    # Group cells by (page, row_index) for sheet-aware tolerance & outlier checks.
    by_page_row: dict[int, dict[int, dict[int, Cell]]] = {}
    for cell in cells:
        if cell.row_index < 0:
            continue
        by_page_row.setdefault(cell.page, {}).setdefault(cell.row_index, {})[cell.col_index] = cell

    fallback_headers: list[str] = []
    if isinstance(loaded_rules.get("column_headers"), list):
        fallback_headers = [str(h).strip() for h in loaded_rules["column_headers"]]
    elif isinstance(loaded_rules.get("headers"), list):
        fallback_headers = [str(h).strip() for h in loaded_rules["headers"]]

    spec_violation_ids: set[str] = set()
    outlier_ids: set[str] = set()
    sequence_anomaly_ids: set[str] = set()
    blank_ink_ids: set[str] = set()
    for page_num, rows_map in by_page_row.items():
        headers = _load_page_headers(job, page_num, fallback_headers)
        sequence_anomaly_ids.update(_find_sequence_anomalies(rows_map, headers))

        page_cells = [c for row in rows_map.values() for c in row.values()]
        if job.cleaned_file and page_cells:
            page_path = Path(job.cleaned_file).parent / f"page_{page_num}.png"
            if page_path.is_file():
                total_rows = max(c.row_index for c in page_cells) + 1
                total_cols = max(len(headers), max(c.col_index for c in page_cells) + 1)
                merged_spans = build_merged_cell_spans(
                    page_path,
                    headers=headers,
                    total_rows=total_rows,
                    total_cols=total_cols,
                )
                blank_ink_ids.update(
                    find_blank_ink_cells(
                        page_path,
                        total_rows=total_rows,
                        total_cols=total_cols,
                        cells=page_cells,
                        skip_spans=set(merged_spans.keys()),
                    )
                )

        upper_col, lower_col, sample_cols = _detect_spec_columns(headers)
        if not sample_cols:
            continue

        for row_by_col in rows_map.values():
            low, high = _extract_row_spec_bounds(row_by_col, upper_col, lower_col)
            if low is not None or high is not None:
                for col_idx in sample_cols:
                    cell = row_by_col.get(col_idx)
                    if cell is None:
                        continue
                    num = _parse_number(cell.value)
                    if num is None:
                        continue
                    if (low is not None and num < low) or (high is not None and num > high):
                        spec_violation_ids.add(cell.id)

            outlier_ids.update(_find_row_outliers(row_by_col, sample_cols))

    counts: dict[str, int] = {
        CellStatus.OK.value: 0,
        CellStatus.EMPTY.value: 0,
        CellStatus.LOW_CONFIDENCE.value: 0,
        CellStatus.RULE_VIOLATION.value: 0,
    }
    non_empty_confs: list[float] = []

    for cell in cells:
        if is_header_date_cell(cell):
            # Header Date must ALWAYS go to human review unless already reviewed.
            new_status = CellStatus.OK if cell.reviewed else CellStatus.LOW_CONFIDENCE
            counts[new_status.value] += 1
            if cell.status != new_status:
                cell.status = new_status
                session.add(cell)
            continue

        if cell.value is not None and cell.value.strip() and cell.confidence is not None:
            non_empty_confs.append(round(cell.confidence, 2))

        col_rule = col_rules.get(cell.col_index)
        new_status = _evaluate_cell_status(cell, col_rule, threshold)

        if cell.id in spec_violation_ids:
            new_status = CellStatus.RULE_VIOLATION
        elif new_status == CellStatus.OK and (
            cell.id in outlier_ids or cell.id in sequence_anomaly_ids or cell.id in blank_ink_ids
        ):
            new_status = CellStatus.LOW_CONFIDENCE

        counts[new_status.value] += 1
        if cell.status != new_status:
            cell.status = new_status
            session.add(cell)

    constant_confidence_warning = False
    if len(non_empty_confs) >= 10:
        _, top_freq = Counter(non_empty_confs).most_common(1)[0]
        if top_freq / len(non_empty_confs) >= 0.90:
            constant_confidence_warning = True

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
                "auto_spec_violations": len(spec_violation_ids),
                "outlier_flags": len(outlier_ids),
                "sequence_anomalies": len(sequence_anomaly_ids),
                "blank_ink_flags": len(blank_ink_ids),
                "constant_confidence_warning": constant_confidence_warning,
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
        auto_spec_violations=len(spec_violation_ids),
        outlier_flags=len(outlier_ids),
        blank_ink_flags=len(blank_ink_ids),
        constant_confidence_warning=constant_confidence_warning,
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
    """Validate all extracted `Cell` rows for `job` against rules and sheet specs."""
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
