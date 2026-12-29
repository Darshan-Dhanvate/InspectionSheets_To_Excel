"""Stage 4: Targeted second-pass verification for flagged cells.

For each cell with status `low_confidence` or `rule_violation`:
1. Detect the real table grid lines via OpenCV (micro-deskew + morphological line
   projection) to locate the exact pixel box for `(row_index, col_index)`, falling
   back to proportional grid math only when a page has no ruled grid lines.
2. Save the crop PNG under `uploads/crops/<job_id>/<cell_id>.png`.
3. Send ONLY that cropped image to Gemini asking to re-read that single cell.
4. Store `second_pass_value` (never overwriting `cell.value`), re-run limit checks
   (both `rules.json` and printed `Spec Upper`/`Spec Lower` bounds) on the second
   reading, and keep the cell flagged for human review whenever:
   - the first and second readings differ, OR
   - either reading violates limits, OR
   - the cell was flagged as `rule_violation`.
   Only `low_confidence` cells whose second reading matches the first AND satisfies
   limits are auto-marked `status=ok`.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

import cv2
from sqlmodel import Session, select

from app.config import PROJECT_ROOT
from app.logging_config import get_stage_logger, log_pipeline_event
from app.models import Cell, CellStatus, Job
from app.pipeline.gemini_reader import is_header_date_cell, load_page_metadata
from app.pipeline.grid_utils import (
    build_merged_cell_spans,
    detect_grid_bands as _detect_grid_bands,
    detect_spec_columns,
    load_image_unicode_safe as _load_image_unicode_safe,
    map_column_band as _map_column_band,
    save_png_unicode_safe as _save_png_unicode_safe,
    to_grayscale as _to_grayscale,
    values_match as _values_match,
    values_match_strict,
)
from app.pipeline.validator import (
    _index_column_rules,
    compute_row_spec_bounds_map,
    is_value_within_limits,
    load_rules_for_job,
)
from app.services.gemini_client import GeminiClient, GeminiError

STAGE = "second_pass"
logger = get_stage_logger(STAGE)

DEFAULT_CROPS_ROOT = PROJECT_ROOT / "uploads" / "crops"
HIGH_CONFIDENCE_AUTO_OK = 0.95
FLAGGED_STATUSES = {CellStatus.LOW_CONFIDENCE, CellStatus.RULE_VIOLATION}
_SYMBOLS_ALWAYS_RECHECK = ("+", "±", "°")
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

SINGLE_CELL_PROMPT = (
    "This cropped image shows a single cell from a scanned inspection sheet table "
    "(possibly handwritten). Re-read ONLY the value inside the center cell and return JSON: "
    '{"value": "...", "raw_text": "...", "confidence": <float 0.0-1.0>}. '
    "Use null for value if the cell is empty. Preserve exact decimal places. "
    "Output ONLY valid JSON."
)

DATE_RECHECK_PROMPT = (
    "This high-zoom cropped image shows the Date area in the top-right header of a scanned "
    "inspection report, INCLUDING any digits written just outside the right edge of the Date box. "
    "Read the COMPLETE date (for example DD/MM/YY or DD/MM/YYYY) very carefully — distinguish "
    "similar handwritten digits closely (1 vs 6, 4 vs 6, 2 vs 3, 0 vs 6, 5 vs 6). "
    'Return JSON: {"value": "...", "raw_text": "...", "confidence": <float 0.0-1.0>}. '
    "Use null for value if completely blank. Output ONLY valid JSON."
)

SPEC_LIMIT_PROMPT = (
    "This high-zoom cropped image shows a single printed specification limit cell from an "
    "inspection report. Read every digit, decimal point, degree symbol (°), and text carefully "
    "(distinguish 5 vs 6, 3 vs 8, 0 vs 8, 1 vs 7). "
    'Return JSON: {"value": "...", "raw_text": "...", "confidence": <float 0.0-1.0>}. '
    "Preserve exact decimal places and symbols. Use null for value if blank. Output ONLY valid JSON."
)

SYMBOL_TEXT_PROMPT = (
    "This high-zoom cropped image shows a cell from an inspection report containing technical "
    "symbols (+, -, ±, °). Transcribe the text EXACTLY, paying extreme attention to every sign "
    "(do NOT confuse '+' with '-' or '±', and preserve '°' and decimal points like '2.0°'). "
    'Return JSON: {"value": "...", "raw_text": "...", "confidence": <float 0.0-1.0>}. '
    "Use null for value if blank. Output ONLY valid JSON."
)


def cell_has_checkable_symbol(value: str | None) -> bool:
    """Return True if text contains +, ±, °, or '-' alongside letters/digits (skipping bare '-')."""
    text = (value or "").strip()
    if not text or text == "-" or text == "--":
        return False
    if any(sym in text for sym in _SYMBOLS_ALWAYS_RECHECK):
        return True
    if "-" in text and _HAS_ALNUM_RE.search(text):
        return True
    return False


def _upscale_crop(crop, upscale: float):
    if upscale <= 1.0 or crop.size == 0:
        return crop
    h, w = crop.shape[:2]
    new_w = max(1, int(round(w * upscale)))
    new_h = max(1, int(round(h * upscale)))
    return cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def crop_header_date_region(
    page_image_path: Path,
    *,
    total_rows: int,
    total_cols: int,
    output_path: Path,
    upscale: float = 2.5,
) -> Path:
    """Crop the top-right Date header region at high zoom, including writing outside the box."""
    image = _load_image_unicode_safe(page_image_path)
    detected = _detect_grid_bands(image, max(1, total_rows), max(1, total_cols))
    work_img = detected[0] if detected is not None else image
    height, width = work_img.shape[:2]

    # Locate the top border on the right side (handles slightly bowed report headers
    # where full-width line projection can miss the very top box edge).
    gray = _to_grayscale(work_img)
    table_top = detected[1][0][0] if (detected is not None and detected[1]) else int(height * 0.25)
    rx1 = max(0, int(round(width * 0.78)))
    search_bot = max(60, min(height, int(round(table_top * 0.75))))

    binary = cv2.adaptiveThreshold(
        gray[:search_bot, rx1:width], 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )
    rw = max(1, width - rx1)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, rw // 6), 1))
    h_mask = cv2.morphologyEx(
        cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2))),
        cv2.MORPH_OPEN,
        h_kernel,
    )
    ys = [int(y) for y in (h_mask > 0).sum(axis=1).nonzero()[0] if (h_mask[y] > 0).sum() > 0.35 * rw]
    if ys:
        header_top = max(0, ys[0])
        y1 = max(0, header_top - 12)
        y2 = min(height, max(y1 + 75, int(round(table_top * 0.62))))
    else:
        y1 = 0
        y2 = min(height, max(100, int(round(table_top * 0.62))))

    # Extend all the way to the right image edge (x2 = width) so digits written
    # just outside the right border of the Date box are never clipped.
    x1 = max(0, int(round(width * 0.80)))
    x2 = width
    crop = _upscale_crop(work_img[y1:y2, x1:x2], upscale)
    _save_png_unicode_safe(output_path, crop)
    return output_path


def resolve_page_image_path(job: Job, page: int) -> Path | None:
    """Resolve the best available image path for a job's 1-indexed `page`."""
    candidates: list[Path] = []
    if job.cleaned_file:
        cleaned = Path(job.cleaned_file)
        candidates.append(cleaned.parent / f"page_{page}.png")
        candidates.append(cleaned)
    if job.source_file:
        src = Path(job.source_file)
        if src.suffix.lower() != ".pdf":
            candidates.append(src)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def compute_cell_crop_box(
    width: int,
    height: int,
    row_index: int,
    col_index: int,
    total_rows: int,
    total_cols: int,
    *,
    padding_ratio: float = 0.25,
) -> tuple[int, int, int, int]:
    """Fallback proportional `(x1, y1, x2, y2)` pixel box when no grid lines exist."""
    rows = max(1, total_rows)
    cols = max(1, total_cols)
    r = max(0, min(row_index, rows - 1))
    c = max(0, min(col_index, cols - 1))

    cell_w = width / cols
    cell_h = height / rows
    pad_x = cell_w * padding_ratio
    pad_y = cell_h * padding_ratio

    x1 = max(0, int(round(c * cell_w - pad_x)))
    y1 = max(0, int(round(r * cell_h - pad_y)))
    x2 = min(width, int(round((c + 1) * cell_w + pad_x)))
    y2 = min(height, int(round((r + 1) * cell_h + pad_y)))

    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)
    return x1, y1, x2, y2


def _pad_box(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    width: int,
    height: int,
    padding_ratio: float,
) -> tuple[int, int, int, int]:
    cell_w = max(1, x2 - x1)
    cell_h = max(1, y2 - y1)
    pad_x = max(8, int(round(cell_w * padding_ratio)))
    pad_y = max(6, int(round(cell_h * padding_ratio)))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def crop_cell_region(
    page_image_path: Path,
    *,
    row_index: int,
    col_index: int,
    total_rows: int,
    total_cols: int,
    output_path: Path,
    padding_ratio: float = 0.25,
    col_span: tuple[int, int] | None = None,
    upscale: float = 1.0,
) -> Path:
    """Crop a single cell region (or merged `col_span`) using detected table grid lines."""
    image = _load_image_unicode_safe(page_image_path)
    detected = _detect_grid_bands(image, total_rows, total_cols)
    span_start, span_end = col_span if col_span is not None else (col_index, col_index)
    if span_end < span_start:
        span_start, span_end = span_end, span_start

    if detected is not None:
        work_img, row_bands, col_bands = detected
        height, width = work_img.shape[:2]
        r_idx = max(0, min(row_index, len(row_bands) - 1))
        y1, y2 = row_bands[r_idx]
        x1 = _map_column_band(col_bands, span_start, total_cols)[0]
        x2 = _map_column_band(col_bands, span_end, total_cols)[1]
        if x2 <= x1:
            x1, x2 = _map_column_band(col_bands, col_index, total_cols)
        px1, py1, px2, py2 = _pad_box(x1, y1, x2, y2, width, height, padding_ratio)
        crop = work_img[py1:py2, px1:px2]
    else:
        height, width = image.shape[:2]
        bx1, by1, _, by2 = compute_cell_crop_box(
            width,
            height,
            row_index,
            span_start,
            total_rows,
            total_cols,
            padding_ratio=padding_ratio,
        )
        _, _, bx2, _ = compute_cell_crop_box(
            width,
            height,
            row_index,
            span_end,
            total_rows,
            total_cols,
            padding_ratio=padding_ratio,
        )
        crop = image[by1:by2, bx1:max(bx1 + 1, bx2)]

    _save_png_unicode_safe(output_path, _upscale_crop(crop, upscale))
    return output_path


def _normalize_confidence(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return max(0.0, min(1.0, float(raw)))
    except (TypeError, ValueError):
        return None


def _run_recheck(
    job: Job,
    session: Session,
    *,
    gemini_client: GeminiClient | None = None,
    crops_root: Path | None = None,
    rules: dict[str, Any] | None = None,
    rules_dir: Path | None = None,
    upload_rules_dir: Path | None = None,
) -> list[Cell]:
    start = time.monotonic()
    client = gemini_client or GeminiClient()
    job_crops_dir = (crops_root or DEFAULT_CROPS_ROOT) / job.id

    all_cells = list(
        session.exec(
            select(Cell)
            .where(Cell.job_id == job.id)
            .order_by(Cell.page.asc(), Cell.row_index.asc(), Cell.col_index.asc())
        ).all()
    )
    if not all_cells:
        return []

    loaded_rules = load_rules_for_job(
        job,
        rules=rules,
        rules_dir=rules_dir,
        upload_rules_dir=upload_rules_dir,
    )
    col_rules = _index_column_rules(loaded_rules)
    row_bounds_map = compute_row_spec_bounds_map(job, all_cells, loaded_rules=loaded_rules)

    page_dims: dict[int, tuple[int, int]] = {}
    for cell in all_cells:
        if cell.row_index < 0:
            continue
        max_r, max_c = page_dims.get(cell.page, (0, 0))
        page_dims[cell.page] = (max(max_r, cell.row_index + 1), max(max_c, cell.col_index + 1))

    page_headers_map: dict[int, list[str]] = {}
    page_spec_cols: dict[int, set[int]] = {}
    page_spans: dict[int, dict[tuple[int, int], tuple[int, int]]] = {}
    for page_num, (t_rows, t_cols) in page_dims.items():
        page_path = resolve_page_image_path(job, page_num)
        if page_path is None:
            continue
        meta = load_page_metadata(page_path)
        hdrs = meta.get("headers") if isinstance(meta.get("headers"), list) else []
        if not hdrs:
            raw_hdrs = loaded_rules.get("column_headers") or loaded_rules.get("headers")
            if isinstance(raw_hdrs, list):
                hdrs = raw_hdrs
        cleaned_hdrs = [str(h).strip() for h in hdrs]
        page_headers_map[page_num] = cleaned_hdrs
        if cleaned_hdrs:
            upper_col, lower_col, _ = detect_spec_columns(cleaned_hdrs)
            spec_set: set[int] = set()
            if upper_col is not None:
                spec_set.add(upper_col)
            if lower_col is not None:
                spec_set.add(lower_col)
            page_spec_cols[page_num] = spec_set
            page_spans[page_num] = build_merged_cell_spans(
                page_path,
                headers=cleaned_hdrs,
                total_rows=t_rows,
                total_cols=max(t_cols, len(cleaned_hdrs)),
            )

    # Deduplicated targets:
    # 1. Originally flagged cells (low_confidence / rule_violation)
    # 2. Header Date cells (always re-read at high zoom & always sent to review)
    # 3. Printed spec limit cells (Upper / Lower)
    # 4. Cells containing technical symbols (+, -, ±, °; bare '-' dashes skipped)
    targets: list[tuple[Cell, str]] = []
    for cell in all_cells:
        if cell.reviewed:
            continue
        if is_header_date_cell(cell):
            targets.append((cell, "date"))
        elif cell.status in FLAGGED_STATUSES:
            targets.append((cell, "flagged"))
        elif cell.row_index >= 0 and (cell.value or "").strip():
            if cell.col_index in page_spec_cols.get(cell.page, set()):
                targets.append((cell, "spec"))
            elif cell_has_checkable_symbol(cell.value):
                targets.append((cell, "symbol"))

    log_pipeline_event(
        logger,
        STAGE,
        "start",
        job_id=job.id,
        flagged_count=len(targets),
        model=client.model,
    )

    updated: list[Cell] = []
    for cell, reason in targets:
        page_path = resolve_page_image_path(job, cell.page)
        if page_path is None:
            log_pipeline_event(
                logger,
                STAGE,
                "page_image_missing",
                job_id=job.id,
                level=logging.WARNING,
                cell_id=cell.id,
                page=cell.page,
            )
            continue

        total_rows, total_cols = page_dims.get(cell.page, (1, 1))
        crop_path = job_crops_dir / f"{cell.id}.png"
        if reason == "date":
            crop_header_date_region(
                page_path,
                total_rows=total_rows,
                total_cols=total_cols,
                output_path=crop_path,
                upscale=2.5,
            )
            prompt = DATE_RECHECK_PROMPT
        else:
            col_span = page_spans.get(cell.page, {}).get((cell.row_index, cell.col_index))
            use_zoom = reason in {"spec", "symbol"} or cell_has_checkable_symbol(cell.value)
            crop_cell_region(
                page_path,
                row_index=cell.row_index,
                col_index=cell.col_index,
                total_rows=total_rows,
                total_cols=total_cols,
                output_path=crop_path,
                col_span=col_span,
                upscale=2.5 if use_zoom else 1.0,
            )
            if reason == "symbol" or cell_has_checkable_symbol(cell.value):
                prompt = SYMBOL_TEXT_PROMPT
            elif reason == "spec":
                prompt = SPEC_LIMIT_PROMPT
            else:
                prompt = SINGLE_CELL_PROMPT

        try:
            response = client.generate_json(
                prompt,
                str(crop_path),
                job_id=job.id,
                stage=STAGE,
            )
        except GeminiError as exc:
            log_pipeline_event(
                logger,
                STAGE,
                "cell_recheck_failed",
                job_id=job.id,
                level=logging.WARNING,
                cell_id=cell.id,
                error=str(exc),
            )
            continue

        raw_val = response.get("value")
        second_value = None if raw_val is None else (str(raw_val).strip() or None)
        second_conf = _normalize_confidence(response.get("confidence"))

        cell.second_pass_value = second_value
        use_strict = reason in {"date", "spec", "symbol"} or cell_has_checkable_symbol(cell.value) or cell_has_checkable_symbol(second_value)
        matches_first = (
            values_match_strict(cell.value, second_value)
            if use_strict
            else _values_match(cell.value, second_value)
        )

        # Safety invariants:
        # 1. Never overwrite `cell.value`.
        # 2. Header Date ALWAYS stays flagged for human review.
        # 3. If the two reads differ OR either reading violates limits, keep both and
        #    keep the cell flagged for human review (never silently mark "ok").
        # 4. Never clear a rule_violation automatically.
        if reason == "date":
            cell.status = CellStatus.LOW_CONFIDENCE
            first_in_limits = True
            second_in_limits = True
        else:
            col_rule = col_rules.get(cell.col_index)
            row_bounds = row_bounds_map.get(cell.id)
            first_in_limits = is_value_within_limits(
                cell, cell.value, col_rule=col_rule, row_bounds=row_bounds
            )
            second_in_limits = is_value_within_limits(
                cell, second_value, col_rule=col_rule, row_bounds=row_bounds
            )
            if not second_in_limits or not first_in_limits or cell.status == CellStatus.RULE_VIOLATION:
                cell.status = CellStatus.RULE_VIOLATION
            elif not matches_first:
                cell.status = CellStatus.LOW_CONFIDENCE
            else:
                cell.status = CellStatus.OK

        session.add(cell)
        updated.append(cell)

        log_pipeline_event(
            logger,
            STAGE,
            "cell_rechecked",
            job_id=job.id,
            cell_id=cell.id,
            reason=reason,
            matches_first=matches_first,
            first_in_limits=first_in_limits,
            second_in_limits=second_in_limits,
            second_confidence=second_conf,
            new_status=cell.status.value,
        )

    if updated:
        session.commit()
        for cell in updated:
            session.refresh(cell)

    log_pipeline_event(
        logger,
        STAGE,
        "completed",
        job_id=job.id,
        duration_ms=(time.monotonic() - start) * 1000,
        rechecked_count=len(updated),
        resolved_count=sum(1 for c in updated if c.status == CellStatus.OK),
    )
    return updated


def recheck_flagged(
    job: Job,
    *,
    gemini_client: GeminiClient | None = None,
    session: Session | None = None,
    crops_root: Path | None = None,
    rules: dict[str, Any] | None = None,
    rules_dir: Path | None = None,
    upload_rules_dir: Path | None = None,
) -> list[Cell]:
    """Crop and re-verify every flagged (`low_confidence`/`rule_violation`) cell for `job`."""
    if session is not None:
        return _run_recheck(
            job,
            session,
            gemini_client=gemini_client,
            crops_root=crops_root,
            rules=rules,
            rules_dir=rules_dir,
            upload_rules_dir=upload_rules_dir,
        )

    from app.database import get_engine

    with Session(get_engine()) as db:
        loaded_job = db.get(Job, job.id)
        if loaded_job is None:
            raise ValueError(f"Job {job.id} not found.")
        return _run_recheck(
            loaded_job,
            db,
            gemini_client=gemini_client,
            crops_root=crops_root,
            rules=rules,
            rules_dir=rules_dir,
            upload_rules_dir=upload_rules_dir,
        )


def run_second_pass(
    flagged_fields: list[Cell],
    image_paths: list[Path],
    rules: dict[str, Any],
    gemini_client: GeminiClient,
    *,
    job: Job | None = None,
    session: Session | None = None,
    crops_root: Path | None = None,
    job_id: int | str | None = None,
) -> list[Cell]:
    """Pipeline wrapper delegating to `recheck_flagged(job)`."""
    if job is not None:
        return recheck_flagged(job, gemini_client=gemini_client, session=session, crops_root=crops_root)
    if job_id is not None:
        from app.database import get_engine

        with Session(get_engine()) as db:
            found = db.get(Job, str(job_id))
            if found is None:
                raise ValueError(f"Job {job_id} not found.")
            return recheck_flagged(found, gemini_client=gemini_client, session=db, crops_root=crops_root)
    raise ValueError("Either 'job' or 'job_id' must be provided.")
