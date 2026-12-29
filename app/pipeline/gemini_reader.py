"""Stage 2: Gemini multimodal table, header, and metadata extraction.

Calls `GeminiClient.generate_json()` on each preprocessed page image, saves
extracted document metadata & printed column headers to a per-page sidecar JSON
(`page_N.meta.json`), maps table rows into `Cell` SQLModel records preserving
exact column alignment, and persists them to SQLite.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from sqlmodel import Session

from app.logging_config import get_stage_logger, log_pipeline_event
from app.models import Cell, CellStatus, Job
from app.pipeline.grid_utils import detect_merged_column_pair_rows, detect_spec_columns
from app.services.gemini_client import GeminiClient, GeminiError

STAGE = "gemini_reader"
logger = get_stage_logger(STAGE)

DEFAULT_CONFIDENCE_THRESHOLD = 0.85
HEADER_DATE_ROW_INDEX = -1
HEADER_DATE_COL_INDEX = 0


def is_header_date_cell(cell: Cell) -> bool:
    """Return True if `cell` represents the extracted document header Date field."""
    return cell.row_index == HEADER_DATE_ROW_INDEX and cell.col_index == HEADER_DATE_COL_INDEX

# Tunable extraction prompt kept as a module-level constant.
# Deliberately avoids giving a fixed example confidence like "0.95" so the model
# reports honest per-cell certainty instead of parroting a constant.
TABLE_EXTRACTION_PROMPT = (
    "This is a scanned inspection report containing a header block above a table "
    "with printed and handwritten entries.\n\n"
    "Return ONE valid JSON object with this exact shape:\n"
    '{\n'
    '  "metadata": {"Report Title": "...", "Supplier Name": "...", "Inspector": "...", '
    '"Date": "...", "Part No": "...", "Part Name": "...", "Rev": "...", "Lot Qty": "..."},\n'
    '  "headers": ["Item", "B no", "Parameter", "Spec Upper", "Spec Lower", "CTQ", '
    '"Measurement Method", "1", "2", "..."],\n'
    '  "rows": [\n'
    '    {"row_index": 0, "cells": [\n'
    '      {"col_index": 0, "value": "...", "raw_text": "...", "confidence": <float 0.0-1.0>}\n'
    '    ]}\n'
    '  ]\n'
    '}\n\n'
    "STRICT RULES:\n"
    "1. METADATA & HEADERS: Extract ALL labeled fields from the header block above the table "
    "(Supplier Name, Inspector, Date, Part No, Part Name, Rev, Lot Qty, Document No, etc.) into "
    "\"metadata\" (use null for absent values). Trailing dashes or colons inside labels "
    "(such as \"Rev. -\", \"Part No-\", \"Part Name-\", \"Lot Qty-\") are label punctuation, "
    "NOT values — read the actual value printed or written to the right inside that box "
    "(for example, \"Rev. -\" followed by \"R\" means Rev is \"R\", never \"-\"). "
    "Preserve exact punctuation inside metadata values — distinguish commas \",\" from underscores "
    "\"_\" or periods \".\" carefully. "
    "Extract the table's printed column headings in exact left-to-right order into \"headers\". "
    "Split merged two-row sub-headers into explicit column names (for example: \"Spec Upper\", "
    "\"Spec Lower\", \"Sample 1\", ..., \"Sample 16\", \"Remark\").\n"
    "2. EXACT COLUMN ALIGNMENT & MERGED CELLS: Count the total number of columns N from the printed "
    "table header and output ALL col_index values 0 through N-1 for EVERY row. NEVER drop blank/empty "
    "columns (such as CTQ) and NEVER shift trailing columns like Remark into a Sample column. "
    "When Spec Upper and Spec Lower are physically ONE merged cell containing a single limit "
    "(e.g. \"Ra 1.60 Max\", \"0.04 Max\", \"0.08 MAX\", \"M8 x 1.0 - 6H\"), place the ENTIRE text "
    "ONCE in Spec Upper and set Spec Lower to value: null, raw_text: \"\" — NEVER split one merged "
    "limit across Upper and Lower. "
    "If a note/description inside Parameter wraps across the empty Specification area right up "
    "to the CTQ/Method border (especially trailing unclosed parenthesized text on line 1 above its "
    "closing \")\" on line 2), keep the ENTIRE text together in Parameter and leave Spec Upper, "
    "Spec Lower, and CTQ as null.\n"
    "3. NO HALLUCINATION OR AUTOFILL: Inspect EACH row independently for physical ink. NEVER copy, "
    "carry down, or repeat values (especially \"-\" or \"ok\") from the row above or below into a "
    "blank row. If a cell is physically blank on the page (empty white space), output value: null, "
    "raw_text: \"\". If a cell contains a dash \"-\", output \"-\", NOT \"ok\".\n"
    "4. CAREFUL HANDWRITING & TECHNICAL READING: Preserve exact decimal places, decimal points, "
    "and trailing zeros in BOTH handwritten values AND small printed tolerances/angles "
    "(e.g. \"0.730\", \"10.09\", \"± 1.0°\" — do NOT drop \".0\" to \"± 1°\" or the dot to \"± 1 0°\"). "
    "Distinguish similar printed letters carefully (such as lowercase \"l\" vs \"i\" in words like "
    "\"Unless\", never \"Uniess\") and similar digits carefully in both handwritten and small bold "
    "printed text (0 vs 6 vs 8, 2 vs 3 vs 7, 3 vs 9, 1 vs 7, 9 vs 5 — e.g. check ascending Item/B no "
    "sequences carefully). Preserve technical abbreviations and alloy/text spellings accurately.\n"
    "5. VALUE & RAW_TEXT: \"value\" is the cleaned string (numbers as strings; null if blank). "
    "\"raw_text\" is exactly what is written.\n"
    "6. HONEST CONFIDENCE (0.0 to 1.0): Do NOT output the same constant confidence for every cell. "
    "Use 0.95-1.0 only for crisp printed text; 0.70-0.90 for clear handwriting; below 0.70 for small, "
    "blurry, smudged, ambiguous, overwritten, or hard-to-read handwritten characters.\n"
    "7. Do NOT include the printed header row inside \"rows\" (put it in \"headers\").\n"
    "8. Output ONLY valid JSON."
)


def page_metadata_path(page_image_path: str | Path) -> Path:
    """Return the sidecar metadata JSON path alongside a cleaned page PNG."""
    p = Path(page_image_path)
    return p.with_suffix(".meta.json")


def load_page_metadata(page_image_path: str | Path) -> dict[str, Any]:
    """Load saved per-page metadata/headers dict if the sidecar JSON exists."""
    meta_path = page_metadata_path(page_image_path)
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_page_metadata(
    page_image_path: str | Path,
    *,
    metadata: dict[str, Any],
    headers: list[str],
) -> Path:
    """Persist extracted document metadata and column headers next to the page image."""
    meta_path = page_metadata_path(page_image_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "headers": headers,
    }
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta_path


def extract_column_headers(rules: dict[str, Any] | None) -> list[str]:
    """Extract ordered column header names from a rules JSON dict, if defined."""
    if not isinstance(rules, dict):
        return []

    for key in ("column_headers", "columns", "headers", "fields"):
        raw = rules.get(key)
        if not isinstance(raw, list) or not raw:
            continue
        headers: list[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                headers.append(item.strip())
            elif isinstance(item, dict):
                label = item.get("header") or item.get("label") or item.get("name")
                if isinstance(label, str) and label.strip():
                    headers.append(label.strip())
        if headers:
            return headers
    return []


def build_extraction_prompt(rules: dict[str, Any] | None = None) -> str:
    """Build the extraction prompt, appending ordered column headers when present."""
    headers = extract_column_headers(rules)
    if not headers:
        return TABLE_EXTRACTION_PROMPT

    header_lines = "\n".join(f"  col_index {idx}: {name}" for idx, name in enumerate(headers))
    return (
        f"{TABLE_EXTRACTION_PROMPT}\n\n"
        f"The table has EXACTLY {len(headers)} columns (col_index 0..{len(headers) - 1}). "
        "Keep every row strictly aligned to these headers:\n"
        f"{header_lines}"
    )


def _normalize_value(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    return text if text != "" else None


def _normalize_confidence(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, value))


def _cell_status(
    value: str | None,
    raw_text: str | None,
    confidence: float | None,
    threshold: float,
) -> CellStatus:
    if value is None and (raw_text is None or not raw_text.strip()):
        return CellStatus.EMPTY
    if confidence is not None and confidence < threshold:
        return CellStatus.LOW_CONFIDENCE
    return CellStatus.OK


def _persist_cells(cells: list[Cell], session: Session | None) -> list[Cell]:
    if not cells:
        return cells

    if session is not None:
        session.add_all(cells)
        session.commit()
        for cell in cells:
            session.refresh(cell)
        return cells

    from app.database import get_engine

    with Session(get_engine()) as db:
        db.add_all(cells)
        db.commit()
        for cell in cells:
            db.refresh(cell)
    return cells


def _clean_metadata(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, str] = {}
    for key, val in raw.items():
        if val is None:
            continue
        k = str(key).strip()
        v = str(val).strip()
        if k and v:
            cleaned[k] = v
    return cleaned


def _clean_headers(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    return ["" if h is None else str(h).strip() for h in raw]


def _reconcile_merged_spec_cells(
    cells: list[Cell],
    *,
    headers: list[str],
    page_image_path: Path,
    threshold: float,
) -> int:
    """Collapse split Upper+Lower entries back into Upper when the physical divider is absent."""
    data_cells = [c for c in cells if c.row_index >= 0]
    if not data_cells or not headers:
        return 0
    upper_col, lower_col, _ = detect_spec_columns(headers)
    if upper_col is None or lower_col is None or lower_col != upper_col + 1:
        return 0

    total_rows = max(c.row_index for c in data_cells) + 1
    total_cols = max(len(headers), max(c.col_index for c in data_cells) + 1)
    merged_rows = detect_merged_column_pair_rows(
        page_image_path,
        total_rows=total_rows,
        total_cols=total_cols,
        left_col=upper_col,
        right_col=lower_col,
    )
    if not merged_rows:
        return 0

    by_row_col: dict[tuple[int, int], Cell] = {(c.row_index, c.col_index): c for c in data_cells}
    reconciled = 0
    for row_idx in sorted(merged_rows):
        upper = by_row_col.get((row_idx, upper_col))
        lower = by_row_col.get((row_idx, lower_col))
        if upper is None or lower is None:
            continue

        u_val = (upper.value or "").strip()
        u_raw = (upper.raw_text or "").strip()
        l_val = (lower.value or "").strip()
        l_raw = (lower.raw_text or "").strip()
        if not l_val and not l_raw:
            continue

        # Case 1: Upper is empty, single merged spec landed in Lower -> move to Upper.
        if not u_val and not u_raw:
            upper.value = l_val or l_raw
            upper.raw_text = l_raw or l_val
            upper.confidence = lower.confidence
            upper.status = _cell_status(upper.value, upper.raw_text, upper.confidence, threshold)
        # Case 2: Upper raw_text already contains the full merged limit (e.g. "Ra 1.60 Max")
        # and Lower holds a split trailing fragment (e.g. "Max").
        elif u_raw and l_val.lower() in u_raw.lower():
            upper.value = u_raw
            upper.status = _cell_status(upper.value, upper.raw_text, upper.confidence, threshold)
        elif u_val and l_val.lower() in u_val.lower():
            pass
        # Case 3: Truly split fragments -> join conservatively and flag for review.
        else:
            joined = f"{u_val or u_raw} {l_val or l_raw}".strip()
            upper.value = joined
            upper.raw_text = f"{u_raw} {l_raw}".strip() or joined
            upper.status = CellStatus.LOW_CONFIDENCE

        lower.value = None
        lower.raw_text = ""
        lower.confidence = None
        lower.status = CellStatus.EMPTY
        reconciled += 1

    return reconciled


def _reconcile_wrapped_parameter_continuation(cells: list[Cell], *, headers: list[str]) -> int:
    """Move an unmatched opening-paren continuation from Spec Upper back into Parameter."""
    data_cells = [c for c in cells if c.row_index >= 0]
    if not data_cells or not headers:
        return 0
    upper_col, lower_col, _ = detect_spec_columns(headers)
    if upper_col is None or upper_col <= 0:
        return 0
    param_col = upper_col - 1

    by_row_col: dict[tuple[int, int], Cell] = {(c.row_index, c.col_index): c for c in data_cells}
    row_indices = sorted({c.row_index for c in data_cells})
    moved = 0

    for row_idx in row_indices:
        param = by_row_col.get((row_idx, param_col))
        upper = by_row_col.get((row_idx, upper_col))
        lower = by_row_col.get((row_idx, lower_col)) if lower_col is not None else None
        if param is None or upper is None:
            continue

        lower_text = (lower.value or "").strip() if lower is not None else ""
        if lower_text:
            continue

        u_text = (upper.value or "").strip()
        p_text = (param.value or "").strip()
        if not u_text or not p_text:
            continue

        # Strictly structural: Spec Upper has an unclosed '(' AND Parameter has an unmatched ')'.
        u_balance = u_text.count("(") - u_text.count(")")
        p_balance = p_text.count("(") - p_text.count(")")
        if u_balance > 0 and p_balance < 0:
            if "\n" in p_text:
                first_line, rest = p_text.split("\n", 1)
                merged_param = f"{first_line.rstrip()} {u_text}\n{rest.lstrip()}"
            else:
                merged_param = f"{p_text} {u_text}"
            param.value = merged_param
            if param.raw_text:
                if "\n" in param.raw_text:
                    r_first, r_rest = param.raw_text.split("\n", 1)
                    param.raw_text = f"{r_first.rstrip()} {upper.raw_text or u_text}\n{r_rest.lstrip()}"
                else:
                    param.raw_text = f"{param.raw_text.rstrip()} {upper.raw_text or u_text}"
            else:
                param.raw_text = merged_param

            upper.value = None
            upper.raw_text = ""
            upper.confidence = None
            upper.status = CellStatus.EMPTY
            moved += 1

    return moved


def extract_table(
    job: Job,
    page_image_path: str | Path,
    *,
    page: int = 1,
    rules: dict[str, Any] | None = None,
    gemini_client: GeminiClient | None = None,
    session: Session | None = None,
) -> list[Cell]:
    """Extract metadata, headers, and table cells from a single page and persist `Cell` rows."""
    client = gemini_client or GeminiClient()
    prompt = build_extraction_prompt(rules)
    threshold_raw = (rules or {}).get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
    try:
        threshold = float(threshold_raw)
    except (TypeError, ValueError):
        threshold = DEFAULT_CONFIDENCE_THRESHOLD

    start = time.monotonic()
    log_pipeline_event(
        logger,
        STAGE,
        "start",
        job_id=job.id,
        page=page,
        model=client.model,
        image_path=str(page_image_path),
        header_count=len(extract_column_headers(rules)),
    )

    payload = client.generate_json(
        prompt,
        str(page_image_path),
        job_id=job.id,
        stage=STAGE,
    )

    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise GeminiError("Gemini JSON response is missing a 'rows' list.")

    metadata = _clean_metadata(payload.get("metadata"))
    extracted_headers = _clean_headers(payload.get("headers"))
    if metadata or extracted_headers:
        save_page_metadata(page_image_path, metadata=metadata, headers=extracted_headers)

    cells: list[Cell] = []
    for row_pos, row_data in enumerate(rows):
        if not isinstance(row_data, dict):
            raise GeminiError(f"Expected row object at index {row_pos}, got {type(row_data).__name__}.")
        row_index = int(row_data.get("row_index", row_pos))
        row_cells = row_data.get("cells")
        if not isinstance(row_cells, list):
            raise GeminiError(f"Expected 'cells' list in row {row_index}.")

        for col_pos, cell_data in enumerate(row_cells):
            if not isinstance(cell_data, dict):
                raise GeminiError(
                    f"Expected cell object at row {row_index}, index {col_pos}, "
                    f"got {type(cell_data).__name__}."
                )
            col_index = int(cell_data.get("col_index", col_pos))
            value = _normalize_value(cell_data.get("value"))
            raw_text_val = cell_data.get("raw_text")
            raw_text = None if raw_text_val is None else str(raw_text_val)
            confidence = _normalize_confidence(cell_data.get("confidence"))
            status = _cell_status(value, raw_text, confidence, threshold)

            cells.append(
                Cell(
                    job_id=job.id,
                    page=page,
                    row_index=row_index,
                    col_index=col_index,
                    value=value,
                    raw_text=raw_text,
                    confidence=confidence,
                    status=status,
                )
            )

    effective_headers = extract_column_headers(rules) or extracted_headers
    merged_spec_reconciled = _reconcile_merged_spec_cells(
        cells,
        headers=effective_headers,
        page_image_path=Path(page_image_path),
        threshold=threshold,
    )
    wrapped_param_moved = _reconcile_wrapped_parameter_continuation(
        cells,
        headers=effective_headers,
    )

    # Track header Date as a real reviewable Cell so it receives a zoomed second read,
    # always goes to human review, and appears on the Flagged sheet.
    date_value: str | None = None
    for meta_key, meta_val in metadata.items():
        if meta_key.strip().lower() == "date" and str(meta_val).strip():
            date_value = str(meta_val).strip()
            break
    if date_value is not None:
        cells.append(
            Cell(
                job_id=job.id,
                page=page,
                row_index=HEADER_DATE_ROW_INDEX,
                col_index=HEADER_DATE_COL_INDEX,
                value=date_value,
                raw_text=date_value,
                confidence=None,
                status=CellStatus.LOW_CONFIDENCE,
            )
        )

    persisted = _persist_cells(cells, session)
    duration_ms = (time.monotonic() - start) * 1000
    log_pipeline_event(
        logger,
        STAGE,
        "completed",
        job_id=job.id,
        page=page,
        duration_ms=duration_ms,
        row_count=len(rows),
        cell_count=len(persisted),
        header_count=len(extracted_headers),
        metadata_keys=sorted(metadata.keys()),
        merged_spec_reconciled=merged_spec_reconciled,
        wrapped_param_moved=wrapped_param_moved,
    )
    return persisted


def extract_inspection_data(
    image_paths: list[Path],
    sheet_type: str,
    rules: dict[str, Any],
    gemini_client: GeminiClient,
    *,
    job: Job | None = None,
    session: Session | None = None,
    job_id: int | str | None = None,
) -> list[Cell]:
    """Extract and persist table cells for all preprocessed pages of a job."""
    if job is None:
        if job_id is None:
            raise ValueError("Either 'job' or 'job_id' must be provided.")
        from app.database import get_engine

        with Session(get_engine()) as db:
            loaded_job = db.get(Job, str(job_id))
            if loaded_job is None:
                raise ValueError(f"Job {job_id} not found.")
            all_cells: list[Cell] = []
            for page_num, image_path in enumerate(image_paths, start=1):
                all_cells.extend(
                    extract_table(
                        loaded_job,
                        image_path,
                        page=page_num,
                        rules=rules,
                        gemini_client=gemini_client,
                        session=db,
                    )
                )
            return all_cells

    all_cells = []
    for page_num, image_path in enumerate(image_paths, start=1):
        all_cells.extend(
            extract_table(
                job,
                image_path,
                page=page_num,
                rules=rules,
                gemini_client=gemini_client,
                session=session,
            )
        )
    return all_cells
