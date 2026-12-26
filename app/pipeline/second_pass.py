"""Stage 4: Targeted second-pass verification for flagged cells.

For each cell with status `low_confidence` or `rule_violation`:
1. Crop the region around the cell using proportional grid math from row/col indexes.
2. Save the crop PNG under `uploads/crops/<job_id>/<cell_id>.png`.
3. Send ONLY that cropped image to Gemini asking to re-read that single cell.
4. Store `second_pass_value`, and set `status=ok` if the second reading matches the
   first or has `confidence >= 0.95`.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlmodel import Session, select

from app.config import PROJECT_ROOT
from app.logging_config import get_stage_logger, log_pipeline_event
from app.models import Cell, CellStatus, Job
from app.services.gemini_client import GeminiClient, GeminiError

STAGE = "second_pass"
logger = get_stage_logger(STAGE)

DEFAULT_CROPS_ROOT = PROJECT_ROOT / "uploads" / "crops"
HIGH_CONFIDENCE_AUTO_OK = 0.95
FLAGGED_STATUSES = {CellStatus.LOW_CONFIDENCE, CellStatus.RULE_VIOLATION}

SINGLE_CELL_PROMPT = (
    "This cropped image shows a single cell from a scanned inspection sheet table "
    "(possibly handwritten). Re-read ONLY the value inside this cell and return JSON: "
    '{"value": "12.5", "raw_text": "12.5", "confidence": 0.97}. '
    "Use null for value if the cell is empty. Output ONLY valid JSON."
)


def _load_image_unicode_safe(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        raise ValueError(f"Page image is empty or unreadable: {path}")
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to decode page image: {path}")
    return image


def _save_png_unicode_safe(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise IOError(f"Failed to encode crop PNG for {path}")
    encoded.tofile(str(path))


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
    """Compute `(x1, y1, x2, y2)` pixel box using proportional grid math with padding."""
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


def crop_cell_region(
    page_image_path: Path,
    *,
    row_index: int,
    col_index: int,
    total_rows: int,
    total_cols: int,
    output_path: Path,
    padding_ratio: float = 0.25,
) -> Path:
    """Crop a single cell region from `page_image_path` and save as PNG to `output_path`."""
    image = _load_image_unicode_safe(page_image_path)
    height, width = image.shape[:2]
    x1, y1, x2, y2 = compute_cell_crop_box(
        width,
        height,
        row_index,
        col_index,
        total_rows,
        total_cols,
        padding_ratio=padding_ratio,
    )
    crop = image[y1:y2, x1:x2]
    _save_png_unicode_safe(output_path, crop)
    return output_path


def _values_match(first: str | None, second: str | None) -> bool:
    a = (first or "").strip()
    b = (second or "").strip()
    if a == b:
        return True
    try:
        return float(a.replace(",", "")) == float(b.replace(",", ""))
    except ValueError:
        return a.lower() == b.lower()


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
) -> list[Cell]:
    start = time.monotonic()
    client = gemini_client or GeminiClient()
    job_crops_dir = (crops_root or DEFAULT_CROPS_ROOT) / job.id

    all_cells = session.exec(
        select(Cell)
        .where(Cell.job_id == job.id)
        .order_by(Cell.page.asc(), Cell.row_index.asc(), Cell.col_index.asc())
    ).all()
    if not all_cells:
        return []

    # Determine proportional grid dimensions per page from observed cell indexes.
    page_dims: dict[int, tuple[int, int]] = {}
    for cell in all_cells:
        max_r, max_c = page_dims.get(cell.page, (0, 0))
        page_dims[cell.page] = (max(max_r, cell.row_index + 1), max(max_c, cell.col_index + 1))

    flagged = [c for c in all_cells if c.status in FLAGGED_STATUSES and not c.reviewed]
    log_pipeline_event(
        logger,
        STAGE,
        "start",
        job_id=job.id,
        flagged_count=len(flagged),
        model=client.model,
    )

    updated: list[Cell] = []
    for cell in flagged:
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
        crop_cell_region(
            page_path,
            row_index=cell.row_index,
            col_index=cell.col_index,
            total_rows=total_rows,
            total_cols=total_cols,
            output_path=crop_path,
        )

        try:
            response = client.generate_json(
                SINGLE_CELL_PROMPT,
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
        matches_first = _values_match(cell.value, second_value)
        high_confidence = second_conf is not None and second_conf >= HIGH_CONFIDENCE_AUTO_OK
        if matches_first or high_confidence:
            cell.status = CellStatus.OK

        session.add(cell)
        updated.append(cell)

        log_pipeline_event(
            logger,
            STAGE,
            "cell_rechecked",
            job_id=job.id,
            cell_id=cell.id,
            matches_first=matches_first,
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
) -> list[Cell]:
    """Crop and re-verify every flagged (`low_confidence`/`rule_violation`) cell for `job`."""
    if session is not None:
        return _run_recheck(job, session, gemini_client=gemini_client, crops_root=crops_root)

    from app.database import get_engine

    with Session(get_engine()) as db:
        loaded_job = db.get(Job, job.id)
        if loaded_job is None:
            raise ValueError(f"Job {job.id} not found.")
        return _run_recheck(loaded_job, db, gemini_client=gemini_client, crops_root=crops_root)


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
