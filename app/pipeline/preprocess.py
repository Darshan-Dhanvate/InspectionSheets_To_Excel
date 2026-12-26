"""Stage 1: Image and PDF preprocessing (stub).

Intended responsibilities:
- Render multi-page PDFs to raster images using PyMuPDF.
- Normalize orientation, deskew, denoise, and enhance contrast with OpenCV/Pillow.
- Save processed page images for downstream extraction and visual review.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.logging_config import get_stage_logger, log_pipeline_event

STAGE = "preprocess"
logger = get_stage_logger(STAGE)


def preprocess_document(
    input_path: Path,
    output_dir: Path,
    *,
    job_id: int | str | None = None,
    options: dict[str, Any] | None = None,
) -> list[Path]:
    """Preprocess an uploaded inspection image or PDF into clean page images.

    Args:
        input_path: Path to the uploaded source file (image or PDF).
        output_dir: Directory where preprocessed page images should be written.
        job_id: Optional job ID for structured logging.
        options: Optional preprocessing parameters (DPI, deskew toggle, thresholding).

    Returns:
        Ordered list of paths to preprocessed page images.

    Raises:
        NotImplementedError: Pipeline logic is intentionally deferred.
    """
    log_pipeline_event(
        logger,
        STAGE,
        "stub_invoked",
        job_id=job_id,
        input_path=str(input_path),
        output_dir=str(output_dir),
        has_options=bool(options),
    )
    raise NotImplementedError("Pipeline stage 'preprocess' is not implemented yet.")
