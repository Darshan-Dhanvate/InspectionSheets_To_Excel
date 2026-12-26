"""Structured logging setup for console and rotating file handlers."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

_CONFIGURED_FLAG = "_inspection_to_excel_configured"


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON for machine-readable logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("stage", "event", "job_id", "request_id", "duration_ms", "status_code", "extra_data"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(log_dir: Path, log_level: str = "INFO") -> None:
    """Configure root logger with console and rotating JSON file handlers.

    Idempotent across repeated calls (e.g., during tests or app factory calls).
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "app.log"

    root_logger = logging.getLogger()
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    root_logger.setLevel(numeric_level)

    if getattr(root_logger, _CONFIGURED_FLAG, False):
        return

    formatter = StructuredJsonFormatter()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    setattr(root_logger, _CONFIGURED_FLAG, True)


def get_stage_logger(stage: str) -> logging.Logger:
    """Return a logger namespaced under `inspection.pipeline.<stage>`."""
    return logging.getLogger(f"inspection.pipeline.{stage}")


def log_pipeline_event(
    logger: logging.Logger,
    stage: str,
    event: str,
    *,
    job_id: int | str | None = None,
    level: int = logging.INFO,
    message: str | None = None,
    duration_ms: float | None = None,
    **extra_data: Any,
) -> None:
    """Emit a structured log record for a pipeline stage lifecycle event."""
    extra: dict[str, Any] = {
        "stage": stage,
        "event": event,
    }
    if job_id is not None:
        extra["job_id"] = job_id
    if duration_ms is not None:
        extra["duration_ms"] = round(duration_ms, 2)
    if extra_data:
        extra["extra_data"] = extra_data

    logger.log(level, message or f"{stage}:{event}", extra=extra)
