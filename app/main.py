"""FastAPI application factory and background pipeline orchestration."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlmodel import Session
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.api import reports, reviews, uploads
from app.config import Settings, get_settings
from app.database import get_engine, init_db
from app.logging_config import configure_logging, log_pipeline_event
from app.models import Job, JobStatus
from app.pipeline import excel_writer, gemini_reader, preprocess, second_pass, validator
from app.schemas import ErrorResponse, HealthResponse
from app.services.gemini_client import GeminiClient
from app.services.google_sheets import GoogleSheetsService

logger = logging.getLogger("inspection.app")


def _json_error(
    status_code: int,
    error: str,
    detail: Any,
    request_id: str | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error=error,
        detail=detail,
        status_code=status_code,
        request_id=request_id,
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _load_rules_for_job(settings: Settings, template_name: str, rules_path: Path | None) -> dict[str, Any]:
    """Load rules JSON from an uploaded override, template file, default file, or empty dict."""
    candidates: list[Path] = []
    if rules_path is not None:
        candidates.append(rules_path)
    candidates.append(settings.rules_dir / f"{template_name}.json")
    candidates.append(settings.rules_dir / "default.json")

    for candidate in candidates:
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning(
                    f"Failed to parse rules file {candidate}: {exc}",
                    extra={"stage": "pipeline", "event": "rules_load_warning"},
                )
    return {}


def _set_job_status(session: Session, job: Job, new_status: JobStatus, *, error: str | None = None) -> None:
    job.status = new_status
    job.error = error
    session.add(job)
    session.commit()
    session.refresh(job)


def run_job_pipeline(
    job_id: str,
    rules_path: Path | None,
    settings: Settings,
    gemini_client: GeminiClient,
) -> None:
    """Execute the inspection processing pipeline sequentially in a background task.

    Stages:
        preprocess -> gemini_reader -> validator -> second_pass -> excel_writer

    Updates `Job.status` as stages run (`processing` -> `needs_review` or
    `completed`, or `failed` with an error message).
    """
    pipeline_start = time.monotonic()
    log_pipeline_event(logger, "pipeline", "started", job_id=job_id)

    with Session(get_engine()) as session:
        job = session.get(Job, job_id)
        if job is None:
            log_pipeline_event(logger, "pipeline", "job_not_found", job_id=job_id, level=logging.ERROR)
            return

        try:
            _set_job_status(session, job, JobStatus.PROCESSING, error=None)
            rules = _load_rules_for_job(settings, job.template_name, rules_path)

            # Stage 1: Preprocess (creates uploads/cleaned/<job_id>/page_N.png & updates job)
            cleaned_dir = settings.upload_dir / "cleaned" / job.id
            log_pipeline_event(logger, "pipeline", "stage_enter", job_id=job_id, target_stage="preprocess")
            cleaned_pages = preprocess.preprocess_document(
                job.source_file,
                output_dir=cleaned_dir,
                job_id=job.id,
                session=session,
            )
            session.refresh(job)

            # Stage 2: Gemini extraction (stub until implemented)
            log_pipeline_event(logger, "pipeline", "stage_enter", job_id=job_id, target_stage="gemini_reader")
            extracted = gemini_reader.extract_inspection_data(
                cleaned_pages,
                job.template_name,
                rules,
                gemini_client,
                job_id=job.id,
            )

            # Stage 3: Rule validation (stub until implemented)
            log_pipeline_event(logger, "pipeline", "stage_enter", job_id=job_id, target_stage="validator")
            validated_fields, flagged_fields = validator.validate_extracted_data(
                extracted,
                rules,
                job_id=job.id,
            )

            # Stage 4: Second-pass verification for flagged fields (stub until implemented)
            if flagged_fields:
                log_pipeline_event(logger, "pipeline", "stage_enter", job_id=job_id, target_stage="second_pass")
                resolved = second_pass.run_second_pass(
                    flagged_fields,
                    cleaned_pages,
                    rules,
                    gemini_client,
                    job_id=job.id,
                )
            else:
                resolved = []

            # Stage 5: Excel report generation (stub until implemented)
            output_xlsx = settings.output_dir / f"{job.id}.xlsx"
            log_pipeline_event(logger, "pipeline", "stage_enter", job_id=job_id, target_stage="excel_writer")
            excel_writer.write_excel_report(
                validated_fields,
                output_xlsx,
                job_id=job.id,
                sheet_type=job.template_name,
                metadata={"source_file": job.source_file, "page_count": job.page_count},
            )

            final_status = JobStatus.NEEDS_REVIEW if (flagged_fields or resolved) else JobStatus.COMPLETED
            _set_job_status(session, job, final_status, error=None)
            log_pipeline_event(
                logger,
                "pipeline",
                "finished",
                job_id=job_id,
                duration_ms=(time.monotonic() - pipeline_start) * 1000,
                final_status=final_status.value,
            )
        except Exception as exc:
            session.rollback()
            job = session.get(Job, job_id)
            if job is not None:
                _set_job_status(session, job, JobStatus.FAILED, error=str(exc))
            log_pipeline_event(
                logger,
                "pipeline",
                "failed",
                job_id=job_id,
                level=logging.ERROR,
                duration_ms=(time.monotonic() - pipeline_start) * 1000,
                error=str(exc),
                error_type=type(exc).__name__,
            )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        configure_logging(cfg.log_dir, cfg.log_level)
        cfg.ensure_directories()
        init_db(cfg.database_url, echo=cfg.debug)
        logger.info(
            "Application started",
            extra={
                "stage": "startup",
                "event": "ready",
                "extra_data": {
                    "app": cfg.app_name,
                    "version": __version__,
                    "environment": cfg.app_env,
                    "gemini_model": cfg.gemini_model,
                    "gemini_configured": bool(cfg.gemini_api_key),
                },
            },
        )
        try:
            yield
        finally:
            logger.info("Application shutting down", extra={"stage": "shutdown", "event": "stop"})

    application = FastAPI(
        title=cfg.app_name,
        version=__version__,
        description="Convert handwritten or scanned inspection sheets into validated Excel reports.",
        lifespan=lifespan,
    )

    gemini_client = GeminiClient.from_settings(cfg)
    application.state.settings = cfg
    application.state.gemini_client = gemini_client
    application.state.google_sheets_service = GoogleSheetsService(cfg.google_sheets_credentials_json)

    def _pipeline_runner(job_id: str, rules_path: Path | None = None) -> None:
        run_job_pipeline(job_id, rules_path, cfg, gemini_client)

    application.state.pipeline_runner = _pipeline_runner

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.monotonic()
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = (time.monotonic() - start) * 1000
            logger.exception(
                "Unhandled request exception",
                extra={
                    "stage": "http",
                    "event": "unhandled_exception",
                    "request_id": request_id,
                    "duration_ms": round(duration_ms, 2),
                    "extra_data": {"method": request.method, "path": request.url.path},
                },
            )
            response = _json_error(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error="Internal Server Error",
                detail="An unexpected error occurred.",
                request_id=request_id,
            )
        else:
            duration_ms = (time.monotonic() - start) * 1000
            logger.info(
                f"{request.method} {request.url.path} -> {response.status_code}",
                extra={
                    "stage": "http",
                    "event": "request_completed",
                    "request_id": request_id,
                    "status_code": response.status_code,
                    "duration_ms": round(duration_ms, 2),
                },
            )
        response.headers["X-Request-ID"] = request_id
        return response

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return _json_error(
            status_code=exc.status_code,
            error="HTTP Error",
            detail=exc.detail,
            request_id=request_id,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return _json_error(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error="Validation Error",
            detail=exc.errors(),
            request_id=request_id,
        )

    @application.exception_handler(NotImplementedError)
    async def not_implemented_handler(request: Request, exc: NotImplementedError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return _json_error(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            error="Not Implemented",
            detail=str(exc) or "This feature is not implemented yet.",
            request_id=request_id,
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception(
            "Unhandled exception captured by global handler",
            extra={
                "stage": "http",
                "event": "global_exception_handler",
                "request_id": request_id,
                "extra_data": {"path": request.url.path, "error_type": type(exc).__name__},
            },
        )
        return _json_error(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error="Internal Server Error",
            detail="An unexpected error occurred.",
            request_id=request_id,
        )

    # API routers
    application.include_router(uploads.router)
    application.include_router(reviews.router)
    application.include_router(reports.router)

    @application.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health_check() -> HealthResponse:
        """Return service health and integration readiness flags."""
        return HealthResponse(
            status="ok",
            app=cfg.app_name,
            version=__version__,
            environment=cfg.app_env,
            gemini_configured=application.state.gemini_client.is_configured(),
            gemini_model=cfg.gemini_model,
            google_sheets_configured=application.state.google_sheets_service.is_configured(),
        )

    # Static assets and HTML pages
    application.mount("/static", StaticFiles(directory=str(cfg.static_dir)), name="static")

    @application.get("/", include_in_schema=False)
    def index_page() -> FileResponse:
        """Serve the upload page."""
        return FileResponse(cfg.static_dir / "index.html")

    @application.get("/review", include_in_schema=False)
    def review_page() -> FileResponse:
        """Serve the human review page."""
        return FileResponse(cfg.static_dir / "review.html")

    return application


app = create_app()
