"""FastAPI application factory and background pipeline orchestration."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any
from pathlib import Path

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
from app.models import Cell, Job, JobStatus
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
            rules = validator.load_rules_for_job(
                job,
                rules_path=rules_path,
                rules_dir=settings.rules_dir,
                upload_rules_dir=settings.upload_dir / "rules",
            )

            # Stage 1: Preprocess
            cleaned_dir = settings.upload_dir / "cleaned" / job.id
            log_pipeline_event(logger, "pipeline", "stage_enter", job_id=job_id, target_stage="preprocess")
            cleaned_pages = preprocess.preprocess_document(
                job.source_file,
                output_dir=cleaned_dir,
                job_id=job.id,
                session=session,
            )
            session.refresh(job)

            # Stage 2: Gemini extraction
            log_pipeline_event(logger, "pipeline", "stage_enter", job_id=job_id, target_stage="gemini_reader")
            gemini_reader.extract_inspection_data(
                cleaned_pages,
                job.template_name,
                rules,
                gemini_client,
                job=job,
                session=session,
                job_id=job.id,
            )

            # Stage 3: Rule validation
            log_pipeline_event(logger, "pipeline", "stage_enter", job_id=job_id, target_stage="validator")
            counts = validator.validate(job, rules=rules, session=session)

            # Stage 4: Second-pass verification for flagged cells
            flagged_total = counts.get("low_confidence", 0) + counts.get("rule_violation", 0)
            if flagged_total > 0:
                log_pipeline_event(logger, "pipeline", "stage_enter", job_id=job_id, target_stage="second_pass")
                second_pass.recheck_flagged(
                    job,
                    gemini_client=gemini_client,
                    session=session,
                    crops_root=settings.upload_dir / "crops",
                )

            # Re-evaluate remaining flagged cells after second pass.
            from sqlmodel import select

            all_cells = list(session.exec(select(Cell).where(Cell.job_id == job.id)).all())
            remaining_flagged = sum(
                1 for c in all_cells if c.status in second_pass.FLAGGED_STATUSES and not c.reviewed
            )

            # Stage 5: Excel report generation
            output_xlsx = excel_writer.build_output_path(job, output_dir=settings.output_dir)
            log_pipeline_event(logger, "pipeline", "stage_enter", job_id=job_id, target_stage="excel_writer")
            final_status = JobStatus.NEEDS_REVIEW if remaining_flagged > 0 else JobStatus.COMPLETED
            _set_job_status(session, job, final_status, error=None)
            excel_writer.export_job(job, output_dir=settings.output_dir, rules=rules, session=session)
            log_pipeline_event(
                logger,
                "pipeline",
                "finished",
                job_id=job_id,
                duration_ms=(time.monotonic() - pipeline_start) * 1000,
                final_status=final_status.value,
                remaining_flagged=remaining_flagged,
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
    crops_dir = cfg.upload_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        configure_logging(cfg.log_dir, cfg.log_level)
        cfg.ensure_directories()
        crops_dir.mkdir(parents=True, exist_ok=True)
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

    # Static assets, cell crops, and HTML pages
    application.mount("/static", StaticFiles(directory=str(cfg.static_dir)), name="static")
    application.mount("/crops", StaticFiles(directory=str(crops_dir)), name="crops")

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
