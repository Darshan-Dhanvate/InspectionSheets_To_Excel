"""FastAPI application factory for inspection-to-excel."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.api import reports, reviews, uploads
from app.config import Settings, get_settings
from app.database import init_db
from app.logging_config import configure_logging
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

    application.state.settings = cfg
    application.state.gemini_client = GeminiClient.from_settings(cfg)
    application.state.google_sheets_service = GoogleSheetsService(cfg.google_sheets_credentials_json)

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
        """Serve the upload placeholder page."""
        return FileResponse(cfg.static_dir / "index.html")

    @application.get("/review", include_in_schema=False)
    def review_page() -> FileResponse:
        """Serve the human review page."""
        return FileResponse(cfg.static_dir / "review.html")

    return application


app = create_app()
