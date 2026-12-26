"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _get_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _resolve_path(raw: str | None, default: Path) -> Path:
    if raw is None or not raw.strip():
        return default
    path = Path(raw)
    if not path.is_absolute():
        return (PROJECT_ROOT / path).resolve()
    return path.resolve()


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the inspection-to-excel application."""

    app_name: str = "inspection-to-excel"
    app_env: str = "development"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000

    # Persistence
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'inspection_to_excel.db').as_posix()}"

    # Gemini AI
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash-lite"
    gemini_max_retries: int = 3
    gemini_retry_base_seconds: float = 1.0
    gemini_min_interval_seconds: float = 0.2
    gemini_timeout_seconds: float = 60.0

    # Optional Google Sheets integration
    google_sheets_credentials_json: str = ""

    # Storage & rules directories
    upload_dir: Path = PROJECT_ROOT / "uploads"
    output_dir: Path = PROJECT_ROOT / "output"
    rules_dir: Path = PROJECT_ROOT / "rules"
    templates_dir: Path = PROJECT_ROOT / "templates"
    static_dir: Path = PROJECT_ROOT / "app" / "static"
    log_dir: Path = PROJECT_ROOT / "logs"

    # Logging
    log_level: str = "INFO"

    # Upload constraints
    max_upload_size_mb: int = 25
    allowed_extensions: frozenset[str] = field(
        default_factory=lambda: frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".pdf"})
    )

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.upload_dir,
            self.output_dir,
            self.rules_dir,
            self.templates_dir,
            self.log_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_settings(env_file: Path | None = None) -> Settings:
    """Load environment variables (optionally from `.env`) and return Settings."""
    target_env = env_file if env_file is not None else PROJECT_ROOT / ".env"
    if target_env.exists():
        load_dotenv(target_env, override=False)

    default_db = f"sqlite:///{(PROJECT_ROOT / 'inspection_to_excel.db').as_posix()}"
    return Settings(
        app_name=os.getenv("APP_NAME", "inspection-to-excel"),
        app_env=os.getenv("APP_ENV", "development"),
        debug=_get_bool("DEBUG", False),
        host=os.getenv("HOST", "127.0.0.1"),
        port=_get_int("PORT", 8000),
        database_url=os.getenv("DATABASE_URL", default_db) or default_db,
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite").strip() or "gemini-2.5-flash-lite",
        gemini_max_retries=_get_int("GEMINI_MAX_RETRIES", 3),
        gemini_retry_base_seconds=_get_float("GEMINI_RETRY_BASE_SECONDS", 1.0),
        gemini_min_interval_seconds=_get_float("GEMINI_MIN_INTERVAL_SECONDS", 0.2),
        gemini_timeout_seconds=_get_float("GEMINI_TIMEOUT_SECONDS", 60.0),
        google_sheets_credentials_json=os.getenv("GOOGLE_SHEETS_CREDENTIALS_JSON", "").strip(),
        upload_dir=_resolve_path(os.getenv("UPLOAD_DIR"), PROJECT_ROOT / "uploads"),
        output_dir=_resolve_path(os.getenv("OUTPUT_DIR"), PROJECT_ROOT / "output"),
        rules_dir=_resolve_path(os.getenv("RULES_DIR"), PROJECT_ROOT / "rules"),
        templates_dir=_resolve_path(os.getenv("TEMPLATES_DIR"), PROJECT_ROOT / "templates"),
        static_dir=PROJECT_ROOT / "app" / "static",
        log_dir=_resolve_path(os.getenv("LOG_DIR"), PROJECT_ROOT / "logs"),
        log_level=(os.getenv("LOG_LEVEL", "INFO") or "INFO").upper(),
        max_upload_size_mb=_get_int("MAX_UPLOAD_SIZE_MB", 25),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached default Settings instance."""
    return load_settings()
