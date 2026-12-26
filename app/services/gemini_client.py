"""Single Gemini API wrapper using `google-genai` with retry and rate-limit handling.

All pipeline stages should invoke Gemini exclusively through `GeminiClient`
so model selection, spacing, retries, and structured logging remain consistent.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from typing import Any

from app.config import Settings
from app.logging_config import log_pipeline_event

logger = logging.getLogger("inspection.services.gemini")

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_RETRYABLE_KEYWORDS = (
    "429",
    "rate limit",
    "resource_exhausted",
    "quota",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "service unavailable",
    "internal error",
    "deadline exceeded",
)


class GeminiClientError(RuntimeError):
    """Raised when a Gemini API call fails after exhausting retries."""


class GeminiNotConfiguredError(GeminiClientError):
    """Raised when `GEMINI_API_KEY` is not configured."""


class GeminiClient:
    """Thread-safe wrapper around the `google-genai` client.

    Features:
    - Lazily instantiates `google.genai.Client` so the web app boots without an API key.
    - Enforces minimum inter-request spacing to respect rate limits.
    - Retries transient 429/5xx/timeout errors with exponential backoff and jitter.
    - Emits structured logs for every request attempt and outcome.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash-lite",
        *,
        max_retries: int = 3,
        retry_base_seconds: float = 1.0,
        min_interval_seconds: float = 0.2,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.max_retries = max(0, max_retries)
        self.retry_base_seconds = max(0.05, retry_base_seconds)
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self.timeout_seconds = max(1.0, timeout_seconds)

        self._client: Any | None = None
        self._client_lock = threading.Lock()
        self._rate_lock = threading.Lock()
        self._last_request_ts: float = 0.0

    @classmethod
    def from_settings(cls, settings: Settings) -> "GeminiClient":
        """Construct a `GeminiClient` from application settings."""
        return cls(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            max_retries=settings.gemini_max_retries,
            retry_base_seconds=settings.gemini_retry_base_seconds,
            min_interval_seconds=settings.gemini_min_interval_seconds,
            timeout_seconds=settings.gemini_timeout_seconds,
        )

    def is_configured(self) -> bool:
        """Return True when a non-empty Gemini API key is configured."""
        return bool(self.api_key)

    def _get_client(self) -> Any:
        if not self.is_configured():
            raise GeminiNotConfiguredError(
                "GEMINI_API_KEY is not set. Add it to your .env file before calling Gemini."
            )
        with self._client_lock:
            if self._client is None:
                from google import genai
                from google.genai import types

                http_options = types.HttpOptions(timeout=int(self.timeout_seconds * 1000))
                self._client = genai.Client(api_key=self.api_key, http_options=http_options)
            return self._client

    def _wait_for_rate_slot(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        with self._rate_lock:
            now = time.monotonic()
            elapsed = now - self._last_request_ts
            sleep_for = self.min_interval_seconds - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)
            self._last_request_ts = time.monotonic()

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if isinstance(status_code, int) and status_code in _RETRYABLE_STATUS_CODES:
            return True
        message = str(exc).lower()
        return any(keyword in message for keyword in _RETRYABLE_KEYWORDS)

    def _backoff_delay(self, attempt: int) -> float:
        base = self.retry_base_seconds * (2 ** attempt)
        jitter = random.uniform(0.0, self.retry_base_seconds * 0.5)
        return base + jitter

    def generate_content(
        self,
        contents: Any,
        *,
        config: Any | None = None,
        model: str | None = None,
        job_id: int | str | None = None,
        stage: str = "gemini_client",
    ) -> Any:
        """Send a `generate_content` request with rate-limit spacing and retries.

        Args:
            contents: Text prompt, multimodal parts, or list accepted by `google-genai`.
            config: Optional `google.genai.types.GenerateContentConfig` or dict.
            model: Optional model override; defaults to `self.model` (`gemini-2.5-flash-lite`).
            job_id: Optional job identifier for structured log correlation.
            stage: Pipeline stage label attached to structured logs.

        Returns:
            The raw response object returned by `google-genai`.

        Raises:
            GeminiNotConfiguredError: If `GEMINI_API_KEY` is missing.
            GeminiClientError: If the request fails permanently or exhausts retries.
        """
        client = self._get_client()
        target_model = model or self.model
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            self._wait_for_rate_slot()
            start = time.monotonic()
            try:
                log_pipeline_event(
                    logger,
                    stage,
                    "gemini_request_start",
                    job_id=job_id,
                    model=target_model,
                    attempt=attempt + 1,
                )
                kwargs: dict[str, Any] = {"model": target_model, "contents": contents}
                if config is not None:
                    kwargs["config"] = config
                response = client.models.generate_content(**kwargs)
                duration_ms = (time.monotonic() - start) * 1000
                log_pipeline_event(
                    logger,
                    stage,
                    "gemini_request_success",
                    job_id=job_id,
                    duration_ms=duration_ms,
                    model=target_model,
                    attempt=attempt + 1,
                )
                return response
            except GeminiNotConfiguredError:
                raise
            except Exception as exc:
                duration_ms = (time.monotonic() - start) * 1000
                last_exc = exc
                retryable = self._is_retryable(exc) and attempt < self.max_retries
                log_pipeline_event(
                    logger,
                    stage,
                    "gemini_request_retry" if retryable else "gemini_request_error",
                    job_id=job_id,
                    level=logging.WARNING if retryable else logging.ERROR,
                    duration_ms=duration_ms,
                    model=target_model,
                    attempt=attempt + 1,
                    error=str(exc),
                )
                if not retryable:
                    break
                time.sleep(self._backoff_delay(attempt))

        raise GeminiClientError(f"Gemini request failed for model '{target_model}': {last_exc}") from last_exc
