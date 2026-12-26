"""Single Gemini API wrapper using `google-genai` with retry and rate-limit handling.

All pipeline stages should invoke Gemini exclusively through `GeminiClient`
so model selection, 60s timeout, spacing, retries, JSON parsing, and
structured logging (model, latency, token usage) remain consistent.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any

from app.config import Settings
from app.logging_config import log_pipeline_event

logger = logging.getLogger("inspection.services.gemini")

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_RETRYABLE_KEYWORDS = (
    "429",
    "500",
    "502",
    "503",
    "504",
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
_MARKDOWN_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)
_JSON_RETRY_SUFFIX = "\n\nReturn ONLY valid JSON."


class GeminiError(RuntimeError):
    """Raised when a Gemini API call or JSON parse fails."""


# Backward-compatible alias for earlier imports.
GeminiClientError = GeminiError


class GeminiNotConfiguredError(GeminiError):
    """Raised when `GEMINI_API_KEY` is not configured."""


def strip_markdown_fences(text: str) -> str:
    """Strip surrounding markdown code fences (e.g. ```json ... ```) from text."""
    cleaned = text.strip()
    match = _MARKDOWN_FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    # Handle fences embedded after a brief preamble.
    if "```" in cleaned:
        parts = re.findall(r"```(?:json|JSON)?\s*\n?(.*?)\n?\s*```", cleaned, flags=re.DOTALL)
        if parts:
            return parts[0].strip()
    return cleaned


def _extract_token_usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return {}
    metrics: dict[str, int] = {}
    for attr, key in (
        ("prompt_token_count", "prompt_tokens"),
        ("candidates_token_count", "output_tokens"),
        ("total_token_count", "total_tokens"),
    ):
        value = getattr(usage, attr, None)
        if isinstance(value, int):
            metrics[key] = value
    return metrics


def _detect_image_mime_type(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    if mime and mime.startswith("image/"):
        return mime
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    return "image/png"


class GeminiClient:
    """Thread-safe wrapper around the `google-genai` client.

    Features:
    - Reads `GEMINI_API_KEY` from the environment if not passed explicitly.
    - Lazily instantiates `google.genai.Client` so the web app boots without an API key.
    - Enforces a 60s timeout per call and minimum inter-request spacing.
    - Retries transient 429/5xx/timeout errors with exponential backoff (3 retries).
    - Logs every call with model, latency, and token usage when available.
    - Provides `generate_json(prompt, image_path) -> dict` with markdown fence stripping
      and a single strict-JSON retry.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-3.5-flash-lite",
        *,
        max_retries: int = 3,
        retry_base_seconds: float = 1.0,
        min_interval_seconds: float = 0.2,
        timeout_seconds: float = 60.0,
    ) -> None:
        resolved_key = os.getenv("GEMINI_API_KEY", "") if api_key is None else api_key
        self.api_key = resolved_key.strip()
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
        """Send a `generate_content` request with rate-limit spacing and retries."""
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
                token_usage = _extract_token_usage(response)
                log_pipeline_event(
                    logger,
                    stage,
                    "gemini_request_success",
                    job_id=job_id,
                    duration_ms=duration_ms,
                    model=target_model,
                    attempt=attempt + 1,
                    **token_usage,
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

        raise GeminiError(f"Gemini request failed for model '{target_model}': {last_exc}") from last_exc

    def generate_json(
        self,
        prompt: str,
        image_path: str | Path,
        *,
        model: str | None = None,
        job_id: int | str | None = None,
        stage: str = "gemini_client",
    ) -> dict[str, Any]:
        """Send an image + prompt to Gemini and parse a JSON object response.

        Strips markdown fences before parsing. If JSON parsing fails, retries once
        with ``"Return ONLY valid JSON."`` appended to the prompt, then raises
        `GeminiError` with a clear message.
        """
        img_path = Path(image_path)
        if not img_path.is_file():
            raise FileNotFoundError(f"Image file not found: {img_path}")

        image_bytes = img_path.read_bytes()
        mime_type = _detect_image_mime_type(img_path)

        from google.genai import types

        image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        config = types.GenerateContentConfig(response_mime_type="application/json")

        last_error: str = ""
        prompts = (prompt, f"{prompt}{_JSON_RETRY_SUFFIX}")
        for json_attempt, active_prompt in enumerate(prompts, start=1):
            response = self.generate_content(
                [active_prompt, image_part],
                config=config,
                model=model,
                job_id=job_id,
                stage=stage,
            )
            raw_text = getattr(response, "text", None)
            if not isinstance(raw_text, str) or not raw_text.strip():
                last_error = "Gemini returned an empty response body."
            else:
                cleaned = strip_markdown_fences(raw_text)
                try:
                    parsed = json.loads(cleaned)
                except json.JSONDecodeError as exc:
                    snippet = cleaned[:200].replace("\n", " ")
                    last_error = f"Invalid JSON ({exc.msg} at col {exc.colno}): {snippet!r}"
                else:
                    if isinstance(parsed, dict):
                        return parsed
                    last_error = f"Expected a JSON object, got {type(parsed).__name__}."

            log_pipeline_event(
                logger,
                stage,
                "gemini_json_parse_retry" if json_attempt == 1 else "gemini_json_parse_failed",
                job_id=job_id,
                level=logging.WARNING if json_attempt == 1 else logging.ERROR,
                model=model or self.model,
                json_attempt=json_attempt,
                error=last_error,
            )

        raise GeminiError(f"Gemini did not return valid JSON after retry: {last_error}")
