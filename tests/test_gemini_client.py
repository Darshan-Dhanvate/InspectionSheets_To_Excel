"""Unit tests for app/services/gemini_client.py."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.services.gemini_client import (
    GeminiClient,
    GeminiError,
    GeminiNotConfiguredError,
    strip_markdown_fences,
)


class _FakeHttpError(Exception):
    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


def _fake_response(text: str, *, prompt_tokens: int = 120, output_tokens: int = 45, total_tokens: int = 165):
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            total_token_count=total_tokens,
        ),
    )


def _sample_image(tmp_path: Path) -> Path:
    img = tmp_path / "sheet.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    return img


def test_reads_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-from-env")
    client = GeminiClient()
    assert client.is_configured()
    assert client.api_key == "test-key-from-env"
    assert client.model == "gemini-3.5-flash-lite"
    assert client.timeout_seconds == 60.0


def test_missing_api_key_raises_not_configured(tmp_path: Path) -> None:
    client = GeminiClient(api_key="")
    with pytest.raises(GeminiNotConfiguredError):
        client.generate_json("extract", _sample_image(tmp_path))


def test_strip_markdown_fences() -> None:
    assert strip_markdown_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_markdown_fences('```\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_markdown_fences('Here is the JSON:\n```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_markdown_fences('{"a": 1}') == '{"a": 1}'


def test_generate_json_strips_fences_and_logs_metrics(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    client = GeminiClient(api_key="fake-key", min_interval_seconds=0.0)
    fake_sdk = MagicMock()
    fake_sdk.models.generate_content.return_value = _fake_response(
        '```json\n{"rows": []}\n```',
        prompt_tokens=200,
        output_tokens=30,
        total_tokens=230,
    )
    client._client = fake_sdk

    with caplog.at_level(logging.INFO, logger="inspection.services.gemini"):
        result = client.generate_json("Extract table", _sample_image(tmp_path), job_id="job-1")

    assert result == {"rows": []}
    assert fake_sdk.models.generate_content.call_count == 1
    success_records = [r for r in caplog.records if getattr(r, "event", None) == "gemini_request_success"]
    assert len(success_records) == 1
    rec = success_records[0]
    assert rec.duration_ms >= 0
    assert rec.extra_data["model"] == "gemini-3.5-flash-lite"
    assert rec.extra_data["prompt_tokens"] == 200
    assert rec.extra_data["output_tokens"] == 30
    assert rec.extra_data["total_tokens"] == 230


def test_generate_json_retries_once_on_invalid_json(tmp_path: Path) -> None:
    client = GeminiClient(api_key="fake-key", min_interval_seconds=0.0)
    fake_sdk = MagicMock()
    fake_sdk.models.generate_content.side_effect = [
        _fake_response("Sorry, here is the table: not json"),
        _fake_response('{"rows": [{"row_index": 0, "cells": []}]}'),
    ]
    client._client = fake_sdk

    result = client.generate_json("Extract table", _sample_image(tmp_path))
    assert result == {"rows": [{"row_index": 0, "cells": []}]}
    assert fake_sdk.models.generate_content.call_count == 2
    second_prompt = fake_sdk.models.generate_content.call_args_list[1].kwargs["contents"][0]
    assert "Return ONLY valid JSON" in second_prompt


def test_generate_json_raises_clear_error_after_failed_retry(tmp_path: Path) -> None:
    client = GeminiClient(api_key="fake-key", min_interval_seconds=0.0)
    fake_sdk = MagicMock()
    fake_sdk.models.generate_content.side_effect = [
        _fake_response("not json #1"),
        _fake_response("[1, 2, 3]"),  # valid JSON, but not an object
    ]
    client._client = fake_sdk

    with pytest.raises(GeminiError, match="did not return valid JSON after retry"):
        client.generate_json("Extract table", _sample_image(tmp_path))
    assert fake_sdk.models.generate_content.call_count == 2


def test_exponential_backoff_on_429_and_5xx(tmp_path: Path) -> None:
    client = GeminiClient(
        api_key="fake-key",
        max_retries=3,
        retry_base_seconds=0.5,
        min_interval_seconds=0.0,
    )
    fake_sdk = MagicMock()
    fake_sdk.models.generate_content.side_effect = [
        _FakeHttpError("rate limited", 429),
        _FakeHttpError("server error", 503),
        _FakeHttpError("bad gateway", 502),
        _fake_response('{"rows": []}'),
    ]
    client._client = fake_sdk

    with patch("app.services.gemini_client.time.sleep") as mock_sleep:
        result = client.generate_json("Extract table", _sample_image(tmp_path))

    assert result == {"rows": []}
    assert fake_sdk.models.generate_content.call_count == 4
    assert mock_sleep.call_count == 3
    delays = [call.args[0] for call in mock_sleep.call_args_list]
    assert delays[0] < delays[1] < delays[2]


def test_exhausted_retries_raises_gemini_error(tmp_path: Path) -> None:
    client = GeminiClient(api_key="fake-key", max_retries=3, min_interval_seconds=0.0)
    fake_sdk = MagicMock()
    fake_sdk.models.generate_content.side_effect = _FakeHttpError("quota exceeded", 429)
    client._client = fake_sdk

    with patch("app.services.gemini_client.time.sleep"):
        with pytest.raises(GeminiError, match="Gemini request failed"):
            client.generate_json("Extract table", _sample_image(tmp_path))
    assert fake_sdk.models.generate_content.call_count == 4


def test_non_retryable_error_fails_immediately(tmp_path: Path) -> None:
    client = GeminiClient(api_key="fake-key", max_retries=3, min_interval_seconds=0.0)
    fake_sdk = MagicMock()
    fake_sdk.models.generate_content.side_effect = _FakeHttpError("invalid argument", 400)
    client._client = fake_sdk

    with patch("app.services.gemini_client.time.sleep") as mock_sleep:
        with pytest.raises(GeminiError):
            client.generate_json("Extract table", _sample_image(tmp_path))
    assert fake_sdk.models.generate_content.call_count == 1
    assert mock_sleep.call_count == 0


def test_missing_image_raises_file_not_found() -> None:
    client = GeminiClient(api_key="fake-key")
    with pytest.raises(FileNotFoundError):
        client.generate_json("Extract table", "does_not_exist.png")
