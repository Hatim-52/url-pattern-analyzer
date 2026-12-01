"""Offline unit tests for GeminiClient safety handling, MAX_TOKENS, schema fallback, and retries."""

from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, Field

from url_analyzer.llm_client import (
    DEFAULT_GEMINI_MODEL,
    GeminiClient,
    LLMEmptyResponseError,
    LLMSafetyBlockedError,
    LLMTruncatedResponseError,
    compute_prompt_hash,
    inspect_gemini_response,
    strip_schema_constraints,
)


def test_inspect_gemini_response_blocks_truncated_and_empty() -> None:
    blocked_prompt = SimpleNamespace(
        prompt_feedback=SimpleNamespace(block_reason="SAFETY"),
        candidates=[],
        text="",
    )
    with pytest.raises(LLMSafetyBlockedError):
        inspect_gemini_response(blocked_prompt)

    blocked_cand = SimpleNamespace(
        prompt_feedback=None,
        candidates=[SimpleNamespace(finish_reason="SAFETY")],
        text="",
    )
    with pytest.raises(LLMSafetyBlockedError):
        inspect_gemini_response(blocked_cand)

    truncated_resp = SimpleNamespace(
        prompt_feedback=None,
        candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
        text='[{"partial":',
    )
    with pytest.raises(LLMTruncatedResponseError):
        inspect_gemini_response(truncated_resp)

    empty_resp = SimpleNamespace(
        prompt_feedback=None,
        candidates=[SimpleNamespace(finish_reason="STOP")],
        text="   ",
    )
    with pytest.raises(LLMEmptyResponseError):
        inspect_gemini_response(empty_resp)


def test_default_model_warns_when_env_unset(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    with pytest.warns(UserWarning, match=DEFAULT_GEMINI_MODEL):
        client = GeminiClient(api_key="fake-key", min_interval_seconds=0.0)
    assert client.model == DEFAULT_GEMINI_MODEL


def test_strip_schema_constraints_and_fallback(monkeypatch) -> None:
    monkeypatch.setattr("url_analyzer.llm_client.time.sleep", lambda _s: None)

    class Item(BaseModel):
        feature: str = Field(min_length=3)
        attack_type: Literal["phishing", "platform_abuse"]
        confidence: str = Field(pattern="^(high|low)$")

    stripped = strip_schema_constraints(list[Item])
    props = stripped["items"]["properties"]
    assert "minLength" not in props["feature"]
    assert "pattern" not in props["confidence"]
    assert props["attack_type"]["enum"] == ["phishing", "platform_abuse"]

    mock_models = MagicMock()
    mock_models.generate_content.side_effect = [
        RuntimeError("400 INVALID_ARGUMENT: Unknown name minLength in schema"),
        SimpleNamespace(
            prompt_feedback=None,
            candidates=[SimpleNamespace(finish_reason="STOP")],
            text='[{"feature": "abc", "attack_type": "phishing", "confidence": "high"}]',
            model_version="gemini-2.5-flash",
        ),
    ]
    client = GeminiClient(api_key="fake-key", model="gemini-2.5-flash", min_interval_seconds=0.0, max_retries=2)
    client._client = SimpleNamespace(models=mock_models)

    res = client.generate(system_prompt="sys", user_prompt="usr", response_schema=list[Item], temperature=0.2)
    assert res.raw_payload["schema_constraints_stripped"] is True
    assert mock_models.generate_content.call_count == 2


def test_gemini_client_retry_and_metadata(monkeypatch) -> None:
    monkeypatch.setattr("url_analyzer.llm_client.time.sleep", lambda _s: None)

    mock_models = MagicMock()
    mock_models.generate_content.side_effect = [
        RuntimeError("429 RESOURCE_EXHAUSTED"),
        SimpleNamespace(
            prompt_feedback=None,
            candidates=[SimpleNamespace(finish_reason="STOP")],
            text='[{"ok": true}]',
            model_version="gemini-2.5-flash-001",
        ),
    ]
    client = GeminiClient(api_key="fake-key", model="gemini-2.5-flash", min_interval_seconds=0.0, max_retries=2)
    client._client = SimpleNamespace(models=mock_models)

    res = client.generate(system_prompt="sys", user_prompt="usr", temperature=0.2)
    assert res.text == '[{"ok": true}]'
    assert res.model == "gemini-2.5-flash-001"
    assert res.prompt_hash == compute_prompt_hash("sys", "usr")
    assert mock_models.generate_content.call_count == 2
    assert client.retry_reason_counts["rate_limit_429"] == 1


def test_retry_reason_category_counts_and_logging(caplog, monkeypatch) -> None:
    import logging

    monkeypatch.setattr("url_analyzer.llm_client.time.sleep", lambda _s: None)
    caplog.set_level(logging.INFO, logger="url_analyzer.llm_client")

    mock_models = MagicMock()
    mock_models.generate_content.side_effect = [
        TimeoutError("socket timed out"),
        RuntimeError("503 Model overloaded"),
        SimpleNamespace(
            prompt_feedback=None,
            candidates=[SimpleNamespace(finish_reason="STOP")],
            text="   ",
        ),
        SimpleNamespace(
            prompt_feedback=SimpleNamespace(block_reason="SAFETY"),
            candidates=[],
            text="",
        ),
    ]
    client = GeminiClient(api_key="fake-key", model="gemini-2.5-flash", min_interval_seconds=0.0, max_retries=5)
    client._client = SimpleNamespace(models=mock_models)

    # First call hits timeout -> 5xx -> empty_response (non-retryable raise)
    with pytest.raises(LLMEmptyResponseError):
        client.generate(system_prompt="sys", user_prompt="usr")
    # Second call hits safety_block
    with pytest.raises(LLMSafetyBlockedError):
        client.generate(system_prompt="sys", user_prompt="usr2")

    assert client.retry_reason_counts["timeout"] == 1
    assert client.retry_reason_counts["5xx_overloaded"] == 1
    assert client.retry_reason_counts["empty_response"] == 1
    assert client.retry_reason_counts["safety_block"] == 1
    assert client.attempts == 4
    log_text = caplog.text
    assert "category=timeout" in log_text
    assert "category=5xx_overloaded" in log_text
    assert "category=empty_response" in log_text
    assert "category=safety_block" in log_text
