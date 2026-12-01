"""Swappable LLM client wrapper using the official google-genai SDK (free-tier friendly).

All live Gemini API calls across the project go through this module so the provider,
model, retry policy, safety/truncation handling, and rate limits live in one place.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import TypeAdapter

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_MAX_OUTPUT_TOKENS = 8192
EX_TEMPFAIL_EXIT_CODE = 75

_CONSTRAINT_KEYS = {
    "minLength",
    "maxLength",
    "pattern",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "format",
    "additionalProperties",
}


class LLMSafetyBlockedError(RuntimeError):
    """Raised when the LLM provider blocks a prompt or output for safety/policy reasons."""


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when the LLM provider rejects requests due to a daily quota limit (HTTP 429 PerDay)."""

    def __init__(self, message: str, *, retry_delay: str | None = None) -> None:
        super().__init__(message)
        self.retry_delay = retry_delay


class AttemptCapExceededError(RuntimeError):
    """Raised when total API call attempts (including retries) reach the configured daily cap."""


class LLMEmptyResponseError(RuntimeError):
    """Raised when the LLM returns an empty response without a safety block."""


class LLMTruncatedResponseError(RuntimeError):
    """Raised when the LLM hits max_output_tokens (finish_reason == MAX_TOKENS)."""


@dataclass(frozen=True)
class LLMCallResult:
    """Structured response metadata for reproducibility and auditing."""

    text: str
    model: str
    prompt_hash: str
    finish_reason: str
    raw_payload: dict[str, Any]


class LLMClient(Protocol):
    """Minimal swappable LLM generation interface."""

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_mime_type: str | None = None,
        response_schema: Any = None,
        temperature: float = 0.2,
        max_output_tokens: int | None = None,
    ) -> LLMCallResult:
        """Execute a generation call and return text plus model/prompt-hash metadata."""


_SAFETY_FINISH_REASONS = {
    "SAFETY",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "MODEL_ARMOR",
    "RECITATION",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
}


def compute_prompt_hash(system_prompt: str, user_prompt: str) -> str:
    """Compute SHA-256 hash of system + user prompt for audit trails."""
    joined = f"{system_prompt}\n---\n{user_prompt}".encode("utf-8")
    return hashlib.sha256(joined).hexdigest()


def _resolve_refs(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, list):
        return [_resolve_refs(item, defs) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        ref_name = str(node["$ref"]).rsplit("/", maxsplit=1)[-1]
        if ref_name in defs:
            return _resolve_refs(defs[ref_name], defs)
    cleaned: dict[str, Any] = {}
    for k, v in node.items():
        if k == "$defs" or k in _CONSTRAINT_KEYS:
            continue
        cleaned[k] = _resolve_refs(v, defs)
    return cleaned


def strip_schema_constraints(schema_type: Any) -> dict[str, Any]:
    """Build a constraint-stripped JSON Schema dict from a Pydantic type/annotation."""
    raw_schema = TypeAdapter(schema_type).json_schema()
    defs = raw_schema.get("$defs", {}) if isinstance(raw_schema, dict) else {}
    return _resolve_refs(raw_schema, defs)


_RETRY_DELAY_FIELD_RE = re.compile(r"['\"]?retryDelay['\"]?\s*[:=]\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)
_RETRY_IN_TEXT_RE = re.compile(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?[hmsHMS0-9.]+)", re.IGNORECASE)


def extract_retry_delay(message: str) -> str | None:
    """Extract retry delay string from a Gemini 429 error payload."""
    m_in = _RETRY_IN_TEXT_RE.search(message)
    m_field = _RETRY_DELAY_FIELD_RE.search(message)
    if m_in and m_field:
        return f"{m_in.group(1)} ({m_field.group(1)})"
    if m_field:
        return m_field.group(1)
    if m_in:
        return m_in.group(1)
    return None


def is_daily_quota_error(exc: Exception) -> tuple[bool, str | None]:
    """Detect Gemini daily quota exhaustion (429 RESOURCE_EXHAUSTED PerDay) and extract retry delay."""
    if isinstance(exc, DailyQuotaExhaustedError):
        return True, exc.retry_delay
    msg = str(exc)
    low = msg.lower()
    has_429 = ("429" in low) or ("resource_exhausted" in low)
    daily_markers = (
        "perday",
        "generaterequestsperday",
        "requests per day",
        "per day limit",
        "daily limit",
    )
    is_daily = has_429 and any(tok in low for tok in daily_markers)
    return is_daily, (extract_retry_delay(msg) if is_daily else None)


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (LLMSafetyBlockedError, LLMTruncatedResponseError, DailyQuotaExhaustedError, AttemptCapExceededError)):
        return False
    is_daily, _ = is_daily_quota_error(exc)
    if is_daily:
        return False
    msg = str(exc).lower()
    if any(daily_tok in msg for daily_tok in ("perday", "requests per day", "per day limit", "daily limit")):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    cls_name = type(exc).__name__.lower()
    if any(tok in cls_name for tok in ("timeout", "connecterror", "networkerror", "protocolerror")):
        return True
    retry_markers = (
        "429",
        "resource_exhausted",
        "rate limit",
        "503",
        "500",
        "504",
        "unavailable",
        "timeout",
        "timed out",
        "connection attempt failed",
        "10060",
    )
    return any(marker in msg for marker in retry_markers)


def _is_schema_rejection_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "schema" in msg or "invalid_argument" in msg or "400" in msg


RETRY_REASON_CATEGORIES: tuple[str, ...] = (
    "timeout",
    "5xx_overloaded",
    "rate_limit_429",
    "invalid_json",
    "schema_failure",
    "safety_block",
    "empty_response",
    "max_tokens_truncated",
    "other_error",
)


def classify_attempt_failure(exc: Exception) -> str:
    """Classify an API attempt failure into a stable diagnostic category."""
    if isinstance(exc, LLMSafetyBlockedError):
        return "safety_block"
    if isinstance(exc, LLMEmptyResponseError):
        return "empty_response"
    if isinstance(exc, LLMTruncatedResponseError):
        return "max_tokens_truncated"
    if isinstance(exc, json.JSONDecodeError if hasattr(json, "JSONDecodeError") else ValueError) and "json" in type(exc).__name__.lower():
        return "invalid_json"
    if _is_schema_rejection_error(exc):
        return "schema_failure"
    msg = str(exc).lower()
    cls_name = type(exc).__name__.lower()
    if "json" in msg and ("decode" in msg or "invalid json" in msg or "parse" in msg):
        return "invalid_json"
    if isinstance(exc, TimeoutError) or any(tok in cls_name for tok in ("timeout",)) or any(tok in msg for tok in ("timeout", "timed out", "10060")):
        return "timeout"
    if any(tok in msg for tok in ("500", "502", "503", "504", "overloaded", "unavailable", "internal", "bad gateway")):
        return "5xx_overloaded"
    if isinstance(exc, DailyQuotaExhaustedError) or any(tok in msg for tok in ("429", "resource_exhausted", "rate limit")):
        return "rate_limit_429"
    return "other_error"


def _enum_name(value: Any) -> str:
    if value is None:
        return ""
    return str(getattr(value, "name", value))


def inspect_gemini_response(response: Any) -> tuple[str, str]:
    """Validate a Gemini GenerateContentResponse, raising on safety blocks, truncation, or empty output."""
    prompt_feedback = getattr(response, "prompt_feedback", None)
    block_reason = _enum_name(getattr(prompt_feedback, "block_reason", None))
    if block_reason and block_reason != "BLOCK_REASON_UNSPECIFIED":
        raise LLMSafetyBlockedError(f"Gemini blocked prompt (block_reason={block_reason}).")

    candidates = getattr(response, "candidates", None) or []
    finish_reason = _enum_name(getattr(candidates[0], "finish_reason", None)) if candidates else ""
    if finish_reason in _SAFETY_FINISH_REASONS:
        raise LLMSafetyBlockedError(f"Gemini blocked completion (finish_reason={finish_reason}).")
    if finish_reason == "MAX_TOKENS":
        raise LLMTruncatedResponseError(
            "Gemini completion stopped with finish_reason=MAX_TOKENS (output truncated)."
        )

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise LLMEmptyResponseError(f"Gemini returned empty text (finish_reason={finish_reason or 'UNKNOWN'}).")
    return text, finish_reason or "STOP"


class GeminiClient:
    """Thin google-genai wrapper with JSON schema support, safety/truncation checks, pacing, and retries."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        min_interval_seconds: float = 4.5,
        max_retries: int = 4,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        max_total_attempts: int | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        env_model = os.getenv("GEMINI_MODEL")
        if model:
            self.model = model
        elif env_model:
            self.model = env_model
        else:
            self.model = DEFAULT_GEMINI_MODEL
            msg = f"GEMINI_MODEL is not set; defaulting to {DEFAULT_GEMINI_MODEL}."
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

        self.min_interval_seconds = min_interval_seconds
        self.max_retries = max_retries
        self.max_output_tokens = max_output_tokens
        self.max_total_attempts = max_total_attempts
        self.attempts = 0
        self.retry_reason_counts: dict[str, int] = {cat: 0 for cat in RETRY_REASON_CATEGORIES}
        self._lock = threading.Lock()
        self._next_allowed = 0.0
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Export GEMINI_API_KEY or pass api_key explicitly.")
        from google import genai

        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _pace(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        with self._lock:
            now = time.monotonic()
            sleep_for = max(0.0, self._next_allowed - now)
            self._next_allowed = max(now, self._next_allowed) + self.min_interval_seconds
        if sleep_for > 0:
            time.sleep(sleep_for)

    def _build_config(
        self,
        *,
        system_prompt: str,
        response_mime_type: str | None,
        response_schema: Any,
        temperature: float,
        max_output_tokens: int,
        strip_constraints: bool = False,
    ) -> Any:
        from google.genai import types

        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if response_mime_type:
            config_kwargs["response_mime_type"] = response_mime_type
        if response_schema is not None:
            if strip_constraints:
                config_kwargs["response_json_schema"] = strip_schema_constraints(response_schema)
            else:
                config_kwargs["response_schema"] = response_schema
        return types.GenerateContentConfig(**config_kwargs)

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_mime_type: str | None = "application/json",
        response_schema: Any = None,
        temperature: float = 0.2,
        max_output_tokens: int | None = None,
    ) -> LLMCallResult:
        """Generate structured/text output with JSON mode, schema fallback, safety/MAX_TOKENS checks, and retries."""
        client = self._get_client()
        token_limit = max_output_tokens or self.max_output_tokens
        prompt_hash = compute_prompt_hash(system_prompt, user_prompt)
        strip_constraints = False

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            with self._lock:
                if self.max_total_attempts is not None and self.attempts >= self.max_total_attempts:
                    raise AttemptCapExceededError(
                        f"Reached daily API cap (--max-api-calls={self.max_total_attempts}, "
                        f"attempts={self.attempts})."
                    )
            self._pace()
            try:
                config = self._build_config(
                    system_prompt=system_prompt,
                    response_mime_type=response_mime_type,
                    response_schema=response_schema,
                    temperature=temperature,
                    max_output_tokens=token_limit,
                    strip_constraints=strip_constraints,
                )
            except Exception as exc:
                if response_schema is not None and not strip_constraints:
                    strip_constraints = True
                    config = self._build_config(
                        system_prompt=system_prompt,
                        response_mime_type=response_mime_type,
                        response_schema=response_schema,
                        temperature=temperature,
                        max_output_tokens=token_limit,
                        strip_constraints=True,
                    )
                else:
                    raise exc

            with self._lock:
                if self.max_total_attempts is not None and self.attempts >= self.max_total_attempts:
                    raise AttemptCapExceededError(
                        f"Reached daily API cap (--max-api-calls={self.max_total_attempts}, "
                        f"attempts={self.attempts})."
                    )
                self.attempts += 1

            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=config,
                )
                text, finish_reason = inspect_gemini_response(response)
                model_version = str(getattr(response, "model_version", None) or self.model)
                raw_payload = {
                    "model": model_version,
                    "prompt_hash": prompt_hash,
                    "finish_reason": finish_reason,
                    "schema_constraints_stripped": strip_constraints,
                    "text": text,
                }
                return LLMCallResult(
                    text=text,
                    model=model_version,
                    prompt_hash=prompt_hash,
                    finish_reason=finish_reason,
                    raw_payload=raw_payload,
                )
            except Exception as exc:
                last_exc = exc
                category = classify_attempt_failure(exc)
                with self._lock:
                    self.retry_reason_counts[category] = self.retry_reason_counts.get(category, 0) + 1
                is_daily, retry_delay = is_daily_quota_error(exc)
                if is_daily:
                    logger.warning("Gemini attempt=%d category=%s daily_quota=True", attempt + 1, category)
                    raise DailyQuotaExhaustedError(str(exc), retry_delay=retry_delay) from exc
                if response_schema is not None and not strip_constraints and _is_schema_rejection_error(exc):
                    logger.warning("Gemini rejected Pydantic schema constraints; retrying with stripped JSON schema.")
                    strip_constraints = True
                    continue
                will_retry = attempt < self.max_retries and _is_retryable_error(exc)
                logger.info(
                    "Gemini attempt=%d model=%s category=%s will_retry=%s",
                    attempt + 1,
                    self.model,
                    category,
                    will_retry,
                )
                if not will_retry:
                    raise
                delay = min(60.0, (2**attempt) * 3.0 + random.uniform(0.0, 1.5))
                time.sleep(delay)

        raise RuntimeError(f"Gemini generation failed after retries: {last_exc}")
