"""Phase 8 FastAPI HTTP service for lexical URL analysis (`POST /analyze`, `GET /health`).

Security controls:
- Strict Pydantic request/response models and URL length cap (2048 chars).
- Per-IP sliding-window rate limiter returning HTTP 429 on abuse.
- All outputs and log lines strictly defanged (``hxxp://``, ``[.]``) with control chars stripped.
- Tier-2 LLM analyst is disabled by default unless ``ENABLE_ANALYST=1`` and ``GEMINI_API_KEY`` is set.
- Zero ``eval``, ``exec``, or ``subprocess`` anywhere in the request path.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from url_analyzer.analyst import DEFAULT_ANALYST_CACHE_PATH, DEFAULT_ANALYST_LOCK_PATH, DEFAULT_ANALYST_PROMPT_PATH
from url_analyzer.service import (
    AnalystProvider,
    AnalysisResult,
    DEFAULT_RULES_LOCK_PATH,
    DEFAULT_RULES_PATH,
    MAX_URL_LENGTH,
    URLAnalyzerService,
    build_default_analyst,
    sanitize_url_for_log,
)

logger = logging.getLogger("url_analyzer.api")


class InMemoryRateLimiter:
    """Thread-safe sliding-window per-IP rate limiter."""

    def __init__(self, *, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_ip: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._buckets.setdefault(client_ip, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                return False
            dq.append(now)
            return True


class AnalyzeRequest(BaseModel):
    """Request payload for ``POST /analyze``."""

    url: str = Field(
        min_length=1,
        max_length=MAX_URL_LENGTH,
        description="Target URL (raw or defanged); refanged in memory only and never fetched.",
    )
    analyst: bool | None = Field(
        default=None,
        description="Optional override when server analyst is enabled (off by default unless ENABLE_ANALYST=1 & GEMINI_API_KEY is set).",
    )


class HealthResponse(BaseModel):
    """Health and integrity lock summary emitted by ``GET /health``."""

    status: str
    rules_version: int
    rules_lock_sha256: str
    analyst_lock_sha256: str | None = None
    git_commit: str | None = None
    analyst_enabled: bool


def _is_analyst_env_enabled() -> bool:
    return os.getenv("ENABLE_ANALYST", "").strip() == "1" and bool(os.getenv("GEMINI_API_KEY", "").strip())


def create_app(
    *,
    rules_path: Path = DEFAULT_RULES_PATH,
    rules_lock_path: Path = DEFAULT_RULES_LOCK_PATH,
    prompt_path: Path = DEFAULT_ANALYST_PROMPT_PATH,
    analyst_lock_path: Path = DEFAULT_ANALYST_LOCK_PATH,
    repo_root: Path | None = None,
    analyst_provider: AnalystProvider | None = None,
    enable_analyst: bool | None = None,
    rate_limit_requests: int | None = None,
    rate_limit_window_seconds: float | None = None,
    analyst_rate_limit_requests: int | None = None,
    analyst_rate_limit_window_seconds: float | None = None,
    analyst_daily_cap: int | None = None,
) -> FastAPI:
    """Create configured FastAPI app with injectable analyst and rate limiters."""
    server_analyst_enabled = (
        enable_analyst if enable_analyst is not None else _is_analyst_env_enabled()
    )

    eff_analyst: AnalystProvider | None = None
    if server_analyst_enabled:
        if analyst_provider is not None:
            eff_analyst = analyst_provider
        else:
            cache_p = Path(os.getenv("ANALYST_CACHE_PATH", str(DEFAULT_ANALYST_CACHE_PATH)))
            eff_analyst = build_default_analyst(prompt_path=prompt_path, cache_path=cache_p)

    service = URLAnalyzerService.from_locked_configs(
        rules_path=rules_path,
        rules_lock_path=rules_lock_path,
        prompt_path=prompt_path,
        analyst_lock_path=analyst_lock_path,
        repo_root=repo_root,
        analyst=eff_analyst,
        max_url_length=MAX_URL_LENGTH,
        analyst_daily_cap=analyst_daily_cap,
    )

    max_req = (
        rate_limit_requests
        if rate_limit_requests is not None
        else int(os.getenv("RATE_LIMIT_REQUESTS", "60"))
    )
    win_sec = (
        rate_limit_window_seconds
        if rate_limit_window_seconds is not None
        else float(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
    )
    limiter = InMemoryRateLimiter(max_requests=max_req, window_seconds=win_sec)

    analyst_max_req = (
        analyst_rate_limit_requests
        if analyst_rate_limit_requests is not None
        else int(os.getenv("ANALYST_RATE_LIMIT_REQUESTS", "10"))
    )
    analyst_win_sec = (
        analyst_rate_limit_window_seconds
        if analyst_rate_limit_window_seconds is not None
        else float(os.getenv("ANALYST_RATE_LIMIT_WINDOW_SECONDS", "60"))
    )
    analyst_limiter = InMemoryRateLimiter(max_requests=analyst_max_req, window_seconds=analyst_win_sec)

    fastapi_app = FastAPI(
        title="Malicious URL Pattern Analyzer",
        version="0.1.0",
        description="Lexical URL threat analysis API powered by rules-v3-frozen and optional AI triage.",
    )
    fastapi_app.state.service = service
    fastapi_app.state.analyst_enabled = server_analyst_enabled
    fastapi_app.state.rate_limiter = limiter
    fastapi_app.state.analyst_rate_limiter = analyst_limiter

    @fastapi_app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        sanitized_errors = []
        for err in exc.errors():
            cleaned_err = dict(err)
            if isinstance(cleaned_err.get("input"), str):
                cleaned_err["input"] = sanitize_url_for_log(cleaned_err["input"])
            elif isinstance(cleaned_err.get("input"), dict):
                raw_dict = dict(cleaned_err["input"])
                if isinstance(raw_dict.get("url"), str):
                    raw_dict["url"] = sanitize_url_for_log(raw_dict["url"])
                cleaned_err["input"] = raw_dict
            sanitized_errors.append(cleaned_err)
        return JSONResponse(status_code=422, content={"detail": sanitized_errors})

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            rules_version=service.versions.rules_version,
            rules_lock_sha256=service.versions.rules_lock_sha256,
            analyst_lock_sha256=service.versions.analyst_lock_sha256,
            git_commit=service.versions.git_commit,
            analyst_enabled=server_analyst_enabled,
        )

    @fastapi_app.post("/analyze", response_model=AnalysisResult)
    def analyze(payload: AnalyzeRequest, request: Request) -> AnalysisResult:
        client_ip = request.client.host if request.client and request.client.host else "unknown"
        if not limiter.allow(client_ip):
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded for client IP. Retry shortly.",
            )

        # Analyst is disabled unless ENABLE_ANALYST=1 and GEMINI_API_KEY is set,
        # and even then only invoked on band == "borderline".
        want_analyst = bool(
            server_analyst_enabled and eff_analyst is not None and payload.analyst is not False
        )

        def _enforce_analyst_rate_limit() -> None:
            if not analyst_limiter.allow(client_ip):
                raise HTTPException(
                    status_code=429,
                    detail="Analyst rate limit exceeded for client IP. Retry shortly.",
                )

        try:
            result = service.analyze(
                payload.url,
                use_analyst=want_analyst,
                require_analyst=False,
                before_borderline_analyst=_enforce_analyst_rate_limit,
            )
        except ValueError as exc:
            logger.warning(
                "Rejected invalid analyze input client=%s url=%s",
                client_ip,
                sanitize_url_for_log(payload.url),
            )
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        logger.info(
            "Analyzed client=%s url=%s score=%d band=%s analyst=%s",
            client_ip,
            result.url,
            result.score,
            result.band,
            result.analyst.verdict if result.analyst is not None else "disabled",
        )
        return result

    return fastapi_app


try:
    app = create_app()
except Exception as exc:
    print(f"FATAL: url-analyzer API startup failed: {exc}", file=sys.stderr, flush=True)
    raise SystemExit(1) from exc
