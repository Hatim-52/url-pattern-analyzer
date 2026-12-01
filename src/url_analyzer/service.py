"""Phase 8 unified lexical URL analysis service (rules-v3-frozen + optional injected analyst).

Security invariants:
- Never fetches, resolves DNS for, or connects to analyzed URLs.
- Refangs incoming URLs strictly in memory; every serialized output and log uses ``defang_url``.
- Enforces input length caps and http/https-only scheme validation.
- Zero ``eval``, ``exec``, or ``subprocess`` in the analysis path.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal, Mapping, Protocol
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from url_analyzer.analyst import (
    ANALYST_MAX_OUTPUT_TOKENS,
    ANALYST_TEMPERATURE,
    AnalystCache,
    AnalystVerdict,
    AttackVectorLiteral,
    BorderlineAnalyst,
    DEFAULT_ANALYST_CACHE_PATH,
    DEFAULT_ANALYST_LOCK_PATH,
    DEFAULT_ANALYST_PROMPT_PATH,
    VerdictLiteral,
    compute_url_sha256,
    verify_analyst_lock,
)
from url_analyzer.defang import defang_url, refang_url
from url_analyzer.llm_client import GeminiClient
from url_analyzer.rule_engine import RuleEngine, verify_rules_lock

MAX_URL_LENGTH = 2048
DEFAULT_ANALYST_DAILY_CAP = 50
AI_VERDICT_LABEL: Literal["AI-generated, unverified"] = "AI-generated, unverified"
BandLiteral = Literal["clear", "borderline", "flagged"]

DEFAULT_RULES_PATH = Path("configs/rules.yaml")
DEFAULT_RULES_LOCK_PATH = Path("configs/rules.lock")


class AnalystDisabledError(RuntimeError):
    """Raised when the caller requires the Tier-2 AI analyst but it is not enabled/configured."""


class RuleHit(BaseModel):
    """Single triggered deterministic rule contributing to score."""

    id: str
    reason: str
    weight: int
    status: Literal["measured", "prior_only"] = "measured"


class AnalystAssessment(BaseModel):
    """Tier-2 LLM analyst assessment strictly bounded to schema and labeled unverified."""

    label: Literal["AI-generated, unverified"] = AI_VERDICT_LABEL
    verdict: VerdictLiteral
    attack_vector: AttackVectorLiteral
    reasoning: str
    safety_blocked: bool = False


class VersionsInfo(BaseModel):
    """Cryptographic lock metadata for deployed rules and optional analyst artifacts."""

    rules_version: int
    rules_lock_sha256: str
    analyst_lock_sha256: str | None = None
    git_commit: str | None = None


class AnalysisResult(BaseModel):
    """Structured analysis response emitted by CLI and FastAPI."""

    url: str = Field(description="Canonical defanged URL (never live).")
    score: int = Field(ge=0, le=100)
    band: BandLiteral
    triggered_rules: list[RuleHit]
    analyst: AnalystAssessment | None = None
    analyst_note: str | None = None
    versions: VersionsInfo


class AnalystProvider(Protocol):
    """Interface for an injectable Tier-2 URL analyst (real Gemini or mock)."""

    def evaluate(
        self,
        url_defanged: str,
        tier1_result: Mapping[str, object],
    ) -> AnalystAssessment:
        """Evaluate a defanged URL + Tier-1 result within strict Pydantic bounds."""


class DefaultBorderlineAnalyst:
    """Adapter wrapping ``BorderlineAnalyst`` behind ``AnalystProvider``."""

    def __init__(self, inner: BorderlineAnalyst) -> None:
        self._inner = inner

    def evaluate(
        self,
        url_defanged: str,
        tier1_result: Mapping[str, object],
    ) -> AnalystAssessment:
        verdict_obj, meta = self._inner.evaluate_url(url_defanged, tier1_result)
        if not isinstance(verdict_obj, AnalystVerdict):
            verdict_obj = AnalystVerdict.model_validate(verdict_obj)
        return AnalystAssessment(
            label=AI_VERDICT_LABEL,
            verdict=verdict_obj.verdict,
            attack_vector=verdict_obj.attack_vector,
            reasoning=verdict_obj.reasoning,
            safety_blocked=bool(meta.get("safety_blocked", False)),
        )


def sanitize_url_for_log(raw_url: str, max_chars: int = 256) -> str:
    """Defang URL and strip control characters so logs never contain live links or log injections."""
    cleaned = "".join(ch if ch >= " " else " " for ch in raw_url).strip()
    defanged = defang_url(cleaned)
    return defanged[:max_chars] + ("..." if len(defanged) > max_chars else "")


def validate_and_normalize_url(
    raw_url: str,
    *,
    max_length: int = MAX_URL_LENGTH,
) -> tuple[str, str]:
    """Validate URL length and scheme; refang only in memory, returning ``(refanged, defanged)``."""
    if not isinstance(raw_url, str):
        raise ValueError("URL must be a string.")
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("URL must not be empty.")
    if len(cleaned) > max_length:
        raise ValueError(f"URL exceeds maximum allowed length of {max_length} characters (got {len(cleaned)}).")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("URL contains disallowed control characters or newlines.")

    refanged = refang_url(cleaned)
    if len(refanged) > max_length:
        raise ValueError(f"Normalized URL exceeds maximum allowed length of {max_length} characters.")
    if "://" not in refanged:
        raise ValueError("Invalid URL: missing scheme (expected http:// or https://).")

    scheme_raw, rest = refanged.split("://", 1)
    scheme = scheme_raw.strip().lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme {scheme!r}: only http and https URLs are supported.")

    # Validate non-empty host without trusting urlsplit's strict IPv6 bracket errors on odd paths.
    authority = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    host_part = authority.rsplit("@", 1)[-1]
    if not host_part:
        raise ValueError("Invalid URL: missing host.")
    if ":" in host_part and not host_part.startswith("["):
        host_only, _, port_str = host_part.rpartition(":")
        if not host_only or (port_str and not port_str.isdigit()):
            raise ValueError("Invalid URL host/port format.")
    try:
        sp = urlsplit(refanged)
        if not sp.hostname:
            raise ValueError("Invalid URL: missing hostname.")
    except ValueError as exc:
        if "Invalid IPv6 URL" not in str(exc):
            raise ValueError(f"Malformed URL: {exc}") from exc

    canonical_refanged = f"{scheme}://{rest}"
    canonical_defanged = defang_url(canonical_refanged)
    return canonical_refanged, canonical_defanged


def decision_to_band(decision: str) -> BandLiteral:
    """Map rule-engine decision (``benign|borderline|malicious``) to Phase 8 ``clear|borderline|flagged``."""
    mapping: dict[str, BandLiteral] = {
        "benign": "clear",
        "borderline": "borderline",
        "malicious": "flagged",
    }
    if decision not in mapping:
        raise ValueError(f"Unexpected Tier-1 decision: {decision!r}")
    return mapping[decision]


def load_versions_info(
    *,
    rules_path: Path = DEFAULT_RULES_PATH,
    rules_lock_path: Path = DEFAULT_RULES_LOCK_PATH,
    prompt_path: Path = DEFAULT_ANALYST_PROMPT_PATH,
    analyst_lock_path: Path = DEFAULT_ANALYST_LOCK_PATH,
    repo_root: Path | None = None,
) -> VersionsInfo:
    """Verify and return deployed rules lock SHA-256 and optional analyst lock SHA-256 (no .git needed)."""
    rules_lock = verify_rules_lock(
        rules_path,
        rules_lock_path,
        repo_root=repo_root,
        check_git=False,
    )
    analyst_lock_sha: str | None = None
    if analyst_lock_path.exists() and prompt_path.exists():
        alock = verify_analyst_lock(
            prompt_path=prompt_path,
            lock_path=analyst_lock_path,
            rules_path=rules_path,
            rules_lock_path=rules_lock_path,
            repo_root=repo_root,
            verify_git=False,
        )
        analyst_lock_sha = str(alock.get("lock_sha256", "")) or None
    elif analyst_lock_path.exists():
        raw = json.loads(analyst_lock_path.read_text(encoding="utf-8"))
        analyst_lock_sha = str(raw.get("lock_sha256", "")) or None

    git_commit = os.getenv("APP_GIT_COMMIT", "").strip() or str(rules_lock.get("git_commit", "")).strip() or None
    return VersionsInfo(
        rules_version=int(rules_lock["rules_version"]),
        rules_lock_sha256=str(rules_lock["lock_sha256"]),
        analyst_lock_sha256=analyst_lock_sha,
        git_commit=git_commit,
    )


def build_default_analyst(
    *,
    prompt_path: Path = DEFAULT_ANALYST_PROMPT_PATH,
    cache_path: Path | None = DEFAULT_ANALYST_CACHE_PATH,
    model: str | None = None,
) -> DefaultBorderlineAnalyst:
    """Instantiate the real Gemini-backed Tier-2 analyst (requires ``GEMINI_API_KEY``)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise AnalystDisabledError(
            "Tier-2 analyst requested, but GEMINI_API_KEY is not set in the environment."
        )
    client = GeminiClient(
        api_key=api_key,
        model=model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        max_output_tokens=ANALYST_MAX_OUTPUT_TOKENS,
    )
    cache = AnalystCache(cache_path) if cache_path is not None else None
    inner = BorderlineAnalyst(
        prompt_path=prompt_path,
        llm_client=client,
        cache=cache,
        temperature=ANALYST_TEMPERATURE,
        max_output_tokens=ANALYST_MAX_OUTPUT_TOKENS,
    )
    return DefaultBorderlineAnalyst(inner)


class URLAnalyzerService:
    """Lexical analyzer combining frozen Tier-1 rules with an optional injected Tier-2 analyst."""

    def __init__(
        self,
        *,
        engine: RuleEngine,
        versions: VersionsInfo,
        analyst: AnalystProvider | None = None,
        max_url_length: int = MAX_URL_LENGTH,
        analyst_daily_cap: int | None = None,
    ) -> None:
        self.engine = engine
        self.versions = versions
        self.analyst = analyst
        self.max_url_length = max_url_length
        env_cap = os.getenv("ANALYST_DAILY_CAP", "").strip()
        self.analyst_daily_cap = (
            analyst_daily_cap
            if analyst_daily_cap is not None
            else (int(env_cap) if env_cap else DEFAULT_ANALYST_DAILY_CAP)
        )
        self._state_lock = threading.Lock()
        self._url_response_cache: dict[str, AnalystAssessment] = {}
        self._quota_date: str = ""
        self._quota_used: int = 0

    @classmethod
    def from_locked_configs(
        cls,
        *,
        rules_path: Path = DEFAULT_RULES_PATH,
        rules_lock_path: Path = DEFAULT_RULES_LOCK_PATH,
        prompt_path: Path = DEFAULT_ANALYST_PROMPT_PATH,
        analyst_lock_path: Path = DEFAULT_ANALYST_LOCK_PATH,
        repo_root: Path | None = None,
        analyst: AnalystProvider | None = None,
        max_url_length: int = MAX_URL_LENGTH,
        analyst_daily_cap: int | None = None,
    ) -> "URLAnalyzerService":
        versions = load_versions_info(
            rules_path=rules_path,
            rules_lock_path=rules_lock_path,
            prompt_path=prompt_path,
            analyst_lock_path=analyst_lock_path,
            repo_root=repo_root,
        )
        engine = RuleEngine.from_locked(
            rules_path,
            rules_lock_path,
            repo_root=repo_root,
            check_git=False,
        )
        return cls(
            engine=engine,
            versions=versions,
            analyst=analyst,
            max_url_length=max_url_length,
            analyst_daily_cap=analyst_daily_cap,
        )

    def _run_borderline_analyst(
        self,
        defanged: str,
        t1: Mapping[str, object],
    ) -> tuple[AnalystAssessment | None, str | None]:
        """Run URL-hash cached, daily-quota-capped analyst (never called outside borderline)."""
        if self.analyst is None:
            return None, None
        url_hash = compute_url_sha256(defanged)
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        with self._state_lock:
            cached = self._url_response_cache.get(url_hash)
            if cached is not None:
                return cached, "cached"
            if self._quota_date != today:
                self._quota_date = today
                self._quota_used = 0
            if self._quota_used >= self.analyst_daily_cap:
                return None, f"Daily analyst quota reached ({self.analyst_daily_cap}/day); quota exceeded."
            self._quota_used += 1

        try:
            assessment = self.analyst.evaluate(defanged, t1)
        except Exception:
            with self._state_lock:
                if self._quota_date == today and self._quota_used > 0:
                    self._quota_used -= 1
            raise

        with self._state_lock:
            self._url_response_cache[url_hash] = assessment
        return assessment, None

    def is_analyst_cached(self, raw_url: str) -> bool:
        """Return True iff the normalized defanged URL already has a cached analyst response."""
        _, defanged = validate_and_normalize_url(raw_url, max_length=self.max_url_length)
        url_hash = compute_url_sha256(defanged)
        with self._state_lock:
            return url_hash in self._url_response_cache

    def analyze(
        self,
        raw_url: str,
        *,
        use_analyst: bool = False,
        require_analyst: bool = False,
        before_borderline_analyst: Callable[[], None] | None = None,
    ) -> AnalysisResult:
        """Analyze a URL lexically; invoke Tier-2 analyst strictly on ``borderline`` band only."""
        refanged, defanged = validate_and_normalize_url(raw_url, max_length=self.max_url_length)
        t1 = self.engine.score(refanged)
        score = int(t1["headline_score"])  # type: ignore[arg-type]
        band = decision_to_band(str(t1["headline_decision"]))

        hits = [
            RuleHit(
                id=str(item["id"]),
                reason=str(item["reason"]),
                weight=int(item["weight"]),
                status="measured",
            )
            for item in t1["headline_triggered_rules"]  # type: ignore[attr-defined]
        ]

        analyst_out: AnalystAssessment | None = None
        analyst_note: str | None = None
        if use_analyst:
            if self.analyst is None:
                if require_analyst:
                    raise AnalystDisabledError(
                        "Tier-2 analyst requested (--analyst), but no analyst provider is configured."
                    )
            elif band != "borderline":
                analyst_note = f"Analyst skipped: reserved for borderline [40, 70) URLs (band={band})."
            else:
                if before_borderline_analyst is not None:
                    before_borderline_analyst()
                analyst_out, analyst_note = self._run_borderline_analyst(defanged, t1)

        return AnalysisResult(
            url=defanged,
            score=score,
            band=band,
            triggered_rules=hits,
            analyst=analyst_out,
            analyst_note=analyst_note,
            versions=self.versions,
        )
