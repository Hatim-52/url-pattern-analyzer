"""Phase 5 deterministic, explainable YAML rule engine (no LLM, no network).

Evaluates extracted lexical features against declarative rules defined in
``configs/rules.yaml``. Produces:
- ``headline`` score (sum of triggered ``measured`` rule weights, capped at 100)
- ``full`` score (sum of triggered ``measured`` + ``prior_only`` rule weights, capped at 100)
- human-readable triggered rule reasons
- optional SHA-256 integrity verification against ``configs/rules.lock``
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Mapping

import yaml
from pydantic import BaseModel, Field, model_validator

from url_analyzer.defang import defang_url
from url_analyzer.features import extract_features

RuleStatusLiteral = Literal["measured", "prior_only"]
RuleMatchLiteral = Literal["all", "any", "first_and_any_rest"]

_DISALLOWED_RULE_TERMS: frozenset[str] = frozenset(
    {
        "allowlist",
        "whitelist",
        "https_only",
        "is_https",
        "deep_path",
        "mixed_case",
        "popularity",
        "domain_rank",
        "tranco_rank",
    }
)


class RuleDefinition(BaseModel):
    """Single declarative lexical scoring rule."""

    id: str = Field(min_length=2)
    description: str = Field(min_length=5)
    weight: int = Field(ge=0, le=100)
    reason: str = Field(min_length=5)
    features: list[str] = Field(min_length=1)
    match: RuleMatchLiteral = "all"
    status: RuleStatusLiteral
    enabled: bool = True

    @model_validator(mode="before")
    @classmethod
    def _normalize_single_feature_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "features" not in data and "feature" in data:
            patched = dict(data)
            val = patched.pop("feature")
            patched["features"] = val if isinstance(val, list) else [val]
            return patched
        return data

    @model_validator(mode="after")
    def _forbid_allowlist_and_negative_patterns(self) -> "RuleDefinition":
        if self.weight < 0:
            raise ValueError(f"Negative weights are forbidden (rule {self.id!r}: {self.weight}).")
        check_text = f"{self.id} {self.description} {' '.join(self.features)}".lower()
        for bad in _DISALLOWED_RULE_TERMS:
            if bad in check_text:
                raise ValueError(f"Forbidden allowlist/skew term {bad!r} in rule {self.id!r}.")
        return self


class RulesConfig(BaseModel):
    """Top-level YAML rules schema with threshold and borderline band metadata."""

    version: int = Field(default=1, ge=1)
    seed: int = 42
    flag_threshold: int = Field(ge=1, le=100)
    borderline_low: int = Field(default=40, ge=0, le=100)
    borderline_high: int = Field(default=70, ge=1, le=100)
    rules: list[RuleDefinition] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_consistency(self) -> "RulesConfig":
        if self.borderline_low >= self.borderline_high:
            raise ValueError("borderline_low must be < borderline_high.")
        if self.flag_threshold < self.borderline_low:
            raise ValueError("flag_threshold must be >= borderline_low.")
        seen_ids: set[str] = set()
        for rule in self.rules:
            if rule.id in seen_ids:
                raise ValueError(f"Duplicate rule id: {rule.id!r}")
            seen_ids.add(rule.id)
        return self


def matches_rule(rule: RuleDefinition, extracted_features: Mapping[str, object]) -> bool:
    """Evaluate a declarative RuleDefinition against extracted lexical feature values."""
    vals = [bool(extracted_features.get(fname, False)) for fname in rule.features]
    if not vals:
        return False
    if rule.match == "all":
        return all(vals)
    if rule.match == "any":
        return any(vals)
    if rule.match == "first_and_any_rest":
        return bool(vals[0]) and any(vals[1:])
    raise ValueError(f"Unsupported rule match mode: {rule.match}")


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of raw file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rules_lock(
    rules_path: Path,
    lock_path: Path,
    *,
    seed: int | None = None,
) -> dict[str, object]:
    """Write SHA-256 and seed lock metadata for frozen Phase 6 evaluation."""
    cfg = RuleEngine.from_yaml(rules_path).config
    eff_seed = cfg.seed if seed is None else seed
    lock_payload: dict[str, object] = {
        "rules_file": str(rules_path.as_posix()),
        "sha256": compute_file_sha256(rules_path),
        "seed": eff_seed,
        "flag_threshold": cfg.flag_threshold,
        "borderline_low": cfg.borderline_low,
        "borderline_high": cfg.borderline_high,
        "measured_rules": sum(1 for r in cfg.rules if r.enabled and r.status == "measured"),
        "prior_only_rules": sum(1 for r in cfg.rules if r.enabled and r.status == "prior_only"),
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock_payload, indent=2) + "\n", encoding="utf-8")
    return lock_payload


def verify_rules_lock(rules_path: Path, lock_path: Path) -> dict[str, object]:
    """Verify ``rules_path`` SHA-256 matches ``lock_path``; raise ValueError on mismatch."""
    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    actual_sha = compute_file_sha256(rules_path)
    expected_sha = str(lock_data.get("sha256", ""))
    if actual_sha != expected_sha:
        raise ValueError(
            f"Rules integrity check failed for {rules_path}: "
            f"expected sha256={expected_sha}, got {actual_sha}"
        )
    return lock_data


class RuleEngine:
    """Deterministic scoring engine evaluating URLs under frozen or configured YAML rules."""

    def __init__(self, config: RulesConfig) -> None:
        self.config = config
        self._enabled_rules = [r for r in config.rules if r.enabled]

    @classmethod
    def from_yaml(cls, path: Path) -> "RuleEngine":
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(RulesConfig.model_validate(raw))

    @classmethod
    def from_locked(cls, rules_path: Path, lock_path: Path) -> "RuleEngine":
        verify_rules_lock(rules_path, lock_path)
        return cls.from_yaml(rules_path)

    def classify_score(self, score_value: int) -> Literal["malicious", "borderline", "benign"]:
        if score_value >= self.config.flag_threshold:
            return "malicious"
        if score_value >= self.config.borderline_low:
            return "borderline"
        return "benign"

    def score_features(self, extracted_features: Mapping[str, object], url: str = "") -> dict[str, object]:
        """Score pre-extracted feature values without re-parsing the URL."""
        triggered_all: list[RuleDefinition] = [
            rule for rule in self._enabled_rules if matches_rule(rule, extracted_features)
        ]
        triggered_all.sort(key=lambda r: (-r.weight, r.status != "measured", r.id))

        measured_triggered = [r for r in triggered_all if r.status == "measured"]
        prior_triggered = [r for r in triggered_all if r.status == "prior_only"]

        headline_score = min(100, sum(r.weight for r in measured_triggered))
        full_score = min(100, headline_score + sum(r.weight for r in prior_triggered))

        return {
            "url": defang_url(url) if url else "",
            "score": headline_score,
            "headline_score": headline_score,
            "full_score": full_score,
            "decision": self.classify_score(headline_score),
            "headline_decision": self.classify_score(headline_score),
            "full_decision": self.classify_score(full_score),
            "triggered_rules": [
                {
                    "id": r.id,
                    "reason": r.reason,
                    "weight": r.weight,
                    "status": r.status,
                }
                for r in triggered_all
            ],
            "headline_triggered_rules": [
                {"id": r.id, "reason": r.reason, "weight": r.weight}
                for r in measured_triggered
            ],
            "prior_triggered_rules": [
                {"id": r.id, "reason": r.reason, "weight": r.weight}
                for r in prior_triggered
            ],
        }

    def score(self, url: str) -> dict[str, object]:
        """Score a raw or defanged URL lexically (never fetches or visits URL)."""
        feats = extract_features(url)
        return self.score_features(feats, url=url)
