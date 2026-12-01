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
import subprocess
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
    conjunction: bool = False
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
        if self.conjunction and (len(self.features) < 2 or self.match == "any"):
            raise ValueError(
                f"Conjunction rule {self.id!r} must combine >= 2 independent signals with 'all' or 'first_and_any_rest'."
            )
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
            if self.version >= 3 and not rule.conjunction:
                if rule.weight > 60:
                    raise ValueError(
                        f"Rule {rule.id!r} weight {rule.weight} exceeds v3 single-rule cap of 60."
                    )
                if rule.weight >= self.flag_threshold:
                    raise ValueError(
                        f"Non-conjunction rule {rule.id!r} cannot reach flag_threshold {self.flag_threshold} alone."
                    )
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


def _infer_repo_root(rules_path: Path, lock_path: Path | None = None, *, allow_git: bool = True) -> Path:
    resolved = rules_path.resolve()
    if resolved.parent.name == "configs":
        return resolved.parent.parent
    if not allow_git:
        return resolved.parent
    probe_dir = (lock_path.resolve().parent if lock_path else resolved.parent)
    proc = subprocess.run(
        ["git", "-C", str(probe_dir), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return Path(proc.stdout.strip()).resolve()
    return resolved.parent


def _resolve_lock_targets(
    rules_path: Path,
    lock_path: Path,
    *,
    features_path: Path | None = None,
    lists_dir: Path | None = None,
    repo_root: Path | None = None,
    allow_git: bool = True,
) -> tuple[Path, Path, Path]:
    root = repo_root.resolve() if repo_root is not None else _infer_repo_root(rules_path, lock_path, allow_git=allow_git)
    feat = (features_path or (root / "src" / "url_analyzer" / "features.py")).resolve()
    lists = (lists_dir or (root / "configs" / "lists")).resolve()
    return root, feat, lists


def _collect_list_file_hashes(lists_dir: Path, repo_root: Path) -> dict[str, str]:
    if not lists_dir.exists() or not lists_dir.is_dir():
        raise ValueError(f"Lists directory missing: {lists_dir}")
    files = sorted(p for p in lists_dir.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"No list files found in {lists_dir}")
    hashes: dict[str, str] = {}
    resolved_lists = lists_dir.resolve()
    resolved_root = repo_root.resolve()
    for p in files:
        resolved_p = p.resolve()
        try:
            key = resolved_p.relative_to(resolved_root).as_posix()
        except ValueError:
            key = resolved_p.relative_to(resolved_lists).as_posix()
        hashes[key] = compute_file_sha256(resolved_p)
    return hashes


def _run_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _resolve_git_commit(repo_root: Path) -> str:
    proc = _run_git(repo_root, "rev-parse", "HEAD")
    if proc.returncode != 0 or not proc.stdout.strip():
        raise ValueError(f"Cannot resolve git HEAD commit in {repo_root}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _verify_git_commit_binding(repo_root: Path, expected_commit: str, lock_path: Path) -> None:
    if not expected_commit:
        raise ValueError("Rules lock missing git_commit.")
    exists_proc = _run_git(repo_root, "rev-parse", "--verify", f"{expected_commit}^{{commit}}")
    if exists_proc.returncode != 0:
        raise ValueError(f"Rules lock git_commit {expected_commit!r} does not exist in repo {repo_root}.")

    head_sha = _resolve_git_commit(repo_root)
    if head_sha == expected_commit:
        return

    parent_proc = _run_git(repo_root, "rev-parse", "--verify", "HEAD^")
    if parent_proc.returncode == 0 and parent_proc.stdout.strip() == expected_commit:
        diff_proc = _run_git(repo_root, "diff", "--name-only", expected_commit, "HEAD")
        if diff_proc.returncode == 0:
            changed = {line.strip().replace("\\", "/") for line in diff_proc.stdout.splitlines() if line.strip()}
            try:
                lock_rel = lock_path.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                lock_rel = lock_path.name
            if changed <= {lock_rel}:
                return

    raise ValueError(
        f"Git commit integrity check failed: rules.lock bound to {expected_commit}, current HEAD is {head_sha}."
    )


def _compute_canonical_lock_digest(
    *,
    lock_version: int,
    rules_version: int,
    rules_sha256: str,
    features_sha256: str,
    list_files: Mapping[str, str],
    thresholds: Mapping[str, int],
    seed: int,
    git_commit: str,
) -> str:
    canonical_obj = {
        "lock_version": lock_version,
        "rules_version": rules_version,
        "rules_sha256": rules_sha256,
        "features_sha256": features_sha256,
        "list_files": dict(sorted(list_files.items())),
        "thresholds": {
            "flag_threshold": int(thresholds["flag_threshold"]),
            "borderline_low": int(thresholds["borderline_low"]),
            "borderline_high": int(thresholds["borderline_high"]),
        },
        "seed": int(seed),
        "git_commit": str(git_commit),
    }
    encoded = json.dumps(canonical_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_rules_lock(
    rules_path: Path,
    lock_path: Path,
    *,
    features_path: Path | None = None,
    lists_dir: Path | None = None,
    repo_root: Path | None = None,
    seed: int | None = None,
    git_commit: str | None = None,
) -> dict[str, object]:
    """Write v2 lock hashing rules.yaml, features.py, all list files, thresholds, seed, and git commit."""
    root, feat_path, lists_path = _resolve_lock_targets(
        rules_path,
        lock_path,
        features_path=features_path,
        lists_dir=lists_dir,
        repo_root=repo_root,
    )
    if not feat_path.exists():
        raise ValueError(f"Features module missing for lock: {feat_path}")

    cfg = RuleEngine.from_yaml(rules_path).config
    eff_seed = cfg.seed if seed is None else seed
    if eff_seed != cfg.seed:
        raise ValueError(f"Requested lock seed {eff_seed} conflicts with rules.yaml seed {cfg.seed}.")

    rules_sha = compute_file_sha256(rules_path)
    features_sha = compute_file_sha256(feat_path)
    list_hashes = _collect_list_file_hashes(lists_path, root)
    eff_git_commit = git_commit if git_commit is not None else _resolve_git_commit(root)
    thresholds_obj = {
        "flag_threshold": cfg.flag_threshold,
        "borderline_low": cfg.borderline_low,
        "borderline_high": cfg.borderline_high,
    }
    lock_sha = _compute_canonical_lock_digest(
        lock_version=2,
        rules_version=cfg.version,
        rules_sha256=rules_sha,
        features_sha256=features_sha,
        list_files=list_hashes,
        thresholds=thresholds_obj,
        seed=eff_seed,
        git_commit=eff_git_commit,
    )

    try:
        rules_rel = rules_path.resolve().relative_to(root).as_posix()
    except ValueError:
        rules_rel = str(rules_path.as_posix())
    try:
        feat_rel = feat_path.relative_to(root).as_posix()
    except ValueError:
        feat_rel = str(feat_path.as_posix())
    try:
        lists_rel = lists_path.relative_to(root).as_posix()
    except ValueError:
        lists_rel = str(lists_path.as_posix())

    lock_payload: dict[str, object] = {
        "lock_version": 2,
        "rules_version": cfg.version,
        "rules_file": rules_rel,
        "sha256": rules_sha,
        "rules_sha256": rules_sha,
        "features_file": feat_rel,
        "features_sha256": features_sha,
        "list_files_dir": lists_rel,
        "list_files": list_hashes,
        "thresholds": thresholds_obj,
        "flag_threshold": cfg.flag_threshold,
        "borderline_low": cfg.borderline_low,
        "borderline_high": cfg.borderline_high,
        "seed": eff_seed,
        "git_commit": eff_git_commit,
        "measured_rules": sum(1 for r in cfg.rules if r.enabled and r.status == "measured"),
        "prior_only_rules": sum(1 for r in cfg.rules if r.enabled and r.status == "prior_only"),
        "lock_sha256": lock_sha,
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock_payload, indent=2) + "\n", encoding="utf-8")
    return lock_payload


def verify_rules_lock(
    rules_path: Path,
    lock_path: Path,
    *,
    features_path: Path | None = None,
    lists_dir: Path | None = None,
    repo_root: Path | None = None,
    check_git: bool | None = None,
    verify_git: bool = True,
) -> dict[str, object]:
    """Verify rules.yaml, features.py, list files, thresholds, seed, optional git commit, and lock digest."""
    eff_git = verify_git if check_git is None else check_git
    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    if int(lock_data.get("lock_version", 1)) < 2:
        raise ValueError(f"Unsupported or legacy lock_version in {lock_path}: expected >= 2")

    root, feat_path, lists_path = _resolve_lock_targets(
        rules_path,
        lock_path,
        features_path=features_path,
        lists_dir=lists_dir,
        repo_root=repo_root,
        allow_git=eff_git,
    )
    if not feat_path.exists():
        raise ValueError(f"Features file missing for lock verification: {feat_path}")

    actual_rules_sha = compute_file_sha256(rules_path)
    expected_rules_sha = str(lock_data.get("rules_sha256") or lock_data.get("sha256") or "")
    if actual_rules_sha != expected_rules_sha or str(lock_data.get("sha256", "")) != expected_rules_sha:
        raise ValueError(
            f"Rules integrity check failed for {rules_path}: "
            f"expected sha256={expected_rules_sha}, got {actual_rules_sha}"
        )

    cfg = RuleEngine.from_yaml(rules_path).config

    actual_feat_sha = compute_file_sha256(feat_path)
    expected_feat_sha = str(lock_data.get("features_sha256", ""))
    if actual_feat_sha != expected_feat_sha:
        raise ValueError(
            f"Features integrity check failed for {feat_path}: "
            f"expected features_sha256={expected_feat_sha}, got {actual_feat_sha}"
        )

    actual_list_hashes = _collect_list_file_hashes(lists_path, root)
    expected_list_hashes = lock_data.get("list_files")
    if not isinstance(expected_list_hashes, dict) or actual_list_hashes != expected_list_hashes:
        raise ValueError(
            f"List files integrity check failed in {lists_path}: "
            f"expected {sorted((expected_list_hashes or {}).keys())}, got {sorted(actual_list_hashes.keys())}"
        )

    actual_thresholds = {
        "flag_threshold": cfg.flag_threshold,
        "borderline_low": cfg.borderline_low,
        "borderline_high": cfg.borderline_high,
    }
    expected_thresholds = lock_data.get("thresholds")
    if (
        expected_thresholds != actual_thresholds
        or lock_data.get("flag_threshold") != cfg.flag_threshold
        or lock_data.get("borderline_low") != cfg.borderline_low
        or lock_data.get("borderline_high") != cfg.borderline_high
    ):
        raise ValueError(
            f"Thresholds integrity check failed: expected {expected_thresholds}, got {actual_thresholds}"
        )

    expected_seed = lock_data.get("seed")
    if expected_seed != cfg.seed:
        raise ValueError(f"Seed integrity check failed: expected {expected_seed!r}, got {cfg.seed!r}")

    expected_git_commit = str(lock_data.get("git_commit", ""))
    if eff_git:
        _verify_git_commit_binding(root, expected_git_commit, lock_path)

    expected_lock_digest = str(lock_data.get("lock_sha256", ""))
    actual_lock_digest = _compute_canonical_lock_digest(
        lock_version=int(lock_data["lock_version"]),
        rules_version=cfg.version,
        rules_sha256=actual_rules_sha,
        features_sha256=actual_feat_sha,
        list_files=actual_list_hashes,
        thresholds=actual_thresholds,
        seed=cfg.seed,
        git_commit=expected_git_commit,
    )
    if actual_lock_digest != expected_lock_digest or int(lock_data.get("rules_version", -1)) != cfg.version:
        raise ValueError(
            f"Lock digest check failed: expected lock_sha256={expected_lock_digest}, got {actual_lock_digest}"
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
    def from_locked(
        cls,
        rules_path: Path,
        lock_path: Path,
        *,
        features_path: Path | None = None,
        lists_dir: Path | None = None,
        repo_root: Path | None = None,
        check_git: bool | None = None,
        verify_git: bool = True,
    ) -> "RuleEngine":
        verify_rules_lock(
            rules_path,
            lock_path,
            features_path=features_path,
            lists_dir=lists_dir,
            repo_root=repo_root,
            check_git=check_git,
            verify_git=verify_git,
        )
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
