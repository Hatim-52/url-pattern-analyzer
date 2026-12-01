"""Audit analyst prompt text against literal train domains, path segments, and query keys."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
from urllib.parse import parse_qs, urlsplit

import tldextract

from url_analyzer.defang import refang_url
from url_analyzer.discovery import APPROVED_REGEX_BRANDS

_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)

_CODESPAN_RE = re.compile(r"`([^`\n]+)`")
_DQUOTE_RE = re.compile(r'"([^"\n]+)"')
_SQUOTE_RE = re.compile(r"(?<![A-Za-z0-9_])'([^'\n]{5,})'(?![A-Za-z0-9_])")
_PLACEHOLDER_RE = re.compile(r"<[^>\n]+>")

# Explicitly named generic keyword categories (each strictly <= 15 terms).
APPROVED_GENERIC_CATEGORIES: dict[str, frozenset[str]] = {
    "hosting_platform_domains": frozenset(
        {
            "pages.dev",
            "vercel.app",
            "netlify.app",
            "web.app",
            "firebaseapp.com",
            "herokuapp.com",
            "github.io",
            "azurewebsites.net",
            "square.site",
            "workers.dev",
            "glitch.me",
            "r2.dev",
        }
    ),
    "high_abuse_tlds_sample": frozenset(
        {
            "cfd",
            "top",
            "sbs",
            "xyz",
            "live",
            "click",
            "shop",
            "club",
            "space",
            "cyou",
            "bond",
            "site",
            "online",
            "icu",
            "work",
        }
    ),
    "analyst_schema_and_rule_fields": frozenset(
        {
            "verdict",
            "malicious",
            "benign",
            "uncertain",
            "attack_vector",
            "reasoning",
            "headline_score",
            "triggered_rules_json",
            "escaped_defanged_url",
            "target_url",
            "tier1_signals",
            "brand_mismatch",
            "suspicious_tld",
            "base64_chunk",
            "ip_host",
        }
    ),
    "analyst_attack_vectors_and_rules": frozenset(
        {
            "phishing",
            "malware_delivery",
            "credential_harvesting",
            "brand_impersonation",
            "platform_abuse",
            "obfuscation",
            "redirect_abuse",
            "embedded_domain",
            "brand_typosquat",
            "long_hex_segment",
            "https",
            "hxxps",
            "oauth",
            "openid",
        }
    ),
}


def load_approved_brands(brands_path: Path = Path("configs/lists/brands.json")) -> frozenset[str]:
    """Load approved brand stems/official tokens from discovery + ``configs/lists/brands.json``."""
    brands = set(APPROVED_REGEX_BRANDS)
    if brands_path.exists():
        data = json.loads(brands_path.read_text(encoding="utf-8"))
        for stem in data.get("target_brand_stems", []):
            brands.add(str(stem).strip().lower())
        for stem, aliases in data.get("brand_official_domains", {}).items():
            brands.add(str(stem).strip().lower())
            for alias in aliases:
                brands.add(str(alias).strip().lower())
    return frozenset(brands)


def load_approved_generic_tokens(
    lure_keywords_path: Path = Path("configs/lists/credential_lure_keywords.json"),
) -> tuple[frozenset[str], dict[str, frozenset[str]]]:
    """Return all approved generic tokens plus named categories (all <= 15 terms)."""
    categories: dict[str, frozenset[str]] = dict(APPROVED_GENERIC_CATEGORIES)
    if lure_keywords_path.exists():
        data = json.loads(lure_keywords_path.read_text(encoding="utf-8"))
        lure_terms = frozenset(str(t).strip().lower() for t in data.get("credential_lure_keywords", []) if str(t).strip())
        if len(lure_terms) > 15:
            raise ValueError(f"credential_lure_keywords exceeds 15-term cap ({len(lure_terms)}).")
        categories["credential_lure_keywords"] = lure_terms

    for cat_name, terms in categories.items():
        if len(terms) > 15:
            raise ValueError(f"Generic keyword category {cat_name!r} exceeds max 15 terms ({len(terms)}).")

    merged = set()
    for terms in categories.values():
        merged.update(terms)
    return frozenset(merged), categories


@dataclass(frozen=True)
class PromptLiteralViolation:
    """One disallowed prompt literal (>= 5 chars) matching train data."""

    raw_literal: str
    matched_token: str
    matched_in: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_literal": self.raw_literal,
            "matched_token": self.matched_token,
            "matched_in": list(self.matched_in),
        }


def extract_prompt_literals(prompt_text: str) -> list[str]:
    """Extract all Markdown code-spans and quoted literals from a prompt template."""
    found: list[str] = []
    seen: set[str] = set()
    for pattern in (_CODESPAN_RE, _DQUOTE_RE, _SQUOTE_RE):
        for m in pattern.finditer(prompt_text):
            val = m.group(1).strip()
            if val and val not in seen:
                seen.add(val)
                found.append(val)
    return found


def _expand_candidate_tokens(raw_literal: str) -> list[str]:
    """Normalize a code-span/quoted literal and split into candidate tokens (>= 5 chars)."""
    refanged = refang_url(raw_literal).lower().strip()
    # Strip template placeholders like <hex>, <slug> cleanly without erasing surrounding tokens
    without_placeholders = _PLACEHOLDER_RE.sub(" ", refanged)
    # Remove curly template placeholders such as {headline_score}
    without_braces = re.sub(r"\{[a-z0-9_]+\}", " ", without_placeholders)
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        cleaned = tok.strip(" /?&=:.,;'\"()[]")
        if len(cleaned) >= 5 and cleaned not in seen:
            seen.add(cleaned)
            candidates.append(cleaned)

    _add(without_braces)
    for part in re.split(r"[\s/?&=,:;|]+", without_braces):
        _add(part)
        # Check domain-style label boundaries too
        for label in part.split("."):
            _add(label)
    return candidates


def collect_train_literal_sets(train_path: Path) -> dict[str, set[str]]:
    """Collect registered domains, path segments, and query keys present in ``train.jsonl``."""
    registered_domains: set[str] = set()
    path_segments: set[str] = set()
    query_keys: set[str] = set()

    with train_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            rd = refang_url(str(row.get("registered_domain", ""))).strip().lower()
            if rd:
                registered_domains.add(rd)
            raw_url = refang_url(str(row.get("url", ""))).strip()
            if not raw_url:
                continue
            try:
                sp = urlsplit(raw_url)
                host = (sp.hostname or "").lower()
                path = sp.path.lower()
                query = sp.query.lower()
            except ValueError:
                rest = raw_url.split("://", 1)[-1]
                host = rest.split("/", 1)[0].split("?", 1)[0].split(":", 1)[0].lower()
                after_host = rest[len(host) :]
                path = after_host.split("?", 1)[0].lower()
                query = after_host.split("?", 1)[1].lower() if "?" in after_host else ""

            if host:
                ext = _EXTRACTOR(host)
                if ext.domain and ext.suffix:
                    registered_domains.add(f"{ext.domain}.{ext.suffix}".lower())
                elif "." not in host:
                    registered_domains.add(host)

            for seg in path.split("/"):
                s = seg.strip()
                if len(s) >= 5:
                    path_segments.add(s)

            if query:
                for key in parse_qs(query, keep_blank_values=True):
                    k = key.strip().lower()
                    if len(k) >= 5:
                        query_keys.add(k)

    return {
        "registered_domains": registered_domains,
        "path_segments": path_segments,
        "query_keys": query_keys,
    }


def check_prompt_against_train_literals(
    *,
    prompt_path: Path,
    train_path: Path,
    brands_path: Path = Path("configs/lists/brands.json"),
    lure_keywords_path: Path = Path("configs/lists/credential_lure_keywords.json"),
) -> dict[str, object]:
    """Audit prompt code-spans & quoted literals (>= 5 chars) against train domains/paths/query keys."""
    prompt_text = prompt_path.read_text(encoding="utf-8")
    literals = extract_prompt_literals(prompt_text)
    train_sets = collect_train_literal_sets(train_path)
    approved_brands = load_approved_brands(brands_path)
    approved_generic, categories = load_approved_generic_tokens(lure_keywords_path)
    approved = approved_brands | approved_generic

    violations: list[PromptLiteralViolation] = []
    seen_pairs: set[tuple[str, str]] = set()

    for raw_lit in literals:
        for cand in _expand_candidate_tokens(raw_lit):
            if cand in approved:
                continue
            matched_in: list[str] = []
            if cand in train_sets["registered_domains"]:
                matched_in.append("registered_domain")
            if cand in train_sets["path_segments"]:
                matched_in.append("path_segment")
            if cand in train_sets["query_keys"]:
                matched_in.append("query_key")
            if matched_in and (raw_lit, cand) not in seen_pairs:
                seen_pairs.add((raw_lit, cand))
                violations.append(
                    PromptLiteralViolation(
                        raw_literal=raw_lit,
                        matched_token=cand,
                        matched_in=tuple(matched_in),
                    )
                )

    return {
        "prompt_path": prompt_path.as_posix(),
        "train_path": train_path.as_posix(),
        "extracted_literals_count": len(literals),
        "approved_generic_categories": {k: sorted(v) for k, v in categories.items()},
        "violations_count": len(violations),
        "violations": [v.to_dict() for v in violations],
        "passed": len(violations) == 0,
    }


def assert_prompt_has_no_train_literals(
    *,
    prompt_path: Path,
    train_path: Path,
    brands_path: Path = Path("configs/lists/brands.json"),
    lure_keywords_path: Path = Path("configs/lists/credential_lure_keywords.json"),
) -> dict[str, object]:
    """Gate helper: raise ValueError if any prompt literal leaks train domains, paths, or query keys."""
    report = check_prompt_against_train_literals(
        prompt_path=prompt_path,
        train_path=train_path,
        brands_path=brands_path,
        lure_keywords_path=lure_keywords_path,
    )
    if not report["passed"]:
        details = "; ".join(
            f"{v['raw_literal']!r} -> {v['matched_token']!r} ({','.join(v['matched_in'])})"
            for v in report["violations"]  # type: ignore[attr-defined]
        )
        raise ValueError(f"Prompt literal audit failed for {prompt_path}: {details}")
    return report
