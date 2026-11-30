"""Dataset acquisition, normalization, Common Crawl benign URL collection, and splitting.

Security & hygiene invariants:
1. NEVER fetch or visit any URL contained inside threat feeds, Tranco, or Common Crawl.
   Only threat-feed endpoints and Common Crawl CDX index endpoints are contacted.
2. Split strictly by registered domain (using offline PSL via tldextract) so no
   registered domain appears across train, balanced test, and benign FPR pool.
3. Defang all stored URLs and domain labels (hxxp://, [.]).
"""

from __future__ import annotations

import csv
import gzip
import io
import ipaddress
import json
import os
import random
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import urlsplit, urlunsplit

import requests
import tldextract

from url_analyzer.cdx import (
    DEFAULT_CRAWL_ID,
    PLATFORM_HOSTED_DOMAINS,
    CommonCrawlCDXClient,
    extract_file_extension,
    is_executable_extension,
)
from url_analyzer.defang import defang_url, refang_url, sanitize_url_text

# Offline-only PSL extractor (zero runtime network calls).
_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)

FEED_URLS = {
    "openphish": "https://openphish.com/feed.txt",
    "threatview": "https://threatview.io/Downloads/URL-High-Confidence-Feed.txt",
    "phishing_db": "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-links-ACTIVE.txt",
    "tranco": "https://tranco-list.eu/top-1m.csv.zip",
    "phishtank": "https://data.phishtank.com/data/online-valid.csv.gz",
}

_ALLOWED_SCHEMES = {"http", "https", "ftp"}
_REQUEST_HEADERS = {"User-Agent": "url-pattern-analyzer-research/0.1 (lexical-only)"}
_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)
_HEX_WITH_DIGIT_RE = re.compile(r"(?<![a-z0-9])(?=[0-9a-f]*\d)[0-9a-f]{8,}(?![a-z0-9])", re.IGNORECASE)
_LONG_HEX_RE = re.compile(r"(?<![a-z0-9])[0-9a-f]{16,}(?![a-z0-9])", re.IGNORECASE)
_DIGITS_RE = re.compile(r"\d+")


@dataclass(frozen=True)
class UrlRecord:
    """Single URL dataset record."""

    url: str  # Refanged in memory during processing; defanged when serialized
    label: int  # 1 = malicious, 0 = benign
    source: str
    group_key: str  # Registered domain (or IP/host fallback) used for split isolation

    def to_dict(self) -> dict[str, str | int]:
        """Serialize with defanged URL and defanged domain group."""
        return {
            "url": defang_url(self.url),
            "label": self.label,
            "label_name": "malicious" if self.label == 1 else "benign",
            "source": self.source,
            "registered_domain": defang_url(self.group_key),
            "path_template": normalize_path_template(self.url),
            "host_shape": normalize_host_shape(self.url),
        }


def normalize_path_template(url: str) -> str:
    """Normalize a URL path into a canonical template by replacing UUIDs, hex hashes, and digits.

    Empty/root paths collapse to ``/``.
    """
    refanged = refang_url(url)
    path = (urlsplit(refanged).path or "").lower().rstrip("/")
    if not path:
        return "/"
    templated = _UUID_RE.sub("<UUID>", path)
    templated = _HEX_WITH_DIGIT_RE.sub("<HEX>", templated)
    templated = _LONG_HEX_RE.sub("<HEX>", templated)
    templated = _DIGITS_RE.sub("<NUM>", templated)
    return templated or "/"


def _template_cluster_key(rec: UrlRecord) -> str:
    """Cluster key for non-root path templates; root '/' remains per-domain."""
    tpl = normalize_path_template(rec.url)
    if tpl == "/":
        return f"__root__:{rec.group_key}"
    return tpl


def _shape_dns_label(label: str, *, is_subdomain: bool) -> str:
    parts = label.split("-")
    has_digit = any(ch.isdigit() for ch in label)
    collapse = has_digit or len(parts) >= 3 or (is_subdomain and label != "www")
    if not collapse:
        return label
    shaped: list[str] = []
    for part in parts:
        if re.fullmatch(r"\d+", part):
            shaped.append("<N>")
        elif re.fullmatch(r"[a-z]+", part):
            shaped.append("<W>")
        else:
            shaped.append(_DIGITS_RE.sub("<N>", part))
    return "-".join(shaped)


def normalize_host_shape(url: str) -> str:
    """Normalize a hostname into a structural shape (digits -> <N>, collapse word labels).

    IP literals keep their exact address prefix ``__ip__:<addr>`` so raw-IP feeds are not
    collapsed globally to 5 URLs. Ordinary single-word apex domains keep their word unless
    they carry digits, >=3 hyphenated segments, or non-www subdomains.
    """
    host = (urlsplit(refang_url(url)).hostname or "").strip().lower().rstrip(".")
    if not host:
        return ""
    try:
        ipaddress.ip_address(host.strip("[]"))
        return f"__ip__:{host}"
    except ValueError:
        pass
    ext = _EXTRACTOR(host)
    subs = [_shape_dns_label(lbl, is_subdomain=True) for lbl in ext.subdomain.split(".") if lbl]
    dom = _shape_dns_label(ext.domain, is_subdomain=False) if ext.domain else ""
    parts = [p for p in (*subs, dom, ext.suffix) if p]
    return ".".join(parts)


def _host_shape_cluster_key(rec: UrlRecord) -> str:
    shape = normalize_host_shape(rec.url)
    return shape or f"__host__:{rec.group_key}"


def compute_precision_at_ratio(recall: float, fpr: float, ratio: int = 100) -> float:
    """Compute realistic precision at a 1:ratio malicious:benign base rate via Bayes' rule.

    Precision_{1:R} = Recall / (Recall + R * FPR)
    """
    denom = recall + ratio * fpr
    if denom <= 0.0:
        return 0.0
    return recall / denom


def extract_group_key(url: str) -> str:
    """Extract the registered-domain group key for strict train/test split isolation."""
    refanged = refang_url(url)
    parsed = urlsplit(refanged)
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return ""
    ext = _EXTRACTOR(host)
    if ext.top_domain_under_public_suffix:
        return ext.top_domain_under_public_suffix.lower()
    return host


def normalize_valid_url(raw_url: str, *, allowed_schemes: set[str] | None = None) -> str | None:
    """Normalize and validate a URL string without making network calls."""
    schemes = allowed_schemes or _ALLOWED_SCHEMES
    cleaned = refang_url(sanitize_url_text(raw_url))
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    if scheme not in schemes:
        return None
    host = (parsed.hostname or "").strip().lower()
    if not host or len(host) > 253:
        return None

    netloc = parsed.netloc
    if parsed.port is not None:
        try:
            _ = parsed.port
        except ValueError:
            return None
    if "@" not in netloc and parsed.hostname:
        host_part = f"[{host}]" if ":" in host else host
        netloc = f"{host_part}:{parsed.port}" if parsed.port is not None else host_part
    else:
        netloc = netloc.lower()

    path = parsed.path or ""
    return urlunsplit((scheme, netloc, path, parsed.query, ""))


def parse_plain_url_lines(lines: Iterable[str], source: str) -> list[UrlRecord]:
    """Parse newline-delimited URL feeds (OpenPhish, ThreatView, Phishing.Database)."""
    records: list[UrlRecord] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        norm = normalize_valid_url(line)
        if not norm:
            continue
        group_key = extract_group_key(norm)
        if not group_key:
            continue
        records.append(UrlRecord(url=norm, label=1, source=source, group_key=group_key))
    return records


def parse_urlhaus_csv(csv_text: str, source: str = "urlhaus") -> list[UrlRecord]:
    """Parse URLhaus CSV export text (supports both legacy and v2 export column layouts)."""
    records: list[UrlRecord] = []
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        return records

    reader = csv.reader(lines)
    url_idx = 2
    for row_num, row in enumerate(reader):
        if not row:
            continue
        lowered = [col.strip().lower() for col in row]
        if row_num == 0 and "url" in lowered:
            url_idx = lowered.index("url")
            continue
        if len(row) <= url_idx:
            continue
        norm = normalize_valid_url(row[url_idx])
        if not norm:
            continue
        group_key = extract_group_key(norm)
        if group_key:
            records.append(UrlRecord(url=norm, label=1, source=source, group_key=group_key))
    return records


def parse_phishtank_csv(csv_text: str, source: str = "phishtank") -> list[UrlRecord]:
    """Parse PhishTank CSV export text."""
    records: list[UrlRecord] = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        raw_url = row.get("url") or row.get("URL") or ""
        norm = normalize_valid_url(raw_url)
        if not norm:
            continue
        group_key = extract_group_key(norm)
        if group_key:
            records.append(UrlRecord(url=norm, label=1, source=source, group_key=group_key))
    return records


def parse_tranco_csv(csv_text: str) -> list[str]:
    """Parse Tranco top-1m CSV (`rank,domain`) and return deduplicated valid domains."""
    domains: list[str] = []
    seen: set[str] = set()
    for line in csv_text.splitlines():
        parts = line.strip().split(",", maxsplit=1)
        if len(parts) != 2:
            continue
        domain = parts[1].strip().lower().rstrip(".")
        if not domain or "." not in domain or domain in seen:
            continue
        seen.add(domain)
        domains.append(domain)
    return domains


def _download_bytes(url: str, timeout: int = 30) -> bytes:
    response = requests.get(url, headers=_REQUEST_HEADERS, timeout=timeout)
    response.raise_for_status()
    return response.content


def _fetch_or_load_cached(
    cache_path: Path,
    url: str | None = None,
    refresh: bool = False,
    timeout: int = 30,
) -> bytes:
    if cache_path.exists() and not refresh:
        return cache_path.read_bytes()
    if not url:
        raise FileNotFoundError(f"Missing cache file {cache_path} and no URL provided.")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    content = _download_bytes(url, timeout=timeout)
    cache_path.write_bytes(content)
    return content


def dedupe_and_cap_records(
    records: Iterable[UrlRecord],
    max_per_domain: int = 5,
    seed: int = 42,
) -> list[UrlRecord]:
    """Deduplicate exact normalized URLs and cap URLs per registered domain."""
    rng = random.Random(seed)
    seen_urls: set[str] = set()
    by_group: dict[str, list[UrlRecord]] = defaultdict(list)

    for rec in records:
        if rec.url in seen_urls:
            continue
        seen_urls.add(rec.url)
        by_group[rec.group_key].append(rec)

    capped: list[UrlRecord] = []
    for group_key in sorted(by_group):
        group_items = by_group[group_key]
        if len(group_items) > max_per_domain:
            rng.shuffle(group_items)
            group_items = group_items[:max_per_domain]
        capped.extend(group_items)
    return capped


def cap_by_template(
    records: Iterable[UrlRecord],
    max_per_template: int = 5,
    seed: int = 42,
) -> list[UrlRecord]:
    """Cap URLs per non-root normalized path template per class (root '/' capped per domain)."""
    by_cluster: dict[tuple[int, str], list[UrlRecord]] = defaultdict(list)
    for rec in records:
        by_cluster[(rec.label, _template_cluster_key(rec))].append(rec)

    kept: list[UrlRecord] = []
    for (label, cluster), items in sorted(by_cluster.items()):
        if len(items) > max_per_template:
            rng = random.Random(f"{seed}:{label}:{cluster}")
            shuffled = list(items)
            rng.shuffle(shuffled)
            items = shuffled[:max_per_template]
        kept.extend(items)
    return kept


def cap_by_host_shape(
    records: Iterable[UrlRecord],
    max_per_host_shape: int = 5,
    seed: int = 42,
) -> list[UrlRecord]:
    """Cap URLs per normalized host shape per class."""
    by_cluster: dict[tuple[int, str], list[UrlRecord]] = defaultdict(list)
    for rec in records:
        by_cluster[(rec.label, _host_shape_cluster_key(rec))].append(rec)

    kept: list[UrlRecord] = []
    for (label, cluster), items in sorted(by_cluster.items()):
        if len(items) > max_per_host_shape:
            rng = random.Random(f"{seed}:shape:{label}:{cluster}")
            shuffled = list(items)
            rng.shuffle(shuffled)
            items = shuffled[:max_per_host_shape]
        kept.extend(items)
    return kept


class _UnionFind:
    """Disjoint-set structure for grouping records connected by domain, template, or host shape."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _group_by_domain_and_template(records: list[UrlRecord]) -> list[list[UrlRecord]]:
    """Partition records into connected components sharing domain, non-root template, or host shape."""
    if not records:
        return []
    uf = _UnionFind(len(records))
    first_by_domain: dict[str, int] = {}
    first_by_template: dict[str, int] = {}
    first_by_shape: dict[str, int] = {}

    for idx, rec in enumerate(records):
        if rec.group_key in first_by_domain:
            uf.union(idx, first_by_domain[rec.group_key])
        else:
            first_by_domain[rec.group_key] = idx

        tpl = normalize_path_template(rec.url)
        if tpl != "/":
            if tpl in first_by_template:
                uf.union(idx, first_by_template[tpl])
            else:
                first_by_template[tpl] = idx

        hshape = _host_shape_cluster_key(rec)
        if not hshape.startswith("__ip__:"):
            if hshape in first_by_shape:
                uf.union(idx, first_by_shape[hshape])
            else:
                first_by_shape[hshape] = idx

    components: dict[int, list[UrlRecord]] = defaultdict(list)
    for idx, rec in enumerate(records):
        components[uf.find(idx)].append(rec)
    return list(components.values())


def select_malicious_subset(
    malicious_records: list[UrlRecord],
    *,
    max_per_class: int = 3000,
    max_per_priority_source: int = 1000,
    seed: int = 42,
) -> list[UrlRecord]:
    """Select a diverse malicious sample across feeds up to ``max_per_class``."""
    rng = random.Random(seed)
    by_source: dict[str, list[UrlRecord]] = defaultdict(list)
    for rec in malicious_records:
        by_source[rec.source].append(rec)

    selected_mal: list[UrlRecord] = []
    priority_sources = [s for s in sorted(by_source) if s != "phishing_db"]
    for src in priority_sources:
        items = list(by_source[src])
        rng.shuffle(items)
        selected_mal.extend(items[:max_per_priority_source])

    if len(selected_mal) > max_per_class:
        rng.shuffle(selected_mal)
        selected_mal = selected_mal[:max_per_class]
    elif "phishing_db" in by_source and len(selected_mal) < max_per_class:
        remaining = max_per_class - len(selected_mal)
        pool = list(by_source["phishing_db"])
        rng.shuffle(pool)
        selected_mal.extend(pool[:remaining])

    if len(selected_mal) < 10:
        raise ValueError(f"Insufficient malicious URLs collected ({len(selected_mal)}). Need >= 10.")
    return selected_mal


def build_benign_records_from_cdx(
    cdx_urls_by_domain: dict[str, list[str]],
    *,
    forbidden_urls: set[str],
    forbidden_domains: set[str],
    source: str = "commoncrawl_cdx",
    max_per_domain: int = 5,
    seed: int = 42,
) -> list[UrlRecord]:
    """Convert raw CDX URLs into normalized, capped, domain-keyed benign UrlRecords."""
    raw_records: list[UrlRecord] = []
    for domain in sorted(cdx_urls_by_domain):
        for raw_url in cdx_urls_by_domain[domain]:
            norm = normalize_valid_url(raw_url, allowed_schemes={"http", "https"})
            if not norm or norm in forbidden_urls:
                continue
            gk = extract_group_key(norm)
            if not gk or gk in forbidden_domains:
                continue
            raw_records.append(UrlRecord(url=norm, label=0, source=source, group_key=gk))
    return dedupe_and_cap_records(raw_records, max_per_domain=max_per_domain, seed=seed)


def match_hosted_platform(url: str) -> str | None:
    """Return matching free-hosting platform suffix if URL host is a tenant subdomain on one."""
    host = (urlsplit(refang_url(url)).hostname or "").lower().rstrip(".")
    for plat in PLATFORM_HOSTED_DOMAINS:
        if host.endswith("." + plat):
            return plat
    return None


def build_splits(
    malicious_records: list[UrlRecord],
    benign_records: list[UrlRecord],
    *,
    train_ratio: float = 0.70,
    max_per_class: int = 3000,
    max_per_priority_source: int = 1000,
    max_per_template: int = 5,
    max_per_host_shape: int = 5,
    benign_pool_target: int = 5000,
    seed: int = 42,
) -> tuple[list[UrlRecord], list[UrlRecord], list[UrlRecord], dict[str, object]]:
    """Build domain-, template-, and host-shape-isolated train (70%), test (30%), and benign pool.

    Guarantees:
    - At most ``max_per_template`` URLs per non-root normalized template per class.
    - At most ``max_per_host_shape`` URLs per normalized host shape per class.
    - Zero overlap across splits for registered domains, non-root templates, and non-IP host shapes.
    - Exact 50/50 class balance in train and test.
    - 100% real Common Crawl CDX benign URLs (zero synthetic URLs).
    """
    rng = random.Random(seed)
    pre_cap_mal_templates = _top_templates_summary(malicious_records, top_k=15)
    pages_pre_cap = [r for r in malicious_records if match_hosted_platform(r.url) == "pages.dev"]
    pages_pre_cap_shapes = _top_host_shapes_summary(pages_pre_cap, top_k=20)

    capped_mal = cap_by_template(malicious_records, max_per_template=max_per_template, seed=seed)
    capped_mal = cap_by_host_shape(capped_mal, max_per_host_shape=max_per_host_shape, seed=seed)
    selected_mal = select_malicious_subset(
        capped_mal,
        max_per_class=max_per_class,
        max_per_priority_source=max_per_priority_source,
        seed=seed,
    )
    post_cap_mal_templates = _top_templates_summary(selected_mal, top_k=15)
    pages_post_cap = [r for r in selected_mal if match_hosted_platform(r.url) == "pages.dev"]
    pages_post_cap_shapes = _top_host_shapes_summary(pages_post_cap, top_k=20)

    mal_components = _group_by_domain_and_template(selected_mal)
    rng.shuffle(mal_components)

    target_train_mal = max(1, round(len(selected_mal) * train_ratio))
    train_mal: list[UrlRecord] = []
    test_mal: list[UrlRecord] = []

    for comp in mal_components:
        if len(train_mal) < target_train_mal and (
            len(test_mal) > 0 or len(train_mal) + len(comp) <= target_train_mal + 2
        ):
            train_mal.extend(comp)
        else:
            test_mal.extend(comp)

    if not test_mal and len(mal_components) > 1:
        moved = mal_components[-1]
        moved_urls = {r.url for r in moved}
        train_mal = [r for r in train_mal if r.url not in moved_urls]
        test_mal.extend(moved)

    train_mal_domains = {r.group_key for r in train_mal}
    test_mal_domains = {r.group_key for r in test_mal}
    all_mal_domains = train_mal_domains | test_mal_domains
    all_mal_urls = {r.url for r in selected_mal}
    train_mal_nonroot_tpls = {normalize_path_template(r.url) for r in train_mal} - {"/"}
    test_mal_nonroot_tpls = {normalize_path_template(r.url) for r in test_mal} - {"/"}
    train_mal_shapes = {
        _host_shape_cluster_key(r)
        for r in train_mal
        if not _host_shape_cluster_key(r).startswith("__ip__:")
    }
    test_mal_shapes = {
        _host_shape_cluster_key(r)
        for r in test_mal
        if not _host_shape_cluster_key(r).startswith("__ip__:")
    }

    # Cap benign by template and host shape, and filter out any malicious domains/URLs.
    filtered_ben = [
        rec for rec in benign_records
        if rec.group_key not in all_mal_domains and rec.url not in all_mal_urls
    ]
    capped_ben = cap_by_template(filtered_ben, max_per_template=max_per_template, seed=seed)
    capped_ben = cap_by_host_shape(capped_ben, max_per_host_shape=max_per_host_shape, seed=seed)

    # Group benign into domain + template + host_shape connected components.
    ben_components = _group_by_domain_and_template(capped_ben)
    rng.shuffle(ben_components)

    # Partition benign components respecting malicious split template & host-shape boundaries.
    train_locked_ben: list[list[UrlRecord]] = []
    test_locked_ben: list[list[UrlRecord]] = []
    free_plat_ben: list[list[UrlRecord]] = []
    free_files_ben: list[list[UrlRecord]] = []
    free_general_ben: list[list[UrlRecord]] = []

    for comp in ben_components:
        comp_tpls = {normalize_path_template(r.url) for r in comp} - {"/"}
        comp_shapes = {
            _host_shape_cluster_key(r)
            for r in comp
            if not _host_shape_cluster_key(r).startswith("__ip__:")
        }
        hits_train = bool((comp_tpls & train_mal_nonroot_tpls) or (comp_shapes & train_mal_shapes))
        hits_test = bool((comp_tpls & test_mal_nonroot_tpls) or (comp_shapes & test_mal_shapes))
        if hits_train and hits_test:
            # Drop rare component bridging both train and test malicious templates.
            continue
        if hits_train:
            train_locked_ben.append(comp)
        elif hits_test:
            test_locked_ben.append(comp)
        elif any(r.source == "commoncrawl_cdx_platform" for r in comp):
            free_plat_ben.append(comp)
        elif any(r.source == "commoncrawl_cdx_files" for r in comp):
            free_files_ben.append(comp)
        else:
            free_general_ben.append(comp)

    total_free_plat = sum(len(c) for c in free_plat_ben)
    total_free_files = sum(len(c) for c in free_files_ben)
    total_free_gen = sum(len(c) for c in free_general_ben)
    total_free_all = max(1, total_free_plat + total_free_files + total_free_gen)
    plat_share = total_free_plat / total_free_all
    files_share = total_free_files / total_free_all

    def _take_components(
        locked: list[list[UrlRecord]],
        plat_idx: int,
        files_idx: int,
        gen_idx: int,
        target_count: int,
    ) -> tuple[list[UrlRecord], int, int, int]:
        out: list[UrlRecord] = []
        for comp in locked:
            if len(out) >= target_count:
                break
            items = list(comp)
            rng.shuffle(items)
            out.extend(items[: target_count - len(out)])

        target_plat = min(
            sum(len(c) for c in free_plat_ben[plat_idx:]),
            round(target_count * plat_share),
        )
        plat_taken = sum(1 for r in out if r.source == "commoncrawl_cdx_platform")

        while len(out) < target_count and plat_taken < target_plat and plat_idx < len(free_plat_ben):
            items = list(free_plat_ben[plat_idx])
            plat_idx += 1
            rng.shuffle(items)
            take = items[: target_count - len(out)]
            out.extend(take)
            plat_taken += sum(1 for r in take if r.source == "commoncrawl_cdx_platform")

        target_files = min(
            sum(len(c) for c in free_files_ben[files_idx:]),
            round(target_count * files_share),
        )
        files_taken = sum(1 for r in out if r.source == "commoncrawl_cdx_files")

        while len(out) < target_count and files_taken < target_files and files_idx < len(free_files_ben):
            items = list(free_files_ben[files_idx])
            files_idx += 1
            rng.shuffle(items)
            take = items[: target_count - len(out)]
            out.extend(take)
            files_taken += len(take)

        while len(out) < target_count and gen_idx < len(free_general_ben):
            items = list(free_general_ben[gen_idx])
            gen_idx += 1
            rng.shuffle(items)
            out.extend(items[: target_count - len(out)])

        while len(out) < target_count and plat_idx < len(free_plat_ben):
            items = list(free_plat_ben[plat_idx])
            plat_idx += 1
            rng.shuffle(items)
            out.extend(items[: target_count - len(out)])

        while len(out) < target_count and files_idx < len(free_files_ben):
            items = list(free_files_ben[files_idx])
            files_idx += 1
            rng.shuffle(items)
            out.extend(items[: target_count - len(out)])

        return out, plat_idx, files_idx, gen_idx

    train_benign, p_idx, f_idx, g_idx = _take_components(train_locked_ben, 0, 0, 0, len(train_mal))
    if len(train_benign) < len(train_mal):
        raise ValueError(f"Insufficient benign URLs for train: needed {len(train_mal)}, got {len(train_benign)}.")

    test_benign, p_idx, f_idx, g_idx = _take_components(test_locked_ben, p_idx, f_idx, g_idx, len(test_mal))
    if len(test_benign) < len(test_mal):
        raise ValueError(f"Insufficient benign URLs for test: needed {len(test_mal)}, got {len(test_benign)}.")

    test_benign_pool, _, _, _ = _take_components([], p_idx, f_idx, g_idx, benign_pool_target)
    if not test_benign_pool and benign_pool_target > 0:
        raise ValueError(f"Insufficient benign URLs for benign pool: needed {benign_pool_target}, got 0.")

    train_records = train_mal + train_benign
    test_records = test_mal + test_benign
    rng.shuffle(train_records)
    rng.shuffle(test_records)
    rng.shuffle(test_benign_pool)

    # Hard verification assertions across both registered domain and non-root path templates.
    train_domain_set = {r.group_key for r in train_records}
    test_domain_set = {r.group_key for r in test_records}
    pool_domain_set = {r.group_key for r in test_benign_pool}
    train_tpl_set = {normalize_path_template(r.url) for r in train_records} - {"/"}
    test_tpl_set = {normalize_path_template(r.url) for r in test_records} - {"/"}
    pool_tpl_set = {normalize_path_template(r.url) for r in test_benign_pool} - {"/"}
    train_shape_set = {_host_shape_cluster_key(r) for r in train_records if not _host_shape_cluster_key(r).startswith("__ip__:")}
    test_shape_set = {_host_shape_cluster_key(r) for r in test_records if not _host_shape_cluster_key(r).startswith("__ip__:")}
    pool_shape_set = {_host_shape_cluster_key(r) for r in test_benign_pool if not _host_shape_cluster_key(r).startswith("__ip__:")}

    assert train_domain_set.isdisjoint(test_domain_set), "Domain leakage between train and test!"
    assert train_domain_set.isdisjoint(pool_domain_set), "Domain leakage between train and test_benign_pool!"
    assert test_domain_set.isdisjoint(pool_domain_set), "Domain leakage between test and test_benign_pool!"
    assert train_tpl_set.isdisjoint(test_tpl_set), "Template leakage between train and test!"
    assert train_tpl_set.isdisjoint(pool_tpl_set), "Template leakage between train and test_benign_pool!"
    assert test_tpl_set.isdisjoint(pool_tpl_set), "Template leakage between test and test_benign_pool!"
    assert train_shape_set.isdisjoint(test_shape_set), "Host-shape leakage between train and test!"
    assert train_shape_set.isdisjoint(pool_shape_set), "Host-shape leakage between train and test_benign_pool!"
    assert test_shape_set.isdisjoint(pool_shape_set), "Host-shape leakage between test and test_benign_pool!"
    assert {r.url for r in train_records}.isdisjoint({r.url for r in test_records}), "URL leakage!"

    stats: dict[str, object] = {
        "seed": seed,
        "max_per_template": max_per_template,
        "max_per_host_shape": max_per_host_shape,
        "train_total": len(train_records),
        "train_malicious": len(train_mal),
        "train_benign": len(train_benign),
        "test_total": len(test_records),
        "test_malicious": len(test_mal),
        "test_benign": len(test_benign),
        "test_benign_pool_total": len(test_benign_pool),
        "unique_train_domains": len(train_domain_set),
        "unique_test_domains": len(test_domain_set),
        "unique_pool_domains": len(pool_domain_set),
        "unique_train_nonroot_templates": len(train_tpl_set),
        "unique_test_nonroot_templates": len(test_tpl_set),
        "unique_train_host_shapes": len(train_shape_set),
        "unique_test_host_shapes": len(test_shape_set),
        "domain_overlap_train_test": len(train_domain_set & test_domain_set),
        "domain_overlap_train_pool": len(train_domain_set & pool_domain_set),
        "template_overlap_train_test": len(train_tpl_set & test_tpl_set),
        "template_overlap_train_pool": len(train_tpl_set & pool_tpl_set),
        "host_shape_overlap_train_test": len(train_shape_set & test_shape_set),
        "host_shape_overlap_train_pool": len(train_shape_set & pool_shape_set),
        "malicious_sources": _count_sources(selected_mal),
        "benign_sources": _count_sources(train_benign + test_benign + test_benign_pool),
        "platform_hosted_benign_by_split": {
            "train": sum(1 for r in train_benign if r.source == "commoncrawl_cdx_platform"),
            "test": sum(1 for r in test_benign if r.source == "commoncrawl_cdx_platform"),
            "test_benign_pool": sum(1 for r in test_benign_pool if r.source == "commoncrawl_cdx_platform"),
        },
        "platform_hosted_benign_by_platform": _count_platform_hosts(
            [r for r in (train_benign + test_benign + test_benign_pool) if r.source == "commoncrawl_cdx_platform"]
        ),
        "platform_hosted_notes": {
            "pages.dev": (
                "0 status-200 HTML URLs across 8 recent Common Crawl indexes "
                "(CC-MAIN-2026-47, 2026-43, 2026-39, 2026-34, 2026-30, 2026-25, 2026-21, 2025-51); "
                "left out of benign platform stratum."
            )
        },
        "file_download_benign_by_split": {
            "train": sum(1 for r in train_benign if r.source == "commoncrawl_cdx_files"),
            "test": sum(1 for r in test_benign if r.source == "commoncrawl_cdx_files"),
            "test_benign_pool": sum(1 for r in test_benign_pool if r.source == "commoncrawl_cdx_files"),
            "total": sum(
                1 for r in (train_benign + test_benign + test_benign_pool) if r.source == "commoncrawl_cdx_files"
            ),
        },
        "file_download_extension_counts": _count_file_extensions(
            [r for r in (train_benign + test_benign + test_benign_pool) if r.source == "commoncrawl_cdx_files"]
        ),
        "file_download_extension_counts_by_split": {
            "train": _count_file_extensions([r for r in train_benign if r.source == "commoncrawl_cdx_files"]),
            "test": _count_file_extensions([r for r in test_benign if r.source == "commoncrawl_cdx_files"]),
            "test_benign_pool": _count_file_extensions(
                [r for r in test_benign_pool if r.source == "commoncrawl_cdx_files"]
            ),
        },
        "executable_extension_benign_counts": {
            "train": sum(1 for r in train_benign if is_executable_extension(r.url)),
            "test": sum(1 for r in test_benign if is_executable_extension(r.url)),
            "test_benign_pool": sum(1 for r in test_benign_pool if is_executable_extension(r.url)),
            "total": sum(
                1 for r in (train_benign + test_benign + test_benign_pool) if is_executable_extension(r.url)
            ),
        },
        "executable_extension_fpr_note": (
            "executable-extension FPR unmeasured"
            if sum(1 for r in (train_benign + test_benign + test_benign_pool) if is_executable_extension(r.url)) < 30
            else "executable-extension FPR measurable"
        ),
        "dominant_malicious_templates_pre_cap": pre_cap_mal_templates,
        "dominant_malicious_templates_post_cap": post_cap_mal_templates,
        "pages_dev_malicious_pre_cap_count": len(pages_pre_cap),
        "pages_dev_malicious_post_cap_count": len(pages_post_cap),
        "pages_dev_malicious_train_count": sum(1 for r in train_mal if match_hosted_platform(r.url) == "pages.dev"),
        "pages_dev_malicious_test_count": sum(1 for r in test_mal if match_hosted_platform(r.url) == "pages.dev"),
        "pages_dev_host_shapes_pre_cap": pages_pre_cap_shapes,
        "pages_dev_host_shapes_post_cap": pages_post_cap_shapes,
        "train_structural_summary": _summarize_structure(train_records),
        "test_structural_summary": _summarize_structure(test_records),
    }
    return train_records, test_records, test_benign_pool, stats


def _top_templates_summary(records: list[UrlRecord], top_k: int = 15) -> list[dict[str, object]]:
    total = max(1, len(records))
    counts = Counter(normalize_path_template(r.url) for r in records)
    return [
        {
            "template": tpl,
            "count": cnt,
            "share_pct": round(100.0 * cnt / total, 2),
        }
        for tpl, cnt in counts.most_common(top_k)
    ]


def _top_host_shapes_summary(records: list[UrlRecord], top_k: int = 20) -> list[dict[str, object]]:
    total = max(1, len(records))
    counts = Counter(normalize_host_shape(r.url) for r in records)
    return [
        {
            "host_shape": shape,
            "count": cnt,
            "share_pct": round(100.0 * cnt / total, 2),
        }
        for shape, cnt in counts.most_common(top_k)
    ]


def _count_sources(records: Iterable[UrlRecord]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for rec in records:
        counts[rec.source] += 1
    return dict(sorted(counts.items()))


def _count_platform_hosts(records: Iterable[UrlRecord]) -> dict[str, int]:
    counts: dict[str, int] = {plat: 0 for plat in PLATFORM_HOSTED_DOMAINS}
    for rec in records:
        plat = match_hosted_platform(rec.url)
        if plat:
            counts[plat] += 1
    return counts


def _count_file_extensions(records: Iterable[UrlRecord]) -> dict[str, int]:
    counts = Counter(extract_file_extension(rec.url) for rec in records)
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _summarize_structure(records: Iterable[UrlRecord]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for cls_label, cls_name in ((1, "malicious"), (0, "benign")):
        subset = [r for r in records if r.label == cls_label]
        total = max(1, len(subset))
        https_count = sum(1 for r in subset if r.url.startswith("https://"))
        path_count = sum(1 for r in subset if (urlsplit(r.url).path not in ("", "/")))
        query_count = sum(1 for r in subset if bool(urlsplit(r.url).query))
        summary[cls_name] = {
            "count": float(len(subset)),
            "https_pct": round(100.0 * https_count / total, 1),
            "has_path_pct": round(100.0 * path_count / total, 1),
            "has_query_pct": round(100.0 * query_count / total, 1),
        }
    return summary


def write_jsonl(path: Path, records: Iterable[UrlRecord]) -> None:
    """Write UrlRecord objects as defanged JSONL lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=True) + "\n")


def run_data_pipeline(
    raw_dir: Path,
    processed_dir: Path,
    *,
    max_per_class: int = 3000,
    max_per_priority_source: int | None = None,
    max_per_domain: int = 5,
    max_per_template: int = 5,
    max_per_host_shape: int = 5,
    benign_pool_target: int = 5000,
    seed: int = 42,
    refresh: bool = False,
    cdx_mode: str = "shard",
    cdx_crawl_id: str = DEFAULT_CRAWL_ID,
    cdx_workers: int = 2,
    cdx_rate_limit: float = 2.0,
    cdx_offline: bool = False,
    cdx_general_offline: bool = False,
    cdx_html_offline: bool = False,
    include_platform_stratum: bool = True,
    platform_max_urls_per_host: int = 120,
    include_files_stratum: bool = True,
    cdx_files_target: int = 500,
    cdx_files_max_domains: int | None = 600,
    tranco_max_rank: int = 250000,
    urlhaus_auth_key: str | None = None,
    urlhaus_csv: Path | None = None,
    include_phishtank: bool = False,
    phishtank_csv: Path | None = None,
) -> dict[str, object]:
    """Download threat feeds + Common Crawl CDX benign URLs, balance, defang, and split."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    malicious_raw: list[UrlRecord] = []

    # 1. OpenPhish
    openphish_bytes = _fetch_or_load_cached(
        raw_dir / "openphish.txt",
        url=FEED_URLS["openphish"],
        refresh=refresh,
    )
    malicious_raw.extend(parse_plain_url_lines(openphish_bytes.decode("utf-8", "ignore").splitlines(), "openphish"))

    # 2. ThreatView high-confidence malware/payload URLs
    threatview_bytes = _fetch_or_load_cached(
        raw_dir / "threatview_urls.txt",
        url=FEED_URLS["threatview"],
        refresh=refresh,
    )
    malicious_raw.extend(parse_plain_url_lines(threatview_bytes.decode("utf-8", "ignore").splitlines(), "threatview"))

    # 3. Phishing.Database active phishing feed
    phishing_db_bytes = _fetch_or_load_cached(
        raw_dir / "phishing_db_active.txt",
        url=FEED_URLS["phishing_db"],
        refresh=refresh,
        timeout=60,
    )
    pdb_lines = phishing_db_bytes.decode("utf-8", "ignore").splitlines()
    pdb_sample_cap = max(max_per_class * 10, 30000)
    if len(pdb_lines) > pdb_sample_cap:
        pdb_lines = random.Random(seed).sample(pdb_lines, pdb_sample_cap)
    malicious_raw.extend(parse_plain_url_lines(pdb_lines, "phishing_db"))

    # 4. URLhaus (optional Auth-Key or local CSV)
    auth_key = urlhaus_auth_key or os.getenv("URLHAUS_AUTH_KEY")
    if urlhaus_csv and urlhaus_csv.exists():
        malicious_raw.extend(parse_urlhaus_csv(urlhaus_csv.read_text(encoding="utf-8", errors="ignore")))
    elif auth_key:
        uh_url = f"https://urlhaus-api.abuse.ch/v2/files/exports/{auth_key}/recent.csv"
        uh_bytes = _fetch_or_load_cached(raw_dir / "urlhaus_recent.csv", url=uh_url, refresh=refresh)
        malicious_raw.extend(parse_urlhaus_csv(uh_bytes.decode("utf-8", "ignore")))

    # 5. PhishTank (optional local CSV or remote gz feed)
    if phishtank_csv and phishtank_csv.exists():
        malicious_raw.extend(parse_phishtank_csv(phishtank_csv.read_text(encoding="utf-8", errors="ignore")))
    elif include_phishtank:
        pt_bytes = _fetch_or_load_cached(
            raw_dir / "phishtank_online_valid.csv.gz",
            url=FEED_URLS["phishtank"],
            refresh=refresh,
            timeout=60,
        )
        csv_text = gzip.decompress(pt_bytes).decode("utf-8", errors="ignore")
        malicious_raw.extend(parse_phishtank_csv(csv_text))

    priority_cap = (
        max_per_priority_source
        if max_per_priority_source is not None
        else min(1000, max(1, max_per_class // 3))
    )
    deduped_mal = dedupe_and_cap_records(malicious_raw, max_per_domain=max_per_domain, seed=seed)
    capped_mal = cap_by_template(deduped_mal, max_per_template=max_per_template, seed=seed)
    capped_mal = cap_by_host_shape(capped_mal, max_per_host_shape=max_per_host_shape, seed=seed)
    selected_mal = select_malicious_subset(
        capped_mal,
        max_per_class=max_per_class,
        max_per_priority_source=priority_cap,
        seed=seed,
    )
    mal_domains = {r.group_key for r in selected_mal}
    mal_urls = {r.url for r in selected_mal}

    # 6. Tranco Top 1M domains -> query Common Crawl CDX index for real status-200 HTML URLs
    tranco_bytes = _fetch_or_load_cached(
        raw_dir / "tranco_top1m.csv.zip",
        url=FEED_URLS["tranco"],
        refresh=refresh,
        timeout=60,
    )
    with zipfile.ZipFile(io.BytesIO(tranco_bytes)) as zf:
        inner_name = zf.namelist()[0]
        tranco_text = zf.read(inner_name).decode("utf-8", errors="ignore")
    tranco_domains = parse_tranco_csv(tranco_text)[:tranco_max_rank]

    # Sample Tranco domains deterministically, skipping any domain present in malicious set.
    eligible_tranco = [d for d in tranco_domains if extract_group_key(f"https://{d}") not in mal_domains]
    random.Random(seed).shuffle(eligible_tranco)

    target_total_benign = len(selected_mal) + benign_pool_target
    # Fetch slight surplus (+15%) so dedup/PSL normalization never leaves us short.
    general_client = CommonCrawlCDXClient(
        crawl_id=cdx_crawl_id,
        mode=cdx_mode,
        cache_path=raw_dir / "cdx_cache.jsonl",
        platform_cache_path=raw_dir / "cdx_platform_cache.jsonl",
        files_cache_path=raw_dir / "cdx_files_cache.jsonl",
        cluster_idx_path=raw_dir / "cc_cluster.idx",
        requests_per_sec=cdx_rate_limit,
        offline=cdx_offline or cdx_general_offline or cdx_html_offline,
    )
    cdx_urls_by_domain = general_client.collect_for_domains(
        eligible_tranco,
        target_urls=int(target_total_benign * 1.15),
        max_urls_per_domain=max_per_domain,
        seed=seed,
        workers=cdx_workers,
    )
    benign_records = build_benign_records_from_cdx(
        cdx_urls_by_domain,
        forbidden_urls=mal_urls,
        forbidden_domains=mal_domains,
        source="commoncrawl_cdx",
        max_per_domain=max_per_domain,
        seed=seed,
    )

    cdx_rate_limited = general_client.rate_limited

    if include_platform_stratum:
        plat_client = CommonCrawlCDXClient(
            crawl_id=cdx_crawl_id,
            mode=cdx_mode,
            cache_path=raw_dir / "cdx_cache.jsonl",
            platform_cache_path=raw_dir / "cdx_platform_cache.jsonl",
            files_cache_path=raw_dir / "cdx_files_cache.jsonl",
            cluster_idx_path=raw_dir / "cc_cluster.idx",
            requests_per_sec=cdx_rate_limit,
            offline=cdx_offline or cdx_html_offline,
        )
        plat_urls_by_host = plat_client.collect_platform_hosted_urls(
            PLATFORM_HOSTED_DOMAINS,
            blocks_per_platform=5,
            max_urls_per_tenant=max_per_domain,
            max_urls_per_platform=platform_max_urls_per_host,
            seed=seed,
        )
        platform_records = build_benign_records_from_cdx(
            plat_urls_by_host,
            forbidden_urls=mal_urls,
            forbidden_domains=mal_domains,
            source="commoncrawl_cdx_platform",
            max_per_domain=max_per_domain,
            seed=seed,
        )
        benign_records = benign_records + platform_records
        cdx_rate_limited = cdx_rate_limited or plat_client.rate_limited

    file_collected_ext_counts: dict[str, int] = {}
    if include_files_stratum:
        files_client = CommonCrawlCDXClient(
            crawl_id=cdx_crawl_id,
            mode=cdx_mode,
            cache_path=raw_dir / "cdx_cache.jsonl",
            platform_cache_path=raw_dir / "cdx_platform_cache.jsonl",
            files_cache_path=raw_dir / "cdx_files_cache.jsonl",
            cluster_idx_path=raw_dir / "cc_cluster.idx",
            requests_per_sec=cdx_rate_limit,
            offline=cdx_offline,
        )
        same_tranco_domains = [d for d in eligible_tranco if cdx_urls_by_domain.get(d)]
        file_urls_by_domain = files_client.collect_files_for_domains(
            same_tranco_domains,
            target_urls=cdx_files_target,
            max_urls_per_domain=max_per_domain,
            seed=seed,
            workers=cdx_workers,
            max_domains_to_probe=cdx_files_max_domains,
        )
        file_records = build_benign_records_from_cdx(
            file_urls_by_domain,
            forbidden_urls=mal_urls,
            forbidden_domains=mal_domains,
            source="commoncrawl_cdx_files",
            max_per_domain=max_per_domain,
            seed=seed,
        )
        file_collected_ext_counts = _count_file_extensions(file_records)
        benign_records = benign_records + file_records
        cdx_rate_limited = cdx_rate_limited or files_client.rate_limited

    benign_records = dedupe_and_cap_records(
        benign_records,
        max_per_domain=max_per_domain,
        seed=seed,
    )

    train_records, test_records, test_benign_pool, stats = build_splits(
        deduped_mal,
        benign_records,
        train_ratio=0.70,
        max_per_class=max_per_class,
        max_per_priority_source=priority_cap,
        max_per_template=max_per_template,
        max_per_host_shape=max_per_host_shape,
        benign_pool_target=benign_pool_target,
        seed=seed,
    )
    stats["file_download_collected_extension_counts"] = file_collected_ext_counts
    stats["cdx_rate_limited"] = cdx_rate_limited
    stats["cdx_offline"] = cdx_offline

    # Remove old synthetic imbalanced file if present so no synthetic URLs remain on disk.
    legacy_imb = processed_dir / "test_imbalanced.jsonl"
    if legacy_imb.exists():
        legacy_imb.unlink()

    write_jsonl(processed_dir / "train.jsonl", train_records)
    write_jsonl(processed_dir / "test.jsonl", test_records)
    write_jsonl(processed_dir / "test_benign_pool.jsonl", test_benign_pool)
    (processed_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )
    return stats
