"""Common Crawl CDX index client for fetching real benign URLs without visiting target sites.

Supports two Common Crawl CDX backends:
1. ``shard`` (default): Direct byte-range lookups against Common Crawl's CloudFront-hosted
   ``cluster.idx`` + ``cdx-00xxx.gz`` index shards (fast, low gateway-timeout rate).
2. ``api``: Standard Common Crawl ``index.commoncrawl.org`` pywb CDX HTTP API.

Both backends:
- Never contact any target website—only Common Crawl index endpoints.
- Filter strictly to ``status == "200"`` and HTML MIME types (``text/html``, ``application/xhtml+xml``).
- Respect rate limits with retries, backoff, and ``Retry-After`` handling.
- Cache domain lookups to disk as defanged JSONL records.
"""

from __future__ import annotations

import bisect
import gzip
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

import requests

from url_analyzer.defang import defang_url, refang_url

COLLINFO_URL = "https://index.commoncrawl.org/collinfo.json"
DEFAULT_CRAWL_ID = "CC-MAIN-2026-47"
PLATFORM_HOSTED_DOMAINS = (
    "github.io",
    "vercel.app",
    "netlify.app",
    "pages.dev",
    "web.app",
    "azurewebsites.net",
)
_HTML_MIME_PREFIXES = ("text/html", "application/xhtml+xml")
_FILE_DOWNLOAD_MIMES: frozenset[str] = frozenset(
    {
        "application/pdf",
        "application/zip",
        "application/x-zip-compressed",
        "application/gzip",
        "application/x-gzip",
        "application/x-tar",
        "application/x-bzip2",
        "application/x-xz",
        "application/x-7z-compressed",
        "application/x-rar-compressed",
        "application/vnd.rar",
        "application/java-archive",
        "application/octet-stream",
        "binary/octet-stream",
        "application/download",
        "application/x-download",
        "application/force-download",
        "application/binary",
        "application/x-binary",
        "application/x-msdownload",
        "application/x-dosexec",
        "application/x-executable",
        "application/x-mach-binary",
        "application/x-elf",
        "application/x-sh",
        "application/x-shellscript",
        "text/x-sh",
        "text/x-shellscript",
        "application/x-csh",
        "application/x-msi",
        "application/vnd.microsoft.portable-executable",
        "application/x-apple-diskimage",
        "application/vnd.android.package-archive",
        "application/x-debian-package",
        "application/x-rpm",
        "application/x-iso9660-image",
        "application/msword",
        "application/vnd.ms-excel",
        "application/vnd.ms-powerpoint",
        "application/rtf",
        "text/rtf",
        "text/csv",
        "application/csv",
        "application/epub+zip",
        "application/wasm",
        "application/x-bittorrent",
    }
)
_FILE_DOWNLOAD_MIME_PREFIXES: tuple[str, ...] = (
    "application/vnd.openxmlformats-officedocument.",
    "application/vnd.oasis.opendocument.",
)
_TEXT_SCRIPT_DOWNLOAD_EXTS: frozenset[str] = frozenset(
    {"sh", "bash", "ps1", "bat", "cmd", "csv", "sql"}
)
_IGNORED_ASSET_EXTENSIONS: frozenset[str] = frozenset(
    {
        "html",
        "htm",
        "xhtml",
        "css",
        "js",
        "mjs",
        "png",
        "jpg",
        "jpeg",
        "gif",
        "svg",
        "webp",
        "ico",
        "woff",
        "woff2",
        "ttf",
        "eot",
        "map",
        "xml",
        "rss",
        "atom",
    }
)
_IGNORED_FILENAMES: frozenset[str] = frozenset(
    {"robots.txt", "ads.txt", "app-ads.txt", "sellers.json", "security.txt", "humans.txt"}
)
EXECUTABLE_FILE_EXTENSIONS: frozenset[str] = frozenset(
    {
        "exe",
        "msi",
        "dmg",
        "pkg",
        "deb",
        "rpm",
        "apk",
        "sh",
        "bash",
        "bat",
        "cmd",
        "ps1",
        "vbs",
        "wsf",
        "scr",
        "cpl",
        "dll",
        "sys",
        "drv",
        "bin",
        "run",
        "appimage",
        "elf",
        "jar",
        "war",
        "wasm",
        "com",
    }
)
_COMPOUND_ARCHIVE_EXTS: tuple[str, ...] = (".tar.gz", ".tar.bz2", ".tar.xz", ".tar.zst")
_REQUEST_HEADERS = {"User-Agent": "url-pattern-analyzer-research/0.1 (lexical-only)"}
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class CDXRateLimitError(RuntimeError):
    """Raised when Common Crawl returns HTTP 403 or persistent 429 throttling."""


class CDXTransientError(RuntimeError):
    """Raised when Common Crawl fails transiently after retries without returning valid status."""


def domain_to_surt_prefix(domain: str) -> str:
    """Convert a domain like ``sub.example.co.uk`` to SURT prefix ``uk,co,example,sub``."""
    parts = [p for p in domain.lower().strip().strip(".").split(".") if p]
    return ",".join(reversed(parts))


def is_status_200_html(record: dict[str, object]) -> bool:
    """Return True if a CDX JSON record represents HTTP 200 HTML content."""
    if str(record.get("status", "")).strip() != "200":
        return False
    mime_raw = str(record.get("mime-detected") or record.get("mime") or "").lower()
    mime_base = mime_raw.split(";", maxsplit=1)[0].strip()
    return mime_base in _HTML_MIME_PREFIXES


def extract_file_extension(url: str) -> str:
    """Extract normalized lowercase file extension from URL path, or '<none>'."""
    try:
        path = (urlsplit(refang_url(url)).path or "").lower()
    except ValueError:
        return "<none>"
    last_seg = path.rsplit("/", maxsplit=1)[-1]
    if not last_seg or last_seg in (".", ".."):
        return "<none>"
    for compound in _COMPOUND_ARCHIVE_EXTS:
        if last_seg.endswith(compound):
            return compound.lstrip(".")
    if "." not in last_seg:
        return "<none>"
    ext = last_seg.rsplit(".", maxsplit=1)[-1]
    if 1 <= len(ext) <= 10 and ext.isalnum():
        return ext
    return "<none>"


def is_executable_extension(ext_or_url: str) -> bool:
    """Return True if an extension or URL path ends with a runnable/binary/package extension."""
    ext = (
        extract_file_extension(ext_or_url)
        if ("/" in ext_or_url or "://" in ext_or_url)
        else ext_or_url.lower().lstrip(".")
    )
    return ext in EXECUTABLE_FILE_EXTENSIONS


def is_status_200_download_file(record: dict[str, object]) -> bool:
    """Return True if a CDX JSON record is HTTP 200 non-HTML downloadable file/document/binary."""
    if str(record.get("status", "")).strip() != "200":
        return False
    mime_raw = str(record.get("mime-detected") or record.get("mime") or "").lower()
    mime_base = mime_raw.split(";", maxsplit=1)[0].strip()
    if not mime_base or mime_base == "unk" or mime_base in _HTML_MIME_PREFIXES:
        return False
    url = str(record.get("url", "")).strip()
    if not _is_valid_http_url(url):
        return False
    path = (urlsplit(url).path or "").lower()
    filename = path.rsplit("/", maxsplit=1)[-1]
    if filename in _IGNORED_FILENAMES:
        return False
    ext = extract_file_extension(url)
    if ext in _IGNORED_ASSET_EXTENSIONS:
        return False
    if mime_base in _FILE_DOWNLOAD_MIMES or mime_base.startswith(_FILE_DOWNLOAD_MIME_PREFIXES):
        return True
    if mime_base == "text/plain" and ext in _TEXT_SCRIPT_DOWNLOAD_EXTS:
        return True
    return False


def _is_valid_http_url(url: str) -> bool:
    if not url or any(ch.isspace() for ch in url):
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.hostname)


class RateLimiter:
    """Thread-safe minimum-interval rate limiter."""

    def __init__(self, requests_per_sec: float) -> None:
        self._min_interval = 1.0 / requests_per_sec if requests_per_sec > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self._min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            sleep_for = max(0.0, self._next_allowed - now)
            self._next_allowed = max(now, self._next_allowed) + self._min_interval
        if sleep_for > 0:
            time.sleep(sleep_for)


class ClusterIndex:
    """In-memory index over Common Crawl's sorted ``cluster.idx`` block map."""

    def __init__(self, keys: list[str], entries: list[tuple[str, str, int, int]]) -> None:
        self.keys = keys
        self.entries = entries

    @classmethod
    def from_text(cls, text: str) -> "ClusterIndex":
        keys: list[str] = []
        entries: list[tuple[str, str, int, int]] = []
        for line in text.splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            surt_key = parts[0].split(" ", maxsplit=1)[0]
            shard = parts[1]
            offset = int(parts[2])
            length = int(parts[3])
            keys.append(surt_key)
            entries.append((surt_key, shard, offset, length))
        return cls(keys=keys, entries=entries)

    def candidate_blocks(self, domain: str, max_blocks: int = 2) -> list[tuple[str, int, int]]:
        """Locate up to ``max_blocks`` CDX shard byte-ranges covering ``domain``."""
        prefix = domain_to_surt_prefix(domain)
        if not prefix or not self.keys:
            return []
        lo = max(0, bisect.bisect_left(self.keys, prefix + ")") - 1)
        hi = bisect.bisect_left(self.keys, prefix + "-")
        span = hi - lo
        if span <= 0:
            indices = [lo]
        elif span <= max_blocks:
            indices = list(range(lo, min(hi + 1, len(self.entries))))[:max_blocks]
        else:
            # Skip boundary block `lo` when multiple full blocks exist; sample across domain range.
            start = min(lo + 1, len(self.entries) - 1)
            mid = min(hi - 1, lo + span // 2)
            indices = [start] if mid == start else [start, mid]
        return [(self.entries[i][1], self.entries[i][2], self.entries[i][3]) for i in indices[:max_blocks]]

    def platform_blocks(self, platform: str, max_blocks: int = 6) -> list[tuple[str, int, int]]:
        """Locate evenly-spaced CDX shard blocks covering ``*.platform`` tenant subdomains."""
        prefix = domain_to_surt_prefix(platform)
        if not prefix or not self.keys:
            return []
        lo = bisect.bisect_left(self.keys, prefix + ",")
        hi = bisect.bisect_left(self.keys, prefix + "-")
        if hi <= lo:
            idx = max(0, bisect.bisect_left(self.keys, prefix + ")") - 1)
            indices = [idx]
        else:
            all_indices = list(range(lo, min(hi, len(self.entries))))
            if len(all_indices) <= max_blocks:
                indices = all_indices
            else:
                step = (len(all_indices) - 1) / max(1, max_blocks - 1)
                indices = [all_indices[round(i * step)] for i in range(max_blocks)]
        return [(self.entries[i][1], self.entries[i][2], self.entries[i][3]) for i in indices]


def load_cdx_cache(cache_path: Path) -> dict[str, list[str]]:
    """Load cached domain -> refanged URL lists from defanged JSONL cache."""
    cached: dict[str, list[str]] = {}
    if not cache_path.exists():
        return cached
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            domain = str(row["domain"]).lower()
            urls = [refang_url(str(u)) for u in row.get("urls", [])]
            cached[domain] = [u for u in urls if u]
    return cached


def append_cdx_cache(cache_path: Path, items: list[tuple[str, list[str]]]) -> None:
    """Append newly queried domains to disk cache using defanged URLs."""
    if not items:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        for domain, urls in items:
            payload = {
                "domain": domain.lower(),
                "urls": [defang_url(u) for u in urls],
            }
            fh.write(json.dumps(payload, ensure_ascii=True) + "\n")


class CommonCrawlCDXClient:
    """Rate-limited, cached client for retrieving up to N real HTML URLs per domain."""

    def __init__(
        self,
        *,
        crawl_id: str = DEFAULT_CRAWL_ID,
        mode: str = "shard",
        cache_path: Path = Path("data/raw/cdx_cache.jsonl"),
        platform_cache_path: Path = Path("data/raw/cdx_platform_cache.jsonl"),
        files_cache_path: Path = Path("data/raw/cdx_files_cache.jsonl"),
        cluster_idx_path: Path = Path("data/raw/cc_cluster.idx"),
        requests_per_sec: float = 2.0,
        max_retries: int = 3,
        timeout: int = 20,
        offline: bool = False,
        session_factory: Callable[[], requests.Session] | None = None,
    ) -> None:
        if mode not in {"shard", "api"}:
            raise ValueError(f"Unsupported CDX mode: {mode}")
        self.crawl_id = crawl_id
        self.mode = mode
        self.cache_path = cache_path
        self.platform_cache_path = platform_cache_path
        self.files_cache_path = files_cache_path
        self.cluster_idx_path = cluster_idx_path
        self.max_retries = max_retries
        self.timeout = timeout
        self.offline = offline
        self._rate_limiter = RateLimiter(requests_per_sec)
        self._session_factory = session_factory or self._default_session
        self._thread_local = threading.local()
        self._cluster_index: ClusterIndex | None = None
        self._cache = load_cdx_cache(cache_path)
        self._platform_cache = load_cdx_cache(platform_cache_path)
        self._files_cache = load_cdx_cache(files_cache_path)
        self.rate_limited = False

    @staticmethod
    def _default_session() -> requests.Session:
        sess = requests.Session()
        sess.headers.update(_REQUEST_HEADERS)
        return sess

    def _get_session(self) -> requests.Session:
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = self._session_factory()
            self._thread_local.session = sess
        return sess

    def _request_with_backoff(
        self,
        url: str,
        *,
        params: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
    ) -> requests.Response:
        session = self._get_session()
        last_status: int | None = None
        for attempt in range(self.max_retries + 1):
            self._rate_limiter.wait()
            try:
                resp = session.get(url, params=params, headers=headers, timeout=self.timeout)
            except requests.RequestException as exc:
                if attempt >= self.max_retries:
                    raise CDXTransientError(f"CDX request failed after retries: {exc}") from exc
                time.sleep(min(8.0, (2**attempt) * 0.5 + random.uniform(0.0, 0.3)))
                continue

            last_status = resp.status_code
            if resp.status_code in (200, 206, 404):
                return resp
            if resp.status_code == 403:
                raise CDXRateLimitError("HTTP 403 rate-limited/blocked by Common Crawl endpoint.")
            if resp.status_code in _RETRYABLE_STATUS and attempt < self.max_retries:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    delay = float(retry_after)
                else:
                    delay = min(10.0, (2**attempt) * 0.6 + random.uniform(0.0, 0.4))
                time.sleep(delay)
                continue
            if resp.status_code == 429:
                raise CDXRateLimitError("HTTP 429 rate-limited by Common Crawl after retries.")
            raise CDXTransientError(f"CDX HTTP {resp.status_code} after retries.")
        raise CDXTransientError(f"CDX request failed (last status={last_status}).")

    def _ensure_cluster_index(self) -> ClusterIndex:
        if self._cluster_index is not None:
            return self._cluster_index
        if not self.cluster_idx_path.exists():
            self.cluster_idx_path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://data.commoncrawl.org/cc-index/collections/{self.crawl_id}/indexes/cluster.idx"
            resp = self._get_session().get(url, timeout=60)
            resp.raise_for_status()
            self.cluster_idx_path.write_bytes(resp.content)
        self._cluster_index = ClusterIndex.from_text(self.cluster_idx_path.read_text(encoding="utf-8"))
        return self._cluster_index

    @staticmethod
    def _sample_candidates(
        candidates: list[str],
        *,
        domain: str,
        max_urls: int,
        seed: int,
        diversify_by_ext: bool,
    ) -> list[str]:
        deduped = list(dict.fromkeys(candidates))
        if len(deduped) <= max_urls:
            return deduped
        rng = random.Random(f"{seed}:{domain}")
        if not diversify_by_ext:
            return rng.sample(deduped, max_urls)

        # Round-robin across file extensions (rarer/non-PDF extensions ordered first) so PDFs don't crowd out archives/binaries.
        by_ext: dict[str, list[str]] = {}
        for u in deduped:
            by_ext.setdefault(extract_file_extension(u), []).append(u)
        for bucket in by_ext.values():
            rng.shuffle(bucket)
        ext_order = sorted(by_ext.keys(), key=lambda e: (e == "pdf", len(by_ext[e]), e))
        selected: list[str] = []
        while len(selected) < max_urls:
            progressed = False
            for ext in ext_order:
                bucket = by_ext[ext]
                if bucket:
                    selected.append(bucket.pop())
                    progressed = True
                    if len(selected) >= max_urls:
                        break
            if not progressed:
                break
        return selected

    def _query_domain_shard_filtered(
        self,
        domain: str,
        max_urls: int,
        seed: int,
        *,
        predicate: Callable[[dict[str, object]], bool],
        diversify_by_ext: bool = False,
        max_blocks: int = 2,
    ) -> list[str]:
        index = self._ensure_cluster_index()
        blocks = index.candidate_blocks(domain, max_blocks=max_blocks)
        if not blocks:
            return []

        prefix = domain_to_surt_prefix(domain)
        base_url = f"https://data.commoncrawl.org/cc-index/collections/{self.crawl_id}/indexes/"
        candidates: list[str] = []

        for shard, offset, length in blocks:
            resp = self._request_with_backoff(
                base_url + shard,
                headers={"Range": f"bytes={offset}-{offset + length - 1}"},
            )
            if resp is None or resp.status_code not in (200, 206):
                continue
            try:
                raw_text = gzip.decompress(resp.content).decode("utf-8", errors="ignore")
            except OSError:
                continue
            for row in raw_text.splitlines():
                parts = row.split(" ", maxsplit=2)
                if len(parts) < 3:
                    continue
                rk = parts[0]
                if not (rk.startswith(prefix + ")") or rk.startswith(prefix + ",") or rk.startswith(prefix + ":")):
                    continue
                try:
                    meta = json.loads(parts[2])
                except json.JSONDecodeError:
                    continue
                if not predicate(meta):
                    continue
                url = str(meta.get("url", "")).strip()
                if _is_valid_http_url(url):
                    candidates.append(url)
            if not diversify_by_ext and len(candidates) >= max(25, max_urls * 5):
                break

        return self._sample_candidates(
            candidates,
            domain=domain,
            max_urls=max_urls,
            seed=seed,
            diversify_by_ext=diversify_by_ext,
        )

    def _query_domain_shard(self, domain: str, max_urls: int, seed: int) -> list[str]:
        return self._query_domain_shard_filtered(
            domain,
            max_urls,
            seed,
            predicate=is_status_200_html,
            diversify_by_ext=False,
            max_blocks=2,
        )

    def _query_domain_files_shard(self, domain: str, max_urls: int, seed: int) -> list[str]:
        return self._query_domain_shard_filtered(
            domain,
            max_urls,
            seed,
            predicate=is_status_200_download_file,
            diversify_by_ext=True,
            max_blocks=2,
        )

    def _query_domain_api_filtered(
        self,
        domain: str,
        max_urls: int,
        seed: int,
        *,
        filters: list[str],
        predicate: Callable[[dict[str, object]], bool],
        diversify_by_ext: bool = False,
    ) -> list[str]:
        api_url = f"https://index.commoncrawl.org/{self.crawl_id}-index"
        resp = self._request_with_backoff(
            api_url,
            params={
                "url": domain,
                "matchType": "domain",
                "output": "json",
                "fl": "url,status,mime,mime-detected",
                "filter": filters,
                "limit": max(50, max_urls * 10) if diversify_by_ext else max(25, max_urls * 5),
            },
        )
        if resp is None or resp.status_code != 200:
            return []
        candidates: list[str] = []
        for line in resp.text.splitlines():
            if not line.strip():
                continue
            try:
                meta = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not predicate(meta):
                continue
            url = str(meta.get("url", "")).strip()
            if _is_valid_http_url(url):
                candidates.append(url)

        return self._sample_candidates(
            candidates,
            domain=domain,
            max_urls=max_urls,
            seed=seed,
            diversify_by_ext=diversify_by_ext,
        )

    def _query_domain_api(self, domain: str, max_urls: int, seed: int) -> list[str]:
        return self._query_domain_api_filtered(
            domain,
            max_urls,
            seed,
            filters=["=status:200", "=mime:text/html"],
            predicate=is_status_200_html,
            diversify_by_ext=False,
        )

    def _query_domain_files_api(self, domain: str, max_urls: int, seed: int) -> list[str]:
        return self._query_domain_api_filtered(
            domain,
            max_urls,
            seed,
            filters=["=status:200", "!=mime:text/html"],
            predicate=is_status_200_download_file,
            diversify_by_ext=True,
        )

    def query_domain(self, domain: str, max_urls: int = 5, seed: int = 42) -> list[str]:
        """Return up to ``max_urls`` real status-200 HTML URLs for ``domain`` (cached on disk)."""
        norm_domain = domain.lower().strip().rstrip(".")
        if norm_domain in self._cache:
            return self._cache[norm_domain][:max_urls]
        if self.offline:
            return []

        if self.mode == "shard":
            urls = self._query_domain_shard(norm_domain, max_urls=max_urls, seed=seed)
        else:
            urls = self._query_domain_api(norm_domain, max_urls=max_urls, seed=seed)
        self._cache[norm_domain] = urls
        append_cdx_cache(self.cache_path, [(norm_domain, urls)])
        return urls

    def _collect_cached_domain_urls(
        self,
        domains: list[str],
        *,
        cache: dict[str, list[str]],
        cache_path: Path,
        query_fn: Callable[[str, int, int], list[str]],
        target_urls: int,
        max_urls_per_domain: int,
        seed: int,
        workers: int,
        max_domains_to_probe: int | None = None,
    ) -> dict[str, list[str]]:
        """Shared batch worker + persistent disk-cache collector for per-domain CDX queries."""
        results: dict[str, list[str]] = {}
        total_collected = 0
        pending_domains: list[str] = []

        for dom in domains:
            norm = dom.lower().strip().rstrip(".")
            if norm in cache:
                urls = cache[norm][:max_urls_per_domain]
                if urls:
                    results[norm] = urls
                    total_collected += len(urls)
                    if total_collected >= target_urls:
                        return results
            else:
                pending_domains.append(norm)

        if self.offline or not pending_domains:
            return results

        if max_domains_to_probe is not None and len(pending_domains) > max_domains_to_probe:
            pending_domains = pending_domains[:max_domains_to_probe]

        if self.mode == "shard":
            self._ensure_cluster_index()

        # Process pending domains in bounded batches so we stop cleanly once target_urls is met.
        batch_size = max(workers * 4, 20)
        cursor = 0
        while total_collected < target_urls and cursor < len(pending_domains):
            batch = pending_domains[cursor : cursor + batch_size]
            cursor += batch_size

            newly_cached: list[tuple[str, list[str]]] = []
            rate_limited = False
            if workers <= 1:
                for dom in batch:
                    try:
                        urls = query_fn(dom, max_urls_per_domain, seed)
                    except CDXRateLimitError:
                        rate_limited = True
                        break
                    except CDXTransientError:
                        # Do not poison cache with [] on transient 5xx/timeout errors.
                        continue
                    cache[dom] = urls
                    newly_cached.append((dom, urls))
                    if urls:
                        results[dom] = urls
                        total_collected += len(urls)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    future_map = {
                        pool.submit(query_fn, dom, max_urls_per_domain, seed): dom
                        for dom in batch
                    }
                    batch_out: dict[str, list[str] | None] = {}
                    for fut in as_completed(future_map):
                        dom = future_map[fut]
                        try:
                            batch_out[dom] = fut.result()
                        except CDXRateLimitError:
                            rate_limited = True
                            batch_out[dom] = None
                        except CDXTransientError:
                            batch_out[dom] = None
                    for dom in batch:
                        urls_opt = batch_out.get(dom)
                        if urls_opt is None:
                            continue
                        cache[dom] = urls_opt
                        newly_cached.append((dom, urls_opt))
                        if urls_opt:
                            results[dom] = urls_opt
                            total_collected += len(urls_opt)

            append_cdx_cache(cache_path, newly_cached)
            if rate_limited:
                self.rate_limited = True
                break

        return results

    def collect_for_domains(
        self,
        domains: list[str],
        *,
        target_urls: int,
        max_urls_per_domain: int = 5,
        seed: int = 42,
        workers: int = 2,
    ) -> dict[str, list[str]]:
        """Collect status-200 HTML CDX URLs across ``domains`` until ``target_urls`` total URLs are gathered."""
        query_fn = self._query_domain_shard if self.mode == "shard" else self._query_domain_api
        return self._collect_cached_domain_urls(
            domains,
            cache=self._cache,
            cache_path=self.cache_path,
            query_fn=query_fn,
            target_urls=target_urls,
            max_urls_per_domain=max_urls_per_domain,
            seed=seed,
            workers=workers,
        )

    def collect_files_for_domains(
        self,
        domains: list[str],
        *,
        target_urls: int = 500,
        max_urls_per_domain: int = 5,
        seed: int = 42,
        workers: int = 2,
        max_domains_to_probe: int | None = None,
    ) -> dict[str, list[str]]:
        """Collect status-200 non-HTML file/download CDX URLs across ``domains``."""
        query_fn = self._query_domain_files_shard if self.mode == "shard" else self._query_domain_files_api
        return self._collect_cached_domain_urls(
            domains,
            cache=self._files_cache,
            cache_path=self.files_cache_path,
            query_fn=query_fn,
            target_urls=target_urls,
            max_urls_per_domain=max_urls_per_domain,
            seed=seed,
            workers=workers,
            max_domains_to_probe=max_domains_to_probe,
        )

    def _query_platform_shard(
        self,
        platform: str,
        *,
        blocks_per_platform: int,
        max_urls_per_tenant: int,
        max_urls_total: int,
        seed: int,
    ) -> list[str]:
        index = self._ensure_cluster_index()
        blocks = index.platform_blocks(platform, max_blocks=blocks_per_platform)
        prefix = domain_to_surt_prefix(platform)
        base_url = f"https://data.commoncrawl.org/cc-index/collections/{self.crawl_id}/indexes/"

        by_host: dict[str, list[str]] = {}
        for shard, offset, length in blocks:
            resp = self._request_with_backoff(
                base_url + shard,
                headers={"Range": f"bytes={offset}-{offset + length - 1}"},
            )
            if resp.status_code not in (200, 206):
                continue
            try:
                raw_text = gzip.decompress(resp.content).decode("utf-8", errors="ignore")
            except OSError:
                continue
            for row in raw_text.splitlines():
                parts = row.split(" ", maxsplit=2)
                if len(parts) < 3:
                    continue
                rk = parts[0]
                if not rk.startswith(prefix + ","):
                    continue
                try:
                    meta = json.loads(parts[2])
                except json.JSONDecodeError:
                    continue
                if not is_status_200_html(meta):
                    continue
                url = str(meta.get("url", "")).strip()
                if not _is_valid_http_url(url):
                    continue
                host = (urlsplit(url).hostname or "").lower()
                if host == platform or not host.endswith("." + platform):
                    continue
                by_host.setdefault(host, []).append(url)

        # Sample evenly across distinct tenant subdomains, capping each tenant.
        rng = random.Random(f"{seed}:plat:{platform}")
        hosts = sorted(by_host.keys())
        rng.shuffle(hosts)
        selected: list[str] = []
        for host in hosts:
            uniq = list(dict.fromkeys(by_host[host]))
            if len(uniq) > max_urls_per_tenant:
                uniq = rng.sample(uniq, max_urls_per_tenant)
            selected.extend(uniq)
            if len(selected) >= max_urls_total:
                break
        return selected[:max_urls_total]

    def _query_platform_api(
        self,
        platform: str,
        *,
        max_urls_per_tenant: int,
        max_urls_total: int,
        seed: int,
    ) -> list[str]:
        api_url = f"https://index.commoncrawl.org/{self.crawl_id}-index"
        resp = self._request_with_backoff(
            api_url,
            params={
                "url": f"*.{platform}",
                "output": "json",
                "fl": "url,status,mime,mime-detected",
                "filter": ["=status:200", "=mime:text/html"],
                "limit": max(100, max_urls_total * 2),
            },
        )
        if resp.status_code != 200:
            return []
        by_host: dict[str, list[str]] = {}
        for line in resp.text.splitlines():
            if not line.strip():
                continue
            try:
                meta = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not is_status_200_html(meta):
                continue
            url = str(meta.get("url", "")).strip()
            if not _is_valid_http_url(url):
                continue
            host = (urlsplit(url).hostname or "").lower()
            if host.endswith("." + platform):
                by_host.setdefault(host, []).append(url)

        rng = random.Random(f"{seed}:plat:{platform}")
        hosts = sorted(by_host.keys())
        rng.shuffle(hosts)
        selected: list[str] = []
        for host in hosts:
            uniq = list(dict.fromkeys(by_host[host]))
            if len(uniq) > max_urls_per_tenant:
                uniq = rng.sample(uniq, max_urls_per_tenant)
            selected.extend(uniq)
            if len(selected) >= max_urls_total:
                break
        return selected[:max_urls_total]

    def collect_platform_hosted_urls(
        self,
        platforms: tuple[str, ...] = PLATFORM_HOSTED_DOMAINS,
        *,
        blocks_per_platform: int = 5,
        max_urls_per_tenant: int = 5,
        max_urls_per_platform: int = 120,
        seed: int = 42,
    ) -> dict[str, list[str]]:
        """Collect status-200 HTML benign URLs hosted on free user-content platforms."""
        results: dict[str, list[str]] = {}
        newly_cached: list[tuple[str, list[str]]] = []

        for plat in platforms:
            norm_plat = plat.lower().strip(".")
            if norm_plat in self._platform_cache:
                results[norm_plat] = self._platform_cache[norm_plat]
                continue
            if self.offline:
                results[norm_plat] = []
                continue

            try:
                if self.mode == "shard":
                    urls = self._query_platform_shard(
                        norm_plat,
                        blocks_per_platform=blocks_per_platform,
                        max_urls_per_tenant=max_urls_per_tenant,
                        max_urls_total=max_urls_per_platform,
                        seed=seed,
                    )
                else:
                    urls = self._query_platform_api(
                        norm_plat,
                        max_urls_per_tenant=max_urls_per_tenant,
                        max_urls_total=max_urls_per_platform,
                        seed=seed,
                    )
            except CDXRateLimitError:
                self.rate_limited = True
                break
            except CDXTransientError:
                continue

            self._platform_cache[norm_plat] = urls
            newly_cached.append((norm_plat, urls))
            results[norm_plat] = urls

        append_cdx_cache(self.platform_cache_path, newly_cached)
        return results
