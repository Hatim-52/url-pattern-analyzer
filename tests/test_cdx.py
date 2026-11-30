"""Offline unit tests for Common Crawl CDX client (all HTTP responses mocked)."""

import gzip
import json
from pathlib import Path
from unittest.mock import MagicMock

from url_analyzer.cdx import (
    CDXRateLimitError,
    ClusterIndex,
    CommonCrawlCDXClient,
    domain_to_surt_prefix,
    extract_file_extension,
    is_executable_extension,
    is_status_200_download_file,
    is_status_200_html,
)


def _mock_response(status_code: int, content: bytes = b"", text: str = "", headers: dict[str, str] | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = content
    resp.text = text
    resp.headers = headers or {}
    return resp


def test_domain_to_surt_and_status_html_filter() -> None:
    assert domain_to_surt_prefix("sub.example.co.uk") == "uk,co,example,sub"
    assert is_status_200_html({"status": "200", "mime": "text/html"}) is True
    assert is_status_200_html({"status": "200", "mime": "text/html; charset=utf-8"}) is True
    assert is_status_200_html({"status": "200", "mime": "application/xhtml+xml"}) is True
    assert is_status_200_html({"status": "301", "mime": "text/html"}) is False
    assert is_status_200_html({"status": "200", "mime": "application/pdf"}) is False


def test_cluster_index_and_shard_lookup_with_cache(tmp_path: Path) -> None:
    cluster_path = tmp_path / "cluster.idx"
    cluster_path.write_text(
        "com,alpha)/ 20261101\tcdx-00000.gz\t0\t100\t1\n"
        "com,example)/ 20261101\tcdx-00001.gz\t500\t300\t2\n"
        "com,zeta)/ 20261101\tcdx-00002.gz\t900\t100\t3\n",
        encoding="utf-8",
    )

    idx = ClusterIndex.from_text(cluster_path.read_text(encoding="utf-8"))
    assert idx.candidate_blocks("example.com") == [("cdx-00000.gz", 0, 100), ("cdx-00001.gz", 500, 300)]

    cdx_lines = "\n".join(
        [
            'com,example)/ 20261101 {"url": "https://example.com/", "status": "200", "mime": "text/html"}',
            'com,example)/about 20261101 {"url": "https://example.com/about", "status": "200", "mime": "text/html"}',
            'com,example)/redir 20261101 {"url": "https://example.com/old", "status": "301", "mime": "text/html"}',
            'com,example)/doc.pdf 20261101 {"url": "https://example.com/doc.pdf", "status": "200", "mime": "application/pdf"}',
            'com,example)/b1 20261101 {"url": "https://example.com/b1", "status": "200", "mime": "text/html"}',
            'com,example)/b2 20261101 {"url": "https://example.com/b2", "status": "200", "mime": "text/html"}',
            'com,example)/b3 20261101 {"url": "https://example.com/b3", "status": "200", "mime": "text/html"}',
            'com,example)/b4 20261101 {"url": "https://example.com/b4", "status": "200", "mime": "text/html"}',
        ]
    ).encode("utf-8")
    gz_bytes = gzip.compress(cdx_lines)

    mock_session = MagicMock()
    mock_session.get.return_value = _mock_response(206, content=gz_bytes)

    cache_path = tmp_path / "cdx_cache.jsonl"
    client = CommonCrawlCDXClient(
        mode="shard",
        cache_path=cache_path,
        cluster_idx_path=cluster_path,
        requests_per_sec=0.0,
        session_factory=lambda: mock_session,
    )

    urls = client.query_domain("example.com", max_urls=5, seed=42)
    assert len(urls) == 5
    assert all("doc.pdf" not in u and "/old" not in u for u in urls)
    calls_after_first = mock_session.get.call_count

    # Cache file must store defanged URLs.
    cache_raw = cache_path.read_text(encoding="utf-8")
    assert "hxxps://" in cache_raw
    assert "https://" not in cache_raw

    # Second query or fresh client must hit disk cache with zero HTTP calls.
    client2 = CommonCrawlCDXClient(
        mode="shard",
        cache_path=cache_path,
        cluster_idx_path=cluster_path,
        requests_per_sec=0.0,
        session_factory=lambda: mock_session,
    )
    urls2 = client2.query_domain("example.com", max_urls=5, seed=42)
    assert urls2 == urls
    assert mock_session.get.call_count == calls_after_first


def test_cdx_api_mode_handles_rate_limit_retry(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("url_analyzer.cdx.time.sleep", lambda _secs: None)

    api_body = "\n".join(
        [
            json.dumps({"url": "https://docs.python.org/3/", "status": "200", "mime": "text/html"}),
            json.dumps({"url": "https://docs.python.org/3/img.png", "status": "200", "mime": "image/png"}),
        ]
    )
    mock_session = MagicMock()
    mock_session.get.side_effect = [
        _mock_response(429, headers={"Retry-After": "0"}),
        _mock_response(200, text=api_body),
    ]

    client = CommonCrawlCDXClient(
        mode="api",
        cache_path=tmp_path / "cdx_cache.jsonl",
        requests_per_sec=0.0,
        max_retries=2,
        session_factory=lambda: mock_session,
    )
    urls = client.query_domain("python.org", max_urls=5, seed=42)
    assert urls == ["https://docs.python.org/3/"]
    assert mock_session.get.call_count == 2


def test_403_does_not_poison_cache(tmp_path: Path) -> None:
    import pytest

    mock_session = MagicMock()
    mock_session.get.return_value = _mock_response(403, text="Request blocked")

    cache_path = tmp_path / "cdx_cache.jsonl"
    client = CommonCrawlCDXClient(
        mode="api",
        cache_path=cache_path,
        requests_per_sec=0.0,
        session_factory=lambda: mock_session,
    )
    with pytest.raises(CDXRateLimitError):
        client.query_domain("example.com", max_urls=5, seed=42)
    assert not cache_path.exists()

    # Batch collector halts gracefully on 403 without writing empty entries.
    res = client.collect_for_domains(["example.com", "python.org"], target_urls=10, workers=1)
    assert res == {}
    assert client.rate_limited is True
    assert not cache_path.exists()


def test_collect_platform_hosted_urls_mocked_and_cached(tmp_path: Path) -> None:
    cluster_path = tmp_path / "cluster.idx"
    cluster_path.write_text(
        "io,github,alice)/ 20261101\tcdx-00010.gz\t0\t200\t1\n"
        "io,github,bob)/ 20261101\tcdx-00010.gz\t200\t200\t2\n",
        encoding="utf-8",
    )
    shard_lines = "\n".join(
        [
            'io,github,alice)/ 20261101 {"url": "https://alice.github.io/", "status": "200", "mime": "text/html"}',
            'io,github,alice)/p1 20261101 {"url": "https://alice.github.io/docs", "status": "200", "mime": "text/html"}',
            'io,github,alice)/p2 20261101 {"url": "https://alice.github.io/bad.pdf", "status": "200", "mime": "application/pdf"}',
            'io,github,bob)/ 20261101 {"url": "https://bob.github.io/blog", "status": "200", "mime": "text/html"}',
        ]
    ).encode("utf-8")
    mock_session = MagicMock()
    mock_session.get.return_value = _mock_response(206, content=gzip.compress(shard_lines))

    plat_cache = tmp_path / "cdx_platform_cache.jsonl"
    client = CommonCrawlCDXClient(
        mode="shard",
        cache_path=tmp_path / "cdx_cache.jsonl",
        platform_cache_path=plat_cache,
        cluster_idx_path=cluster_path,
        requests_per_sec=0.0,
        session_factory=lambda: mock_session,
    )
    res = client.collect_platform_hosted_urls(("github.io",), blocks_per_platform=1, max_urls_per_tenant=5)
    assert len(res["github.io"]) == 3
    assert "https://alice.github.io/bad.pdf" not in res["github.io"]
    assert plat_cache.exists()
    assert "hxxps://" in plat_cache.read_text(encoding="utf-8")

    # Offline client reads from cached platform file without HTTP requests.
    calls = mock_session.get.call_count
    offline_client = CommonCrawlCDXClient(
        mode="shard",
        cache_path=tmp_path / "cdx_cache.jsonl",
        platform_cache_path=plat_cache,
        cluster_idx_path=cluster_path,
        offline=True,
        session_factory=lambda: mock_session,
    )
    res2 = offline_client.collect_platform_hosted_urls(("github.io",))
    assert res2 == res
    assert mock_session.get.call_count == calls


def test_file_download_filter_and_extension_helpers() -> None:
    assert extract_file_extension("hxxps://example[.]com/files/report[.]PDF") == "pdf"
    assert extract_file_extension("https://example.com/dl/app-1.0.tar.gz?x=1") == "tar.gz"
    assert extract_file_extension("https://example.com/download?id=99") == "<none>"
    assert is_executable_extension("exe") is True
    assert is_executable_extension("https://example.com/dl/setup.msi") is True
    assert is_executable_extension("pdf") is False

    assert is_status_200_download_file({"url": "https://ex.com/a.pdf", "status": "200", "mime": "application/pdf"}) is True
    assert is_status_200_download_file({"url": "https://ex.com/a.zip", "status": "200", "mime": "application/zip"}) is True
    assert is_status_200_download_file({"url": "https://ex.com/a.bin", "status": "200", "mime": "application/octet-stream"}) is True
    assert is_status_200_download_file({"url": "https://ex.com/setup.sh", "status": "200", "mime": "text/plain"}) is True
    assert is_status_200_download_file({"url": "https://ex.com/robots.txt", "status": "200", "mime": "text/x-robots"}) is False
    assert is_status_200_download_file({"url": "https://ex.com/robots.txt", "status": "200", "mime": "text/plain"}) is False
    assert is_status_200_download_file({"url": "https://ex.com/index.html", "status": "200", "mime": "text/html"}) is False
    assert is_status_200_download_file({"url": "https://ex.com/app.png", "status": "200", "mime": "image/png"}) is False
    assert is_status_200_download_file({"url": "https://ex.com/a.pdf", "status": "404", "mime": "application/pdf"}) is False


def test_collect_files_for_domains_shard_diversifies_extensions_and_caches(tmp_path: Path) -> None:
    cluster_path = tmp_path / "cluster.idx"
    cluster_path.write_text(
        "com,alpha)/ 20261101\tcdx-00000.gz\t0\t100\t1\n"
        "com,example)/ 20261101\tcdx-00001.gz\t500\t300\t2\n"
        "com,zeta)/ 20261101\tcdx-00002.gz\t900\t100\t3\n",
        encoding="utf-8",
    )
    shard_rows = [
        'com,example)/robots.txt 20261101 {"url": "https://example.com/robots.txt", "status": "200", "mime": "text/x-robots"}',
        'com,example)/ 20261101 {"url": "https://example.com/", "status": "200", "mime": "text/html"}',
        'com,example)/dl/pkg.zip 20261101 {"url": "https://example.com/dl/pkg.zip", "status": "200", "mime": "application/zip"}',
        'com,example)/dl/tool.exe 20261101 {"url": "https://example.com/dl/tool.exe", "status": "200", "mime": "application/octet-stream"}',
    ] + [
        f'com,example)/doc{i}.pdf 20261101 {{"url": "https://example.com/doc{i}.pdf", "status": "200", "mime": "application/pdf"}}'
        for i in range(8)
    ]
    mock_session = MagicMock()
    mock_session.get.return_value = _mock_response(206, content=gzip.compress("\n".join(shard_rows).encode("utf-8")))

    files_cache = tmp_path / "cdx_files_cache.jsonl"
    client = CommonCrawlCDXClient(
        mode="shard",
        cache_path=tmp_path / "cdx_cache.jsonl",
        platform_cache_path=tmp_path / "cdx_platform_cache.jsonl",
        files_cache_path=files_cache,
        cluster_idx_path=cluster_path,
        requests_per_sec=0.0,
        session_factory=lambda: mock_session,
    )
    collected = client.collect_files_for_domains(["example.com"], target_urls=20, max_urls_per_domain=5, seed=42, workers=1)
    assert len(collected["example.com"]) == 5
    # Non-PDF extensions must not be crowded out by the 8 PDFs.
    assert "https://example.com/dl/pkg.zip" in collected["example.com"]
    assert "https://example.com/dl/tool.exe" in collected["example.com"]
    assert all("robots.txt" not in u for u in collected["example.com"])
    assert "hxxps://" in files_cache.read_text(encoding="utf-8")

    # Offline client reads from cache with zero HTTP calls.
    calls = mock_session.get.call_count
    offline_client = CommonCrawlCDXClient(
        mode="shard",
        cache_path=tmp_path / "cdx_cache.jsonl",
        platform_cache_path=tmp_path / "cdx_platform_cache.jsonl",
        files_cache_path=files_cache,
        cluster_idx_path=cluster_path,
        offline=True,
        session_factory=lambda: mock_session,
    )
    assert offline_client.collect_files_for_domains(["example.com"], max_urls_per_domain=5) == collected
    assert mock_session.get.call_count == calls

