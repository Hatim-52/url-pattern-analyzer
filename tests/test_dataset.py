"""Unit tests for dataset parsing, domain-grouped splitting, balance, and defanging."""

import json
from pathlib import Path

from url_analyzer.dataset import (
    UrlRecord,
    build_benign_records_from_cdx,
    build_splits,
    cap_by_host_shape,
    cap_by_template,
    compute_precision_at_ratio,
    dedupe_and_cap_records,
    extract_group_key,
    normalize_host_shape,
    normalize_path_template,
    normalize_valid_url,
    parse_phishtank_csv,
    parse_plain_url_lines,
    parse_tranco_csv,
    parse_urlhaus_csv,
    write_jsonl,
)


def test_extract_group_key_handles_subdomains_psl_and_ips() -> None:
    assert extract_group_key("https://login.sub.example.co.uk/auth") == "example.co.uk"
    assert extract_group_key("hxxps://evil[.]github[.]io/phish") == "evil.github.io"
    assert extract_group_key("http://192.168.1.50:8080/payload.bin") == "192.168.1.50"


def test_normalize_valid_url_filters_invalid_and_preserves_path_case() -> None:
    assert normalize_valid_url("HTTPS://Evil.COM/Login/CaseSensitive?Token=AbC") == (
        "https://evil.com/Login/CaseSensitive?Token=AbC"
    )
    assert normalize_valid_url("javascript:alert(1)") is None
    assert normalize_valid_url("http://bad host.com/test") is None


def test_feed_parsers() -> None:
    plain = parse_plain_url_lines(
        ["# comment", "https://phish1.example.com/login", "invalid-line", "http://1.2.3.4/a"],
        source="openphish",
    )
    assert len(plain) == 2

    uh_csv = '# header\nid,dateadded,url,url_status\n1,2026-11-01,http://mal.example.org/bin.exe,online\n'
    uh = parse_urlhaus_csv(uh_csv)
    assert len(uh) == 1
    assert uh[0].group_key == "example.org"

    pt_csv = "phish_id,url,verified\n100,https://fake-bank.example.net/signin,yes\n"
    pt = parse_phishtank_csv(pt_csv)
    assert len(pt) == 1
    assert pt[0].source == "phishtank"

    tranco = parse_tranco_csv("1,google.com\n2,cloudflare.com\n3,google.com\n")
    assert tranco == ["google.com", "cloudflare.com"]


def test_dedupe_and_cap_per_domain() -> None:
    records = [
        UrlRecord(url=f"http://spam.com/p{i}", label=1, source="openphish", group_key="spam.com")
        for i in range(10)
    ] + [
        UrlRecord(url="http://spam.com/p0", label=1, source="threatview", group_key="spam.com"),
        UrlRecord(url="http://other.org/x", label=1, source="openphish", group_key="other.org"),
    ]
    capped = dedupe_and_cap_records(records, max_per_domain=3, seed=42)
    spam_count = sum(1 for r in capped if r.group_key == "spam.com")
    assert spam_count == 3
    assert len(capped) == 4


def test_compute_precision_at_ratio() -> None:
    # Recall=0.90, FPR=0.01 at 1:100 => 0.90 / (0.90 + 100 * 0.01) = 0.90 / 1.90
    p = compute_precision_at_ratio(recall=0.90, fpr=0.01, ratio=100)
    assert abs(p - (0.90 / 1.90)) < 1e-9
    assert compute_precision_at_ratio(recall=0.0, fpr=0.0, ratio=100) == 0.0


def _alpha_tag(idx: int) -> str:
    return chr(97 + (idx // 26)) + chr(97 + (idx % 26))


def test_build_splits_domain_isolated_cdx_benign_and_pool(tmp_path: Path) -> None:
    mal = []
    for i in range(40):
        tag = _alpha_tag(i)
        dom = f"evil{tag}.net"
        mal.append(UrlRecord(url=f"https://sub.{dom}/l{tag}?id={i}", label=1, source="openphish", group_key=dom))
        if i % 2 == 0:
            mal.append(UrlRecord(url=f"http://{dom}/v{tag}.php", label=1, source="threatview", group_key=dom))

    cdx_map = {
        f"legit{_alpha_tag(i)}.com": [f"https://www.legit{_alpha_tag(i)}.com/sec_{_alpha_tag(i)}/p_{_alpha_tag(k)}" for k in range(5)]
        for i in range(80)
    }
    benign = build_benign_records_from_cdx(
        cdx_map,
        forbidden_urls=set(),
        forbidden_domains={r.group_key for r in mal},
        max_per_domain=5,
        seed=42,
    )

    train, test, pool, stats = build_splits(
        mal,
        benign,
        train_ratio=0.70,
        max_per_class=60,
        benign_pool_target=100,
        seed=42,
    )

    assert stats["domain_overlap_train_test"] == 0
    assert stats["domain_overlap_train_pool"] == 0
    assert stats["train_malicious"] == stats["train_benign"]
    assert stats["test_malicious"] == stats["test_benign"]
    assert stats["test_benign_pool_total"] == 100
    assert stats["benign_sources"] == {"commoncrawl_cdx": stats["train_benign"] + stats["test_benign"] + 100}

    train_domains = {r.group_key for r in train}
    test_domains = {r.group_key for r in test}
    pool_domains = {r.group_key for r in pool}
    assert train_domains.isdisjoint(test_domains)
    assert train_domains.isdisjoint(pool_domains)
    assert test_domains.isdisjoint(pool_domains)
    assert stats["template_overlap_train_test"] == 0
    assert stats["template_overlap_train_pool"] == 0

    out_file = tmp_path / "train.jsonl"
    write_jsonl(out_file, train)
    first_row = json.loads(out_file.read_text(encoding="utf-8").splitlines()[0])
    assert "http://" not in first_row["url"]
    assert "https://" not in first_row["url"]
    assert "[.]" in first_row["url"]


def test_normalize_path_template_and_joint_template_split() -> None:
    assert normalize_path_template("https://evil.com") == "/"
    assert normalize_path_template("https://evil.com/") == "/"
    assert normalize_path_template("https://evil.com/users/550e8400-e29b-41d4-a716-446655440000/profile") == "/users/<UUID>/profile"
    assert normalize_path_template("https://evil.com/help/a1b2c3d4e5f60708/item123") == "/help/<HEX>/item<NUM>"

    # 12 malicious URLs sharing one normalized template across 12 distinct domains must cap at 5
    # and stay together on one side of train/test.
    mal = [
        UrlRecord(url=f"https://camp{i}.net/appeals/{1000+i}/submit", label=1, source="openphish", group_key=f"camp{i}.net")
        for i in range(12)
    ] + [
        UrlRecord(url=f"https://uniq{_alpha_tag(i)}.net/path_{_alpha_tag(i)}/login.php", label=1, source="phishing_db", group_key=f"uniq{_alpha_tag(i)}.net")
        for i in range(20)
    ]
    capped_mal = cap_by_template(mal, max_per_template=5, seed=42)
    appeal_hits = [r for r in capped_mal if normalize_path_template(r.url) == "/appeals/<NUM>/submit"]
    assert len(appeal_hits) == 5

    cdx_map = {f"legit{_alpha_tag(i)}.com": [f"https://www.legit{_alpha_tag(i)}.com/sec_{_alpha_tag(i)}/p_{_alpha_tag(k)}" for k in range(3)] for i in range(40)}
    benign = build_benign_records_from_cdx(
        cdx_map,
        forbidden_urls=set(),
        forbidden_domains={r.group_key for r in mal},
        max_per_domain=5,
        seed=42,
    )
    train, test, pool, stats = build_splits(
        mal,
        benign,
        train_ratio=0.70,
        max_per_class=40,
        max_per_template=5,
        benign_pool_target=30,
        seed=42,
    )
    assert stats["template_overlap_train_test"] == 0
    assert stats["domain_overlap_train_test"] == 0
    train_tpls = {normalize_path_template(r.url) for r in train} - {"/"}
    test_tpls = {normalize_path_template(r.url) for r in test} - {"/"}
    pool_tpls = {normalize_path_template(r.url) for r in pool} - {"/"}
    assert train_tpls.isdisjoint(test_tpls)
    assert train_tpls.isdisjoint(pool_tpls)


def test_platform_stratum_splits_and_domain_template_isolation() -> None:
    mal = [
        UrlRecord(url=f"https://bad{_alpha_tag(i)}.net/path_{_alpha_tag(i)}/l", label=1, source="phishing_db", group_key=f"bad{_alpha_tag(i)}.net")
        for i in range(40)
    ]
    general_cdx = {
        f"legit{_alpha_tag(i)}.com": [f"https://www.legit{_alpha_tag(i)}.com/sec_{_alpha_tag(i)}/item_{_alpha_tag(k)}" for k in range(3)]
        for i in range(40)
    }
    plat_cdx = {
        "github.io": [f"https://dev{_alpha_tag(i)}.github.io/proj_{_alpha_tag(i)}" for i in range(15)],
        "vercel.app": [f"https://app{_alpha_tag(i)}.vercel.app/view_{_alpha_tag(i)}" for i in range(15)],
    }
    ben_general = build_benign_records_from_cdx(
        general_cdx,
        forbidden_urls=set(),
        forbidden_domains={r.group_key for r in mal},
        source="commoncrawl_cdx",
    )
    ben_plat = build_benign_records_from_cdx(
        plat_cdx,
        forbidden_urls=set(),
        forbidden_domains={r.group_key for r in mal},
        source="commoncrawl_cdx_platform",
    )
    train, test, pool, stats = build_splits(
        mal,
        ben_general + ben_plat,
        train_ratio=0.70,
        max_per_class=40,
        max_per_template=5,
        benign_pool_target=40,
        seed=42,
    )
    assert stats["domain_overlap_train_test"] == 0
    assert stats["template_overlap_train_test"] == 0
    assert stats["host_shape_overlap_train_test"] == 0
    by_split = stats["platform_hosted_benign_by_split"]
    assert by_split["train"] > 0
    assert by_split["test"] > 0
    assert by_split["test_benign_pool"] > 0
    by_plat = stats["platform_hosted_benign_by_platform"]
    assert by_plat["github.io"] > 0 and by_plat["vercel.app"] > 0


def test_normalize_host_shape_and_joint_host_shape_split() -> None:
    # Raw IP literals keep distinct shapes so threat feeds are not globally collapsed.
    assert normalize_host_shape("http://192.168.1.50:8080/bins/bot.mips") == "__ip__:192.168.1.50"
    assert normalize_host_shape("http://10.0.0.1/bin.arm") == "__ip__:10.0.0.1"
    # Multi-hyphenated / digit-heavy campaign hosts collapse digits -> <N> and words -> <W>.
    assert normalize_host_shape("https://sp5ct12-ab-biz.pages.dev/x") == "sp<N>ct<N>-<W>-<W>.pages.dev"
    assert normalize_host_shape("https://sub12.evil-site-app.com/login") == "sub<N>.<W>-<W>-<W>.com"
    # Ordinary single-word domains preserve their apex word while non-www subdomains collapse.
    assert normalize_host_shape("https://www.citya.com/en/home") == "www.citya.com"
    assert normalize_host_shape("https://blog.citya.com/en/home") == "<W>.citya.com"

    campaign_mal = [
        UrlRecord(
            url=f"https://{_alpha_tag(i)}-promo-portal.pages.dev/step_{_alpha_tag(i)}",
            label=1,
            source="openphish",
            group_key=f"{_alpha_tag(i)}-promo-portal.pages.dev",
        )
        for i in range(12)
    ]
    other_mal = [
        UrlRecord(
            url=f"https://uniq{_alpha_tag(i)}.net/p_{_alpha_tag(i)}/l",
            label=1,
            source="phishing_db",
            group_key=f"uniq{_alpha_tag(i)}.net",
        )
        for i in range(25)
    ]
    capped = cap_by_host_shape(campaign_mal + other_mal, max_per_host_shape=5, seed=42)
    camp_hits = [r for r in capped if normalize_host_shape(r.url) == "<W>-<W>-<W>.pages.dev"]
    assert len(camp_hits) == 5

    cdx_map = {
        f"legit{_alpha_tag(i)}.com": [
            f"https://www.legit{_alpha_tag(i)}.com/sec_{_alpha_tag(i)}/item_{_alpha_tag(k)}" for k in range(3)
        ]
        for i in range(45)
    }
    benign = build_benign_records_from_cdx(
        cdx_map,
        forbidden_urls=set(),
        forbidden_domains={r.group_key for r in (campaign_mal + other_mal)},
        seed=42,
    )
    train, test, pool, stats = build_splits(
        campaign_mal + other_mal,
        benign,
        train_ratio=0.70,
        max_per_class=30,
        max_per_template=5,
        max_per_host_shape=5,
        benign_pool_target=40,
        seed=42,
    )
    assert stats["host_shape_overlap_train_test"] == 0
    assert stats["host_shape_overlap_train_pool"] == 0
    assert stats["pages_dev_malicious_pre_cap_count"] == 12
    assert stats["pages_dev_malicious_post_cap_count"] == 5
    train_shapes = {normalize_host_shape(r.url) for r in train}
    test_shapes = {normalize_host_shape(r.url) for r in test}
    pool_shapes = {normalize_host_shape(r.url) for r in pool}
    assert train_shapes.isdisjoint(test_shapes)
    assert train_shapes.isdisjoint(pool_shapes)


def test_file_download_stratum_split_caps_and_unmeasured_executable_note() -> None:
    mal = [
        UrlRecord(url=f"https://bad{_alpha_tag(i)}.net/p_{_alpha_tag(i)}/l", label=1, source="phishing_db", group_key=f"bad{_alpha_tag(i)}.net")
        for i in range(40)
    ]
    html_cdx = {
        f"legit{_alpha_tag(i)}.com": [f"https://www.legit{_alpha_tag(i)}.com/sec_{_alpha_tag(i)}/item_{_alpha_tag(k)}" for k in range(3)]
        for i in range(40)
    }
    files_cdx = {
        f"legit{_alpha_tag(i)}.com": (
            [f"https://www.legit{_alpha_tag(i)}.com/files/doc_{_alpha_tag(i)}.pdf"]
            + ([f"https://www.legit{_alpha_tag(i)}.com/dl/pkg_{_alpha_tag(i)}.zip"] if i % 2 == 0 else [])
            + ([f"https://www.legit{_alpha_tag(i)}.com/dl/inst_{_alpha_tag(i)}.exe"] if i < 2 else [])
        )
        for i in range(25)
    }
    ben_html = build_benign_records_from_cdx(
        html_cdx,
        forbidden_urls=set(),
        forbidden_domains={r.group_key for r in mal},
        source="commoncrawl_cdx",
    )
    ben_files = build_benign_records_from_cdx(
        files_cdx,
        forbidden_urls=set(),
        forbidden_domains={r.group_key for r in mal},
        source="commoncrawl_cdx_files",
    )
    combined_ben = dedupe_and_cap_records(ben_html + ben_files, max_per_domain=5, seed=42)
    train, test, pool, stats = build_splits(
        mal,
        combined_ben,
        train_ratio=0.70,
        max_per_class=40,
        max_per_template=5,
        max_per_host_shape=5,
        benign_pool_target=40,
        seed=42,
    )
    assert stats["domain_overlap_train_test"] == 0
    assert stats["domain_overlap_train_pool"] == 0
    assert stats["template_overlap_train_test"] == 0
    assert stats["host_shape_overlap_train_test"] == 0
    assert stats["file_download_benign_by_split"]["total"] > 0
    assert stats["file_download_extension_counts"]["pdf"] > 0
    assert stats["executable_extension_benign_counts"]["total"] < 30
    assert stats["executable_extension_fpr_note"] == "executable-extension FPR unmeasured"
