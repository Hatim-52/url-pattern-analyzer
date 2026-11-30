"""Offline unit tests for Phase 4 deterministic lexical features and train-only feature report."""

import importlib.util
from pathlib import Path

import pytest

from url_analyzer.features import (
    BINARY_RULE_FEATURES,
    DIAGNOSTIC_CONTINUOUS_FEATURES,
    extract_features,
    levenshtein_distance,
    shannon_entropy,
)

_REPORT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "feature_report.py"
_SPEC = importlib.util.spec_from_file_location("feature_report", _REPORT_PATH)
assert _SPEC and _SPEC.loader
_REPORT_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_REPORT_MOD)


def test_case_normalization_and_diagnostic_metrics() -> None:
    upper = extract_features("HTTPS://WWW[.]EXAMPLE[.]COM/Account/Login?Token=ABCDEF&id=12-3")
    lower = extract_features("https://www.example.com/account/login?token=abcdef&id=12-3")
    # Every path/query-derived feature and continuous ratio/entropy must be invariant to path/query case.
    assert upper == lower
    assert upper["url_length"] == len("https://www.example.com/Account/Login?Token=ABCDEF&id=12-3")
    assert upper["subdomain_depth"] == 1
    assert upper["digit_ratio"] > 0.0
    assert upper["hyphen_ratio"] > 0.0
    assert upper["shannon_entropy"] == round(shannon_entropy("www.example.com/account/login?token=abcdef&id=12-3"), 4)
    assert set(DIAGNOSTIC_CONTINUOUS_FEATURES).issubset(upper.keys())
    assert set(BINARY_RULE_FEATURES).issubset(upper.keys())


def test_ip_port_payload_and_extension_features() -> None:
    f_ip_bin = extract_features("hxxp://101[.]53[.]225[.]63:35544/Mozi[.]m")
    assert f_ip_bin["ip_host"] is True
    assert f_ip_bin["non_default_port"] is True
    assert f_ip_bin["ip_host_payload"] is True

    f_ip_arch = extract_features("hxxp://185[.]232[.]205[.]104/bins/g4za[.]arm7")
    assert f_ip_arch["ip_host"] is True
    assert f_ip_arch["non_default_port"] is False
    assert f_ip_arch["ip_host_payload"] is True

    f_ip_exe = extract_features("hxxp://216[.]126[.]239[.]11/alfa[.]exe")
    assert f_ip_exe["executable_extension"] is True
    assert f_ip_exe["ip_host_payload"] is True

    f_malformed_port = extract_features("hxxp://185[.]232[.]205[.]104:99999/status")
    assert f_malformed_port["ip_host"] is True
    assert f_malformed_port["non_default_port"] is True

    for non_public_url in (
        "http://10.0.0.5:8080/bins/test.exe",
        "http://172.16.4.2/admin.exe",
        "http://192.168.1.1:99999/status",
        "http://127.0.0.1:8000/test.sh",
        "http://169.254.169.254/latest/meta-data/",
    ):
        f_np = extract_features(non_public_url)
        assert f_np["ip_host"] is False
        assert f_np["ip_host_payload"] is False

    f_double = extract_features("hxxps://morgancheck[.]com/Invoice[.]doc[.]secured[.]pdf")
    assert f_double["double_extension"] is True
    assert f_double["executable_extension"] is False

    # Benign compound filenames (.tar.gz, .min.js) must NOT trigger double_extension.
    f_targz = extract_features("https://downloads.example.org/release/pkg-1.2.tar.gz")
    f_minjs = extract_features("https://cdn.example.org/assets/app.min.js")
    assert f_targz["double_extension"] is False
    assert f_minjs["double_extension"] is False


def test_obfuscation_encoding_authority_and_embedded_domain() -> None:
    f_utf8 = extract_features("hxxps://nmopdsg[.]com/%f0%9d%90%a5%f0%9d%90%a8%f0%9d%90%a0%f0%9d%90%a2%f0%9d%90%a7")
    assert f_utf8["percent_encoded_utf8_4byte"] is True
    f_space = extract_features("https://example.org/docs/annual%20report.pdf")
    assert f_space["percent_encoded_utf8_4byte"] is False

    f_pct_host = extract_features("hxxp://evil%20host[.]com/login")
    assert f_pct_host["percent_in_host"] is True

    f_puny = extract_features("hxxps://xn--pple-43d[.]com/signin")
    assert f_puny["punycode_or_homoglyph"] is True
    f_homoglyph = extract_features("https://evil.com/аррӏе/login")
    assert f_homoglyph["punycode_or_homoglyph"] is True

    f_at = extract_features("hxxps://paypal[.]com@evil[.]org/login")
    f_slash = extract_features("hxxps://good[.]org/redirect//evil[.]com")
    assert f_at["at_or_double_slash_trick"] is True
    assert f_slash["at_or_double_slash_trick"] is True

    f_emb = extract_features("hxxp://quranmemo[.]com/chin/linkedin[.]com/signin/index2[.]html")
    assert f_emb["embedded_domain_in_path"] is True
    # Normal script/doc filenames (.sh, .html) must not falsely look like foreign domains in path.
    f_sh = extract_features("https://example.com/install/setup.sh")
    assert f_sh["embedded_domain_in_path"] is False


def test_email_base64_hex_and_hosting_platform_random_label() -> None:
    f_email = extract_features("https://evil.com/path/redirect?target=victim%40corp.example.com")
    assert f_email["email_in_path_or_query"] is True

    f_b64 = extract_features("hxxps://flightroute[.]online/asdf/AW5mb0bzdw5zzxr3zxn0bgxjlmnvbQ==")
    assert f_b64["base64_chunk_ending_equals"] is True

    f_hex = extract_features("hxxps://fbvgtt[.]com/confirm/dc0a833cfad7050b3e58c0beb334bbc7/view")
    assert f_hex["long_hex_segment"] is True

    f_rand_plat = extract_features("hxxps://pajimcaeqabhdgiaegiofmgwiahaagemygaqyig5uybwgdeaaygaqy[.]vercel[.]app/id")
    assert f_rand_plat["random_label_on_hosting_platform"] is True

    f_norm_plat = extract_features("https://scikit-learn.github.io/stable/index.html")
    assert f_norm_plat["random_label_on_hosting_platform"] is False


def test_brand_impersonation_levenshtein_and_suspicious_tld() -> None:
    assert levenshtein_distance("paypa1", "paypal") == 1
    assert levenshtein_distance("stecmcomnunity", "steamcommunity") == 2

    # Official domain must NOT trigger brand_in_subdomain_or_path or typosquatting.
    f_official = extract_features("https://www.amazon.com/dp/B001/amazon-product")
    assert f_official["brand_in_subdomain_or_path"] is False
    assert f_official["brand_typosquat_levenshtein"] is False

    # Unrelated domain with brand in subdomain or path triggers; short substring in word does not.
    f_sub = extract_features("https://signin.paypal.evil.com/verify")
    f_path = extract_features("https://example-shop.org/wellsfargo/login")
    f_word = extract_features("https://example.org/attack/groups/submodel")
    f_concat = extract_features("https://microsoftfacts.doodlekit.com/home/amazonsale")
    assert f_sub["brand_in_subdomain_or_path"] is True
    assert f_path["brand_in_subdomain_or_path"] is True
    assert f_word["brand_in_subdomain_or_path"] is False
    assert f_concat["brand_in_subdomain_or_path"] is False

    # Typosquat detection + distance (label >= 6 and brand >= 6 required in v3).
    f_typo = extract_features("hxxps://paypa1[.]tk/login")
    assert f_typo["min_brand_levenshtein"] == 1
    assert f_typo["brand_typosquat_levenshtein"] is True
    assert f_typo["suspicious_tld"] is True

    # Short 5-char labels or brands (< 6) must NOT trigger brand_typosquat_levenshtein.
    assert extract_features("https://www.dream.jp/home")["brand_typosquat_levenshtein"] is False
    assert extract_features("https://chace.com/login")["brand_typosquat_levenshtein"] is False

    # Hostname non-default port vs IP host port split.
    f_host_port = extract_features("http://api.example.com:8080/upload/img.html")
    f_ip_port = extract_features("hxxp://101[.]53[.]225[.]63:35544/Mozi[.]m")
    assert f_host_port["nondefault_port_on_hostname"] is True
    assert f_host_port["ip_host"] is False
    assert f_ip_port["nondefault_port_on_hostname"] is False
    assert f_ip_port["payload_or_nondefault_port"] is True


def test_feature_report_guard_wilson_ci_and_unmeasured_strata(tmp_path: Path) -> None:
    bad_file = tmp_path / "test.jsonl"
    bad_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        _REPORT_MOD.load_train_only(bad_file)

    assert _REPORT_MOD.wilson_ci_95(0, 0) is None
    assert _REPORT_MOD.format_rate_ci(0, 0) == "FPR unmeasured (n=0)"
    ci = _REPORT_MOD.wilson_ci_95(0, 50)
    assert ci is not None and ci[0] == 0.0 and 0.05 < ci[2] < 0.09

    records = [
        {
            "url": f"hxxp://185[.]232[.]205[.]{i}:8080/bot[.]exe",
            "label": 1,
            "source": "threatview",
            "registered_domain": f"185.232.205.{i}",
        }
        for i in range(1, 12)
    ] + [
        {
            "url": "hxxps://rare-evil[.]tk/login",
            "label": 1,
            "source": "openphish",
            "registered_domain": "rare-evil.tk",
        },
        {
            "url": "https://www.good1.org/news/article-one",
            "label": 0,
            "source": "commoncrawl_cdx",
            "registered_domain": "good1.org",
        },
        {
            "url": "https://dev1.github.io/docs/start",
            "label": 0,
            "source": "commoncrawl_cdx_platform",
            "registered_domain": "dev1.github.io",
        },
        # Deliberately omit benign files & pages.dev & benign executables to check unmeasured flags.
    ]
    report = _REPORT_MOD.build_feature_report(records)
    by_feat = {row["feature"]: row for row in report["binary_features"]}

    assert by_feat["ip_host"]["distinct_mal_domains"] == 11
    assert by_feat["ip_host"]["low_domain_support_flag"] is False
    assert by_feat["suspicious_tld"]["distinct_mal_domains"] == 1
    assert by_feat["suspicious_tld"]["low_domain_support_flag"] is True
    assert any("<10 mal domains" in f for f in by_feat["suspicious_tld"]["flags"])
    assert by_feat["ip_host"]["benign_strata"]["benign_files"]["status"] == "FPR unmeasured"

    unmeasured_names = {item["stratum"]: item["status"] for item in report["unmeasured_strata"]}
    assert unmeasured_names["executable"] == "FPR unmeasured"
    assert unmeasured_names["pages.dev"] == "FPR unmeasured"
    assert unmeasured_names["benign_files"] == "FPR unmeasured"
