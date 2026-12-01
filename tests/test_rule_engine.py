"""Unit tests for Phase 5 YAML rule engine, individual rules (11 measured + 6 prior_only), and trainer."""

import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from url_analyzer.rule_engine import (
    RuleEngine,
    RulesConfig,
    verify_rules_lock,
    write_rules_lock,
)
from url_analyzer.rule_trainer import (
    assign_joint_cluster_ids,
    find_threshold_at_max_fpr,
    fit_nonneg_l1_logistic,
    load_train_only_records,
)

_RULES_YAML = Path(__file__).resolve().parents[1] / "configs" / "rules.yaml"
_RULES_LOCK = Path(__file__).resolve().parents[1] / "configs" / "rules.lock"


def _triggered_ids(result: dict[str, object]) -> set[str]:
    return {str(item["id"]) for item in result["triggered_rules"]}  # type: ignore[attr-defined]


def test_rules_yaml_loads_has_no_negative_weights_or_allowlists() -> None:
    engine = RuleEngine.from_yaml(_RULES_YAML)
    measured = [r for r in engine.config.rules if r.status == "measured"]
    prior = [r for r in engine.config.rules if r.status == "prior_only"]
    assert len(measured) == 12
    assert len(prior) == 6
    assert all(r.weight >= 0 for r in engine.config.rules)
    assert all(r.weight <= 60 for r in engine.config.rules if not r.conjunction)
    assert engine.config.borderline_low == 40
    assert engine.config.borderline_high == 70


def test_schema_rejects_negative_weights_allowlists_and_v3_single_rule_cap() -> None:
    with pytest.raises(ValueError):
        RulesConfig.model_validate(
            {
                "flag_threshold": 70,
                "rules": [
                    {
                        "id": "neg_rule",
                        "description": "Negative weight should fail.",
                        "weight": -10,
                        "reason": "Disallow negative score.",
                        "features": ["ip_host"],
                        "status": "measured",
                    }
                ],
            }
        )

    with pytest.raises(ValueError):
        RulesConfig.model_validate(
            {
                "flag_threshold": 70,
                "rules": [
                    {
                        "id": "https_only_allow",
                        "description": "Allowlist skew feature.",
                        "weight": 5,
                        "reason": "Forbidden allowlist.",
                        "features": ["is_https"],
                        "status": "measured",
                    }
                ],
            }
        )

    # Version 3 must reject non-conjunction rules > 60 and malformed conjunction flags.
    with pytest.raises(ValueError, match="single-rule cap of 60"):
        RulesConfig.model_validate(
            {
                "version": 3,
                "flag_threshold": 70,
                "rules": [
                    {
                        "id": "too_heavy_single",
                        "description": "Exceeds single rule cap.",
                        "weight": 65,
                        "reason": "Exceeds single rule cap.",
                        "features": ["ip_host"],
                        "status": "measured",
                    }
                ],
            }
        )

    with pytest.raises(ValueError, match="Conjunction rule"):
        RulesConfig.model_validate(
            {
                "version": 3,
                "flag_threshold": 70,
                "rules": [
                    {
                        "id": "bad_conjunction",
                        "description": "Single feature cannot be marked conjunction.",
                        "weight": 75,
                        "reason": "Malformed conjunction.",
                        "features": ["ip_host"],
                        "conjunction": True,
                        "status": "measured",
                    }
                ],
            }
        )


def test_headline_vs_full_score_capping_and_decisions() -> None:
    engine = RuleEngine.from_yaml(_RULES_YAML)
    # Public IP + binary + port + prior_only executable_extension -> headline capped at 100, full capped at 100.
    res = engine.score("hxxp://185[.]232[.]205[.]104:8080/bins/bot[.]exe")
    assert res["score"] == res["headline_score"] == 100
    assert res["full_score"] == 100
    assert res["headline_decision"] == "malicious"
    assert "ip_host_payload" in _triggered_ids(res)
    assert "executable_extension" in _triggered_ids(res)
    assert all("id" in item and "reason" in item for item in res["triggered_rules"])
    assert res["url"].startswith("hxxp://")

    # Single prior_only rule (double_extension) leaves headline_score=0 while full_score=25.
    res_prior = engine.score("https://neutral-domain.example/Invoice.doc.secured.pdf")
    assert res_prior["headline_score"] == 0
    assert res_prior["full_score"] == 25
    assert "double_extension" in _triggered_ids(res_prior)

    # Borderline score [40, 70): brand_mismatch alone = 45.
    res_bd = engine.score("https://example-news.org/paypal/guide")
    assert res_bd["headline_score"] == 45
    assert res_bd["headline_decision"] == "borderline"


@pytest.mark.parametrize(
    ("rule_id", "pos_url", "neg_url", "edge_url", "edge_expected"),
    [
        (
            "ip_host_payload",
            "hxxp://185[.]232[.]205[.]104/bins/g4za[.]arm7",
            "https://www.example.org/news/today",
            "http://192.168.1.50/bins/tool.exe",
            False,  # Private IPv4 must NOT trigger!
        ),
        (
            "ip_host",
            "hxxp://42[.]5[.]129[.]10/i",
            "https://www.example.org/home",
            "http://127.0.0.1/admin/login",
            False,  # Loopback IPv4 must NOT trigger!
        ),
        (
            "nondefault_port_on_hostname",
            "http://api.example.com:8080/upload",
            "https://www.example.org:443/home",
            "hxxp://42[.]5[.]129[.]10:56888/i",
            False,  # IP literal port goes to ip_host_payload, not hostname port rule!
        ),
        (
            "brand_mismatch",
            "https://signin.paypal.evil.com/verify",
            "https://www.paypal.com/signin",
            "https://microsoftfacts.example.com/blog",
            False,  # Token-boundary guard prevents concatenated substring hit!
        ),
        (
            "brand_typosquat",
            "https://paypa1.com/login",
            "https://www.paypal.com/home",
            "https://www.amazon.co.uk/dp/B001",
            False,  # Official brand must NOT trigger typosquat.
        ),
        (
            "hosting_random_label",
            "hxxps://pajimcaeqabhdgiaegiofmgwiahaagemygaqyig5uybwgdeaaygaqy[.]vercel[.]app/id",
            "https://scikit-learn.github.io/stable/index.html",
            "https://my-docs.netlify.app/getting-started",
            False,
        ),
        (
            "hosting_random_label_corroborated",
            "hxxps://pajimcaeqabhdgiaegiofmgwiahaagemygaqyig5uybwgdeaaygaqy[.]vercel[.]app/verify/login",
            "https://pajimcaeqabhdgiaegiofmgwiahaagemygaqyig5uybwgdeaaygaqy.vercel.app/about",
            "https://goodsite.org/login/verify",
            False,  # Lure without random hosting label must NOT trigger.
        ),
        (
            "embedded_domain",
            "hxxp://quranmemo[.]com/chin/linkedin[.]com/signin/index2[.]html",
            "https://example.org/scripts/setup.sh",
            "https://example.org/docs/paypal.com-login",
            True,  # Embedded foreign domain with suffix token triggers.
        ),
        (
            "email_in_url",
            "https://evil.com/path?user=target%40corp.example.com",
            "https://example.com/contact/form",
            "https://user@evil.com/login",
            False,  # '@' in netloc authority triggers at_or_double_slash_trick, not email_in_url.
        ),
        (
            "base64_chunk",
            "hxxps://flightroute[.]online/asdf/AW5mb0bzdw5zzxr3zxn0bgxjlmnvbQ==",
            "https://example.org/search?q=hello-world",
            "https://example.org/a/b/short==",
            False,  # Chunks < 16 chars or non-multiple-of-4 must NOT trigger.
        ),
        (
            "long_hex_segment",
            "https://evil.com/a1b2c3d4e5f60708192a3b4c5d6e7f80/step1",
            "https://example.org/posts/2026-release-notes",
            "https://example.org/item/1234567890abcdef",
            False,  # 16 hex chars (<32) must NOT trigger.
        ),
        (
            "suspicious_tld",
            "https://portal-secure.tk/login",
            "https://www.example.org/login",
            "https://subdomain.evil.xyz/path",
            True,  # High-abuse gTLD .xyz triggers.
        ),
        (
            "executable_extension",
            "https://evil.com/files/payload.exe",
            "https://example.org/reports/annual.pdf",
            "https://example.org/scripts/install.sh",
            True,
        ),
        (
            "double_extension",
            "https://morgancheck.com/Invoice.doc.secured.pdf",
            "https://cdn.example.org/release/archive-1.0.tar.gz",
            "https://evil.com/statement.pdf.exe",
            True,
        ),
        (
            "percent_encoded_utf8_4byte",
            "https://evil.com/%f0%9d%90%a5%f0%9d%90%a8%f0%9d%90%a0",
            "https://example.org/files/my%20report.pdf",
            "https://evil.com/path/%F4%80%80%80",
            True,
        ),
        (
            "percent_in_host",
            "http://evil%20host.com/login",
            "https://example.org/search?q=a%20b",
            "http://user%40x@good.org/home",
            False,  # '%40' before '@' is in userinfo, not host portion.
        ),
        (
            "punycode_or_homoglyph",
            "https://xn--pple-43d.com/login",
            "https://www.apple.com/store",
            "https://evil.com/аррӏе/login",
            True,  # Non-ASCII Cyrillic path homoglyph triggers.
        ),
        (
            "at_or_double_slash_trick",
            "https://paypal.com@evil.org/signin",
            "https://example.org/news/article-one",
            "https://good.org/next//evil.org",
            True,
        ),
    ],
)
def test_every_rule_positive_negative_and_edge(
    rule_id: str,
    pos_url: str,
    neg_url: str,
    edge_url: str,
    edge_expected: bool,
) -> None:
    engine = RuleEngine.from_yaml(_RULES_YAML)
    assert rule_id in _triggered_ids(engine.score(pos_url))
    assert rule_id not in _triggered_ids(engine.score(neg_url))
    if edge_expected:
        assert rule_id in _triggered_ids(engine.score(edge_url))
    else:
        assert rule_id not in _triggered_ids(engine.score(edge_url))


def test_private_loopback_link_local_ips_never_trigger_ip_rules() -> None:
    engine = RuleEngine.from_yaml(_RULES_YAML)
    for url in (
        "http://10.0.0.1/bins/bot.mips",
        "http://172.16.5.9/files/drop.sh",
        "http://192.168.1.10/router.bin",
        "http://127.0.0.1/status",
        "http://169.254.169.254/latest/meta-data/",
    ):
        ids = _triggered_ids(engine.score(url))
        assert "ip_host_payload" not in ids
        assert "ip_host" not in ids
        assert "nondefault_port_on_hostname" not in ids


def _init_temp_lock_repo(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    repo = tmp_path / "repo"
    cfg_dir = repo / "configs"
    lists_dir = cfg_dir / "lists"
    feat_dir = repo / "src" / "url_analyzer"
    cfg_dir.mkdir(parents=True)
    lists_dir.mkdir(parents=True)
    feat_dir.mkdir(parents=True)

    rules_copy = cfg_dir / "rules.yaml"
    rules_copy.write_text(_RULES_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    feat_src = Path(__file__).resolve().parents[1] / "src" / "url_analyzer" / "features.py"
    feat_copy = feat_dir / "features.py"
    feat_copy.write_text(feat_src.read_text(encoding="utf-8"), encoding="utf-8")

    orig_lists = Path(__file__).resolve().parents[1] / "configs" / "lists"
    for src_file in sorted(orig_lists.glob("*")):
        (lists_dir / src_file.name).write_text(src_file.read_text(encoding="utf-8"), encoding="utf-8")

    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test User"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "initial frozen inputs"], check=True, capture_output=True)
    lock_path = cfg_dir / "rules.lock"
    return repo, rules_copy, lock_path, feat_copy, lists_dir


def test_pre_declared_thin_evidence_policy_and_v3_single_rule_cap() -> None:
    engine = RuleEngine.from_yaml(_RULES_YAML)
    by_id = {r.id: r for r in engine.config.rules}
    assert engine.config.version >= 3
    assert by_id["suspicious_tld"].weight == 45
    assert by_id["suspicious_tld"].weight <= 60
    assert by_id["ip_host"].weight <= 60
    assert by_id["base64_chunk"].weight <= 60
    assert by_id["nondefault_port_on_hostname"].weight == 15
    assert by_id["ip_host_payload"].conjunction is True
    # Single rules (suspicious_tld, bare ip_host, base64_chunk) alone fall in [40, 70), never flag alone.
    for url in (
        "https://portal-example.xyz/login",
        "hxxp://42[.]5[.]129[.]10/panel",
        "hxxps://example[.]com/asdf/AW5mb0bzdw5zzxr3zxn0bgxjlmnvbQ==",
    ):
        res = engine.score(url)
        assert res["headline_decision"] == "borderline"
    # Non-default port on hostname stays benign (< 40) when uncorroborated.
    assert engine.score("http://api.example.com:8080/index.html")["headline_decision"] == "benign"
    # Explicit conjunction ip_host_payload flags cleanly.
    assert engine.score("hxxp://185[.]232[.]205[.]104:8080/i")["headline_decision"] == "malicious"


def test_rules_lock_v2_detects_tampering_across_all_frozen_inputs(tmp_path: Path) -> None:
    repo, rules_copy, lock_path, feat_copy, lists_dir = _init_temp_lock_repo(tmp_path)

    lock = write_rules_lock(
        rules_copy,
        lock_path,
        features_path=feat_copy,
        lists_dir=lists_dir,
        repo_root=repo,
        seed=42,
    )
    assert lock["lock_version"] == 2
    assert lock["seed"] == 42
    assert len(lock["list_files"]) >= 3  # type: ignore[arg-type]
    assert RuleEngine.from_locked(
        rules_copy,
        lock_path,
        features_path=feat_copy,
        lists_dir=lists_dir,
        repo_root=repo,
    ).config.flag_threshold == 70

    # 1. Tamper rules.yaml (change threshold -> both rules hash and threshold check fail).
    orig_rules = rules_copy.read_text(encoding="utf-8")
    rules_raw = yaml.safe_load(orig_rules)
    rules_raw["flag_threshold"] = 50
    rules_copy.write_text(yaml.safe_dump(rules_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity check failed"):
        RuleEngine.from_locked(rules_copy, lock_path, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo)
    rules_copy.write_text(orig_rules, encoding="utf-8")

    # 2. Tamper features.py.
    orig_feat = feat_copy.read_text(encoding="utf-8")
    feat_copy.write_text(orig_feat + "\n# tamper\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Features integrity check failed"):
        verify_rules_lock(rules_copy, lock_path, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo)
    feat_copy.write_text(orig_feat, encoding="utf-8")

    # 3. Tamper every brand/TLD/keyword list file and adding an extra list file.
    for list_file in sorted(lists_dir.glob("*.json")):
        orig_txt = list_file.read_text(encoding="utf-8")
        list_file.write_text(orig_txt + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="List files integrity check failed"):
            verify_rules_lock(rules_copy, lock_path, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo)
        list_file.write_text(orig_txt, encoding="utf-8")

    extra_list = lists_dir / "extra.json"
    extra_list.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="List files integrity check failed"):
        verify_rules_lock(rules_copy, lock_path, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo)
    extra_list.unlink()

    # 4. Tamper seed in rules.yaml.
    rules_raw_seed = yaml.safe_load(orig_rules)
    rules_raw_seed["seed"] = 99
    rules_copy.write_text(yaml.safe_dump(rules_raw_seed), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity check failed"):
        verify_rules_lock(rules_copy, lock_path, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo)
    rules_copy.write_text(orig_rules, encoding="utf-8")

    # 5. Tamper thresholds / seed / git_commit inside lock file itself.
    orig_lock = lock_path.read_text(encoding="utf-8")
    for key, bad_val in (
        ("flag_threshold", 60),
        ("seed", 123),
        ("git_commit", "0" * 40),
    ):
        tampered = json.loads(orig_lock)
        tampered[key] = bad_val
        lock_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
        with pytest.raises(ValueError):
            verify_rules_lock(rules_copy, lock_path, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo)
    lock_path.write_text(orig_lock, encoding="utf-8")

    # 6. Freezing lock commit passes, then making any subsequent commit invalidates git_commit binding.
    subprocess.run(["git", "-C", str(repo), "add", "configs/rules.lock"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "freeze lock"], check=True, capture_output=True)
    assert verify_rules_lock(rules_copy, lock_path, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo)["lock_version"] == 2

    (repo / "README.md").write_text("post-freeze commit\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "post-freeze change"], check=True, capture_output=True)
    with pytest.raises(ValueError, match="Git commit integrity check failed"):
        verify_rules_lock(rules_copy, lock_path, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo)


def test_trainer_nonneg_l1_joint_clusters_and_test_guard(tmp_path: Path) -> None:
    test_file = tmp_path / "test.jsonl"
    test_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_train_only_records(test_file)

    rng = np.random.default_rng(42)
    x = rng.integers(0, 2, size=(80, 3)).astype(np.float64)
    # Col 0 positively associated, col 1 strongly negatively associated -> nonneg constraint keeps w[1] == 0.
    logits = 2.5 * x[:, 0] - 2.5 * x[:, 1] - 0.3
    y = (logits > 0).astype(int)
    _, weights = fit_nonneg_l1_logistic(x, y, alpha=0.002)
    assert np.all(weights >= 0.0)
    assert weights[0] > 0.5
    assert weights[1] == 0.0

    # Joint cluster assignment groups shared templates and non-IP host shapes together.
    recs = [
        {"url": "hxxps://a[.]example[.]com/camp/100/login", "registered_domain": "example.com"},
        {"url": "hxxps://b[.]other[.]net/camp/200/login", "registered_domain": "other.net"},
        {"url": "hxxps://c[.]third[.]org/unrelated/path", "registered_domain": "third.org"},
    ]
    cids = assign_joint_cluster_ids(recs)
    assert cids[0] == cids[1]
    assert cids[2] != cids[0]

    # Threshold search strictly respects max_fpr.
    scores = np.array([10.0, 20.0, 80.0, 90.0, 50.0, 25.0, 30.0, 85.0])
    labels = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    res = find_threshold_at_max_fpr(labels, scores, max_fpr=0.01)
    assert res["fpr"] <= 0.01
    assert res["threshold"] == 80.0

    # Frozen production configs/rules.lock (v3) must pass hash-only check (rules.yaml, features.py, lists, thresholds, seed).
    locked_engine = RuleEngine.from_locked(_RULES_YAML, _RULES_LOCK, check_git=False)
    lock_data = verify_rules_lock(_RULES_YAML, _RULES_LOCK, check_git=False)
    assert locked_engine.config.flag_threshold == 70
    assert lock_data["lock_version"] == 2
    assert lock_data["rules_version"] == 3
