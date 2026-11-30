"""Unit tests for shared evaluation metrics, cluster bootstrap CIs, and holdout script guards."""

import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from url_analyzer.evaluation import (
    analyze_tp_rule_attribution,
    cluster_bootstrap_metrics,
    leave_one_rule_out_ablation,
    precision_at_prior_ratio,
)
from url_analyzer.features import extract_features
from url_analyzer.rule_engine import RuleEngine, write_rules_lock

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EVAL_SCRIPT = _REPO_ROOT / "scripts" / "evaluate_holdout.py"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("evaluate_holdout_mod", _EVAL_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_precision_at_prior_ratio_and_cluster_bootstrap() -> None:
    res = precision_at_prior_ratio(tp=50, mal_total=100, fp=2, ben_total=1000, ratio=100.0)
    # 0.5 / (0.5 + 100 * 0.002) = 0.5 / 0.7 = 0.714286
    assert abs(res["precision"] - 0.714286) < 1e-5
    assert res["wilson_lower_bound"] < res["precision"] < res["wilson_upper_bound"]

    records = [
        {"url": f"hxxps://bad{i}[.]example[.]com/a", "label": 1, "registered_domain": f"bad{i}[.]example[.]com"}
        for i in range(6)
    ] + [
        {"url": f"hxxps://good1[.]org/p{i}", "label": 0, "registered_domain": "good1[.]org"}
        for i in range(5)
    ] + [
        {"url": f"hxxps://good{i}[.]org/p", "label": 0, "registered_domain": f"good{i}[.]org"}
        for i in range(2, 10)
    ]
    y_true = np.array([r["label"] for r in records], dtype=int)
    # All 5 URLs on single domain good1[.]org are FP -> cluster bootstrap upper CI widens beyond 0.
    pred_flags = np.array([True, True, True, False, False, False] + [True] * 5 + [False] * 8, dtype=bool)
    boot = cluster_bootstrap_metrics(records, y_true, pred_flags, n_boot=500, seed=42)
    assert boot["n_ben_domains"] == 9
    assert boot["fpr_ci_95"][0] == 0.0
    assert boot["fpr_ci_95"][1] > 0.35

    # Zero-event case: FP == 0 drops degenerate [0, 0] bootstrap interval & reports Wilson + rule-of-three bounds.
    from url_analyzer.evaluation import summarize_binary_classification

    pred_zero_fp = np.array([True, True, True, False, False, False] + [False] * 13, dtype=bool)
    zero_summary = summarize_binary_classification(records, y_true, pred_zero_fp, n_boot=200, seed=42)
    assert zero_summary["fpr_cluster_bootstrap_ci_95"] is None
    assert zero_summary["precision_cluster_bootstrap_ci_95"] is None
    assert zero_summary["fpr_rule_of_three_upper_95"] == round(3.0 / 13.0, 6)
    assert zero_summary["fpr_wilson_upper_bound_95"] == zero_summary["fpr_wilson_ci_95"][1]


def test_tp_attribution_and_loro_ablation() -> None:
    engine = RuleEngine.from_yaml(_REPO_ROOT / "configs" / "rules.yaml")
    records = [
        {"url": "hxxp://185[.]232[.]205[.]104/bins/a[.]arm", "label": 1},  # ip_host_payload (75) + ip_host (50)
        {"url": "hxxps://evil[.]xyz/login", "label": 1},  # suspicious_tld (45) only -> unflagged
        {"url": "https://example.org/home", "label": 0},
    ]
    feats = [extract_features(str(r["url"])) for r in records]
    y_true = np.array([1, 1, 0], dtype=int)
    attr = analyze_tp_rule_attribution(engine, feats, y_true)
    assert attr["tp_total"] == 1
    assert attr["per_rule_tp_share"]["ip_host_payload"]["tp_hits"] == 1

    loro = leave_one_rule_out_ablation(engine, y_true, feats)
    rows = {r["rule_id"]: r for r in loro["without_rule"]}
    assert rows["ip_host_payload"]["tp_without"] == 0
    assert rows["ip_host_payload"]["recall_delta"] == -0.5


def test_evaluate_holdout_guards_and_synthetic_end_to_end(tmp_path: Path) -> None:
    mod = _load_eval_module()

    repo = tmp_path / "repo"
    cfg_dir = repo / "configs"
    lists_dir = cfg_dir / "lists"
    feat_dir = repo / "src" / "url_analyzer"
    cfg_dir.mkdir(parents=True)
    lists_dir.mkdir(parents=True)
    feat_dir.mkdir(parents=True)

    rules_copy = cfg_dir / "rules.yaml"
    rules_copy.write_text((_REPO_ROOT / "configs" / "rules.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    feat_copy = feat_dir / "features.py"
    feat_copy.write_text((_REPO_ROOT / "src" / "url_analyzer" / "features.py").read_text(encoding="utf-8"), encoding="utf-8")
    for lf in (_REPO_ROOT / "configs" / "lists").glob("*.json"):
        (lists_dir / lf.name).write_text(lf.read_text(encoding="utf-8"), encoding="utf-8")

    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
    lock_path = cfg_dir / "rules.lock"
    write_rules_lock(rules_copy, lock_path, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo, seed=42)
    subprocess.run(["git", "-C", str(repo), "add", "configs/rules.lock"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "freeze v2"], check=True, capture_output=True)

    # Synthetic train/test/pool (minimum 5+ clusters for 5-fold StratifiedGroupKFold).
    train_rows = []
    for i in range(15):
        train_rows.append(
            {
                "url": f"hxxp://185[.]232[.]205[.]{10+i}:{8000+i}/bins/a[.]arm",
                "label": 1,
                "source": "threatview",
                "registered_domain": f"185[.]232[.]205[.]{10+i}",
                "path_template": f"/bins/a{i}.arm",
                "host_shape": f"__ip__:{i}",
            }
        )
        train_rows.append(
            {
                "url": f"hxxps://evilbrand{i}[.]com/paypal/signin/{i}",
                "label": 1,
                "source": "phishing_db",
                "registered_domain": f"evilbrand{i}[.]com",
                "path_template": f"/paypal/signin/{i}",
                "host_shape": f"evilbrand{i}.com",
            }
        )
        train_rows.append(
            {
                "url": f"hxxps://benign{i}[.]example[.]org/page/{i}",
                "label": 0,
                "source": "commoncrawl_cdx",
                "registered_domain": f"benign{i}[.]example[.]org",
                "path_template": f"/page/{i}",
                "host_shape": f"benign{i}.example.org",
            }
        )

    test_rows = [
        {
            "url": "hxxp://185[.]232[.]205[.]104:9000/bins/bot[.]mips",
            "label": 1,
            "source": "threatview",
            "registered_domain": "185[.]232[.]205[.]104",
        },
        {
            "url": "hxxps://plain-miss[.]example[.]net/",
            "label": 1,
            "source": "openphish",
            "registered_domain": "plain-miss[.]example[.]net",
        },
        {
            "url": "hxxps://good-test[.]example[.]org/home",
            "label": 0,
            "source": "commoncrawl_cdx",
            "registered_domain": "good-test[.]example[.]org",
        },
        {
            "url": "hxxps://niche[.]xyz/portal",
            "label": 0,
            "source": "commoncrawl_cdx",
            "registered_domain": "niche[.]xyz",
        },
    ]
    pool_rows = [
        {
            "url": f"hxxps://pool{i}[.]example[.]com/doc/{i}.pdf",
            "label": 0,
            "source": "commoncrawl_cdx_files" if i % 2 == 0 else "commoncrawl_cdx_platform",
            "registered_domain": f"pool{i}[.]example[.]com",
        }
        for i in range(6)
    ]

    train_p = tmp_path / "train.jsonl"
    test_p = tmp_path / "test.jsonl"
    pool_p = tmp_path / "test_benign_pool.jsonl"
    out_p = tmp_path / "exploratory_v3.json"
    _write_jsonl(train_p, train_rows)
    _write_jsonl(test_p, test_rows)
    _write_jsonl(pool_p, pool_rows)

    # Guard 1: tampered lock must be refused BEFORE producing output.
    orig_feat = feat_copy.read_text(encoding="utf-8")
    feat_copy.write_text(orig_feat + "\n# tamper\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Features integrity check failed"):
        mod.run_holdout_evaluation(
            train_path=train_p,
            test_path=test_p,
            pool_path=pool_p,
            rules_path=rules_copy,
            lock_path=lock_path,
            out_json=out_p,
            features_path=feat_copy,
            lists_dir=lists_dir,
            repo_root=repo,
            n_boot=50,
            exploratory=True,
        )
    assert not out_p.exists()
    feat_copy.write_text(orig_feat, encoding="utf-8")

    # Guard 2: missing frozen tag must refuse.
    with pytest.raises(ValueError, match="does not exist"):
        mod.run_holdout_evaluation(
            train_path=train_p,
            test_path=test_p,
            pool_path=pool_p,
            rules_path=rules_copy,
            lock_path=lock_path,
            out_json=out_p,
            features_path=feat_copy,
            lists_dir=lists_dir,
            repo_root=repo,
            n_boot=50,
            exploratory=True,
        )
    assert not out_p.exists()

    # Tag HEAD cleanly, then verify dirty working tree refuses.
    subprocess.run(["git", "-C", str(repo), "tag", "rules-v3-frozen"], check=True, capture_output=True)
    untracked = repo / "untracked_temp.txt"
    untracked.write_text("dirty\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not clean"):
        mod.run_holdout_evaluation(
            train_path=train_p,
            test_path=test_p,
            pool_path=pool_p,
            rules_path=rules_copy,
            lock_path=lock_path,
            out_json=out_p,
            features_path=feat_copy,
            lists_dir=lists_dir,
            repo_root=repo,
            n_boot=50,
            exploratory=True,
        )
    untracked.unlink()

    # Exploratory >= v3 must refuse overwriting reports/holdout_result.json.
    with pytest.raises(ValueError, match="never overwrite"):
        mod.run_holdout_evaluation(
            train_path=train_p,
            test_path=test_p,
            pool_path=pool_p,
            rules_path=rules_copy,
            lock_path=lock_path,
            out_json=tmp_path / "holdout_result.json",
            features_path=feat_copy,
            lists_dir=lists_dir,
            repo_root=repo,
            n_boot=50,
            exploratory=True,
        )

    # Successful exploratory run on synthetic fixture.
    res = mod.run_holdout_evaluation(
        train_path=train_p,
        test_path=test_p,
        pool_path=pool_p,
        rules_path=rules_copy,
        lock_path=lock_path,
        out_json=out_p,
        features_path=feat_copy,
        lists_dir=lists_dir,
        repo_root=repo,
        n_boot=50,
        exploratory=True,
        motivated_by="v2_holdout_errors",
    )
    assert out_p.exists()
    assert res["evaluation_status"] == "exploratory_post_holdout"
    assert res["motivated_by"] == "v2_holdout_errors"
    assert res["lock"]["rules_version"] == 3
    assert res["frozen_tag"] == "rules-v3-frozen"
    assert len(res["git_head_commit"]) == 40
    assert res["top_errors"]["truncated"] is False
    assert len(res["top_errors"]["false_negatives"]) == res["top_errors"]["false_negatives_total"]
    assert res["headline"]["balanced_test"]["confusion_matrix"] == {"tp": 1, "fp": 0, "fn": 1, "tn": 2}
    assert res["headline"]["balanced_test"]["fpr_cluster_bootstrap_ci_95"] is None
    assert "fpr_rule_of_three_upper_95" in res["headline"]["balanced_test"]
    assert "fpr_le_0.5pct" in res["headline"]["recall_at_fixed_pool_fpr"]
    assert "fpr_le_1pct" in res["headline"]["recall_at_fixed_pool_fpr"]
    assert res["headline"]["breakdowns"]["borderline_counts"]["test_benign"] == 1
    assert "std_l1_logreg" in res["baselines_train_only"]
    assert "fpr_le_1pct" in res["baselines_train_only"]["std_l1_logreg"]["recall_at_fixed_pool_fpr"]
    assert "shallow_decision_tree" in res["baselines_train_only"]

    # Guard 3: second run refused when holdout_result.json already exists.
    with pytest.raises(FileExistsError, match="already exists"):
        mod.run_holdout_evaluation(
            train_path=train_p,
            test_path=test_p,
            pool_path=pool_p,
            rules_path=rules_copy,
            lock_path=lock_path,
            out_json=out_p,
            features_path=feat_copy,
            lists_dir=lists_dir,
            repo_root=repo,
            n_boot=50,
        )

    # Dry-run-on-train runs identical pipeline twice without test/pool files & never triggers already-exists guard.
    dry_out = tmp_path / "dry_run_train.json"
    for _ in range(2):
        dry = mod.run_holdout_evaluation(
            train_path=train_p,
            test_path=None,
            pool_path=None,
            rules_path=rules_copy,
            lock_path=lock_path,
            out_json=dry_out,
            features_path=feat_copy,
            lists_dir=lists_dir,
            repo_root=repo,
            n_boot=50,
            dry_run_on_train=True,
        )
        assert dry["evaluation_status"] == "dry_run_on_train"
        assert dry["dataset_sizes"]["test_total"] == len(train_rows)
        assert dry["dataset_sizes"]["benign_pool_total"] == 15
