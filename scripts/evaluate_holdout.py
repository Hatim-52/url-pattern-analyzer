"""Phase 6 single-shot holdout evaluation script.

METHODOLOGY & SECURITY GUARDS:
1. Refuses to run unless ``configs/rules.lock`` verifies (hashes of rules.yaml,
   features.py, all configs/lists/* files, thresholds, seed, and bound git commit).
2. Refuses to run if ``reports/holdout_result.json`` (or ``--out-json``) already
   exists, enforcing single-shot confirmatory use of the holdout splits.
3. Never fetches or resolves any URL; all exported sample URLs are defanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from url_analyzer.evaluation import (
    analyze_tp_rule_attribution,
    collect_top_errors,
    compute_slice_breakdowns,
    extract_features_matrix,
    leave_one_rule_out_ablation,
    precision_at_prior_ratio,
    summarize_binary_classification,
)
from url_analyzer.rule_engine import RuleDefinition, RuleEngine, matches_rule, verify_rules_lock
from url_analyzer.rule_trainer import (
    MEASURED_RULE_SPECS,
    assign_joint_cluster_ids,
    find_threshold_at_max_fpr,
    load_train_only_records,
    run_grouped_cv_comparison,
)


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def _eval_rule_matrix_from_features(
    extracted: Sequence[Mapping[str, int | float | bool]],
    specs: Sequence[Mapping[str, Any]] = MEASURED_RULE_SPECS,
) -> np.ndarray:
    rule_defs = [
        RuleDefinition(
            id=spec["id"],
            description=spec["description"],
            weight=0,
            reason=spec["reason"],
            features=list(spec["features"]),
            match=spec["match"],
            status=spec["status"],
            enabled=True,
        )
        for spec in specs
    ]
    mat = np.zeros((len(extracted), len(rule_defs)), dtype=np.float64)
    for i, feats in enumerate(extracted):
        for j, rdef in enumerate(rule_defs):
            mat[i, j] = 1.0 if matches_rule(rdef, feats) else 0.0
    return mat


def _evaluate_score_mode(
    *,
    engine: RuleEngine,
    test_records: Sequence[Mapping[str, object]],
    test_feats: Sequence[Mapping[str, int | float | bool]],
    pool_records: Sequence[Mapping[str, object]],
    pool_feats: Sequence[Mapping[str, int | float | bool]],
    score_mode: str,
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    thresh = engine.config.flag_threshold
    score_key = "headline_score" if score_mode == "headline" else "full_score"

    y_test = np.array([int(r["label"]) for r in test_records], dtype=int)
    test_scores = np.array([int(engine.score_features(f)[score_key]) for f in test_feats], dtype=np.float64)  # type: ignore[arg-type]
    test_flags = test_scores >= float(thresh)

    y_pool = np.array([int(r["label"]) for r in pool_records], dtype=int)
    pool_scores = np.array([int(engine.score_features(f)[score_key]) for f in pool_feats], dtype=np.float64)  # type: ignore[arg-type]
    pool_flags = pool_scores >= float(thresh)

    combined_records = [*test_records, *pool_records]
    y_combined = np.concatenate([y_test, y_pool])
    combined_scores = np.concatenate([test_scores, pool_scores])
    combined_flags = np.concatenate([test_flags, pool_flags])

    bal_summary = summarize_binary_classification(test_records, y_test, test_flags, n_boot=n_boot, seed=seed)
    bal_summary["auc"] = round(float(roc_auc_score(y_test, test_scores)), 6)
    bal_cm = bal_summary["confusion_matrix"]
    bal_summary["precision_at_1_to_100"] = precision_at_prior_ratio(
        bal_cm["tp"],
        bal_summary["mal_total"],
        bal_cm["fp"],
        bal_summary["ben_total"],
        ratio=100.0,
    )

    pool_summary = summarize_binary_classification(pool_records, y_pool, pool_flags, n_boot=n_boot, seed=seed)
    pool_cm = pool_summary["confusion_matrix"]
    pool_summary["precision_at_1_to_100_with_test_recall"] = precision_at_prior_ratio(
        bal_cm["tp"],
        bal_summary["mal_total"],
        pool_cm["fp"],
        pool_summary["ben_total"],
        ratio=100.0,
    )

    comb_summary = summarize_binary_classification(
        combined_records,
        y_combined,
        combined_flags,
        n_boot=n_boot,
        seed=seed,
    )
    comb_summary["auc"] = round(float(roc_auc_score(y_combined, combined_scores)), 6)
    comb_cm = comb_summary["confusion_matrix"]
    comb_summary["precision_at_1_to_100"] = precision_at_prior_ratio(
        comb_cm["tp"],
        comb_summary["mal_total"],
        comb_cm["fp"],
        comb_summary["ben_total"],
        ratio=100.0,
    )

    breakdowns = compute_slice_breakdowns(
        test_records,
        test_scores,
        flag_threshold=thresh,
        borderline_low=engine.config.borderline_low,
        borderline_high=engine.config.borderline_high,
        pool_records=pool_records,
        pool_scores=pool_scores,
    )
    attribution = analyze_tp_rule_attribution(engine, test_feats, y_test, score_mode=score_mode)
    ablation = leave_one_rule_out_ablation(
        engine,
        y_test,
        test_feats,
        pool_features=pool_feats,
        score_mode=score_mode,
    )

    return {
        "balanced_test": bal_summary,
        "benign_pool": pool_summary,
        "combined_holdout": comb_summary,
        "breakdowns": breakdowns,
        "tp_rule_attribution": attribution,
        "leave_one_rule_out_ablation": ablation,
    }


def _evaluate_train_fitted_baselines(
    *,
    train_records: Sequence[Mapping[str, object]],
    test_records: Sequence[Mapping[str, object]],
    test_feats: Sequence[Mapping[str, int | float | bool]],
    pool_records: Sequence[Mapping[str, object]],
    pool_feats: Sequence[Mapping[str, int | float | bool]],
    seed: int,
    n_splits: int = 5,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Fit L1 LogReg and shallow Decision Tree on train.jsonl only, then evaluate once on holdout."""
    cv_res = run_grouped_cv_comparison(train_records, n_splits=n_splits, seed=seed)
    best_c = float(cv_res["selected_C"])

    train_feats = cv_res["extracted_features"]
    x_train = _eval_rule_matrix_from_features(train_feats, MEASURED_RULE_SPECS)
    y_train = np.array([int(r["label"]) for r in train_records], dtype=int)
    groups = assign_joint_cluster_ids(train_records)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(x_train, y_train, groups))

    # Calibrate probability thresholds strictly from train OOF predictions (FPR <= 1%).
    oof_l1 = np.zeros(len(train_records), dtype=np.float64)
    oof_tree = np.zeros(len(train_records), dtype=np.float64)
    for tr_idx, va_idx in folds:
        l1_f = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=best_c, random_state=seed, max_iter=1000)
        l1_f.fit(x_train[tr_idx], y_train[tr_idx])
        oof_l1[va_idx] = l1_f.predict_proba(x_train[va_idx])[:, 1]

        tree_f = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=seed)
        tree_f.fit(x_train[tr_idx], y_train[tr_idx])
        oof_tree[va_idx] = tree_f.predict_proba(x_train[va_idx])[:, 1]

    th_l1 = float(find_threshold_at_max_fpr(y_train, oof_l1, max_fpr=0.01)["threshold"])
    th_tree = float(find_threshold_at_max_fpr(y_train, oof_tree, max_fpr=0.01)["threshold"])

    full_l1 = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=best_c, random_state=seed, max_iter=1000)
    full_l1.fit(x_train, y_train)
    full_tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=seed)
    full_tree.fit(x_train, y_train)

    x_test = _eval_rule_matrix_from_features(test_feats, MEASURED_RULE_SPECS)
    x_pool = _eval_rule_matrix_from_features(pool_feats, MEASURED_RULE_SPECS)
    y_test = np.array([int(r["label"]) for r in test_records], dtype=int)
    y_pool = np.array([int(r["label"]) for r in pool_records], dtype=int)
    combined_records = [*test_records, *pool_records]
    y_combined = np.concatenate([y_test, y_pool])

    results: dict[str, Any] = {}
    for name, model, threshold, extra in (
        ("std_l1_logreg", full_l1, th_l1, {"selected_C": best_c}),
        ("shallow_decision_tree", full_tree, th_tree, {"max_depth": 3, "min_samples_leaf": 10}),
    ):
        test_scores = model.predict_proba(x_test)[:, 1]
        pool_scores = model.predict_proba(x_pool)[:, 1]
        comb_scores = np.concatenate([test_scores, pool_scores])

        test_flags = test_scores >= threshold
        pool_flags = pool_scores >= threshold
        comb_flags = comb_scores >= threshold

        bal = summarize_binary_classification(test_records, y_test, test_flags, n_boot=n_boot, seed=seed)
        bal["auc"] = round(float(roc_auc_score(y_test, test_scores)), 6)
        bal_cm = bal["confusion_matrix"]
        bal["precision_at_1_to_100"] = precision_at_prior_ratio(
            bal_cm["tp"],
            bal["mal_total"],
            bal_cm["fp"],
            bal["ben_total"],
            ratio=100.0,
        )

        pool = summarize_binary_classification(pool_records, y_pool, pool_flags, n_boot=n_boot, seed=seed)
        comb = summarize_binary_classification(combined_records, y_combined, comb_flags, n_boot=n_boot, seed=seed)
        comb["auc"] = round(float(roc_auc_score(y_combined, comb_scores)), 6)
        comb_cm = comb["confusion_matrix"]
        comb["precision_at_1_to_100"] = precision_at_prior_ratio(
            comb_cm["tp"],
            comb["mal_total"],
            comb_cm["fp"],
            comb["ben_total"],
            ratio=100.0,
        )

        results[name] = {
            "oof_calibrated_threshold": threshold,
            "train_params": extra,
            "balanced_test": bal,
            "benign_pool": pool,
            "combined_holdout": comb,
        }
    return results


def run_holdout_evaluation(
    *,
    train_path: Path,
    test_path: Path,
    pool_path: Path,
    rules_path: Path,
    lock_path: Path,
    out_json: Path,
    features_path: Path | None = None,
    lists_dir: Path | None = None,
    repo_root: Path | None = None,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Verify frozen lock and one-shot output guard, then run full Phase 6 evaluation."""
    if out_json.exists():
        raise FileExistsError(
            f"Refusing to run holdout evaluation: {out_json} already exists (test set may only be evaluated once)."
        )

    lock_data = verify_rules_lock(
        rules_path,
        lock_path,
        features_path=features_path,
        lists_dir=lists_dir,
        repo_root=repo_root,
        verify_git=True,
    )
    engine = RuleEngine.from_locked(
        rules_path,
        lock_path,
        features_path=features_path,
        lists_dir=lists_dir,
        repo_root=repo_root,
        verify_git=True,
    )
    seed = int(lock_data["seed"])

    train_records = load_train_only_records(train_path)
    test_records = _load_jsonl(test_path)
    pool_records = _load_jsonl(pool_path)

    test_feats = extract_features_matrix(test_records)
    pool_feats = extract_features_matrix(pool_records)

    headline = _evaluate_score_mode(
        engine=engine,
        test_records=test_records,
        test_feats=test_feats,
        pool_records=pool_records,
        pool_feats=pool_feats,
        score_mode="headline",
        seed=seed,
        n_boot=n_boot,
    )
    full = _evaluate_score_mode(
        engine=engine,
        test_records=test_records,
        test_feats=test_feats,
        pool_records=pool_records,
        pool_feats=pool_feats,
        score_mode="full",
        seed=seed,
        n_boot=n_boot,
    )

    records_with_split = [
        *[("balanced_test", rec, feats) for rec, feats in zip(test_records, test_feats)],
        *[("benign_pool", rec, feats) for rec, feats in zip(pool_records, pool_feats)],
    ]
    top_errors = collect_top_errors(records_with_split, engine, limit=10)

    baselines = _evaluate_train_fitted_baselines(
        train_records=train_records,
        test_records=test_records,
        test_feats=test_feats,
        pool_records=pool_records,
        pool_feats=pool_feats,
        seed=seed,
        n_boot=n_boot,
    )

    result: dict[str, Any] = {
        "evaluation_status": "confirmatory_single_shot",
        "lock": lock_data,
        "dataset_sizes": {
            "train_total": len(train_records),
            "test_total": len(test_records),
            "test_malicious": sum(1 for r in test_records if int(r["label"]) == 1),
            "test_benign": sum(1 for r in test_records if int(r["label"]) == 0),
            "benign_pool_total": len(pool_records),
            "all_holdout_benign": sum(1 for r in test_records if int(r["label"]) == 0) + len(pool_records),
        },
        "headline": headline,
        "full": full,
        "top_errors": top_errors,
        "baselines_train_only": baselines,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-shot Phase 6 confirmatory holdout evaluation against frozen configs/rules.lock.",
    )
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--test-path", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--pool-path", type=Path, default=Path("data/processed/test_benign_pool.jsonl"))
    parser.add_argument("--rules-path", type=Path, default=Path("configs/rules.yaml"))
    parser.add_argument("--lock-path", type=Path, default=Path("configs/rules.lock"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/holdout_result.json"))
    parser.add_argument("--n-boot", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        res = run_holdout_evaluation(
            train_path=args.train_path,
            test_path=args.test_path,
            pool_path=args.pool_path,
            rules_path=args.rules_path,
            lock_path=args.lock_path,
            out_json=args.out_json,
            n_boot=args.n_boot,
        )
    except (FileExistsError, ValueError) as exc:
        raise SystemExit(f"Holdout evaluation refused: {exc}") from exc

    h_bal = res["headline"]["balanced_test"]
    h_pool = res["headline"]["benign_pool"]
    h_comb = res["headline"]["combined_holdout"]
    print(f"=== PHASE 6 HOLDOUT RESULT (lock_sha256={res['lock']['lock_sha256']}) ===")
    print(
        f"Balanced test ({h_bal['mal_total']}/{h_bal['ben_total']}): "
        f"P={100*h_bal['precision']:.2f}%, R={100*h_bal['recall']:.2f}%, "
        f"F1={100*h_bal['f1']:.2f}%, FPR={100*h_bal['fpr']:.2f}%"
    )
    print(
        f"Benign pool ({h_pool['ben_total']}): FPR={100*h_pool['fpr']:.2f}% | "
        f"Combined ({h_comb['mal_total']}/{h_comb['ben_total']}): FPR={100*h_comb['fpr']:.2f}%"
    )
    print(f"Saved full holdout report to {args.out_json}")


if __name__ == "__main__":
    main()
