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
import os
import subprocess
import tempfile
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
    recall_at_fixed_pool_fpr,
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


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(set(y_true.tolist())) < 2:
        return None
    return round(float(roc_auc_score(y_true, scores)), 6)


def _atomic_write_json(out_path: Path, payload: Mapping[str, object]) -> None:
    """Write JSON atomically via a temporary file in ``out_path.parent`` and rename."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".{out_path.stem}_",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _verify_release_git_state(repo_root: Path, required_tag: str = "rules-v2-frozen") -> str:
    """Require a clean git working tree and ``required_tag`` pointing directly to HEAD."""
    head_proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if head_proc.returncode != 0 or not head_proc.stdout.strip():
        raise ValueError(f"Cannot resolve git HEAD in {repo_root}: {head_proc.stderr.strip()}")
    head_commit = head_proc.stdout.strip()

    porcelain = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    if porcelain.returncode != 0:
        raise ValueError(f"git status check failed in {repo_root}: {porcelain.stderr.strip()}")
    if porcelain.stdout.strip():
        raise ValueError(
            "Refusing real holdout run: git working tree is not clean (git status --porcelain is non-empty)."
        )

    tag_proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", f"refs/tags/{required_tag}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if tag_proc.returncode != 0 or not tag_proc.stdout.strip():
        raise ValueError(f"Refusing real holdout run: git tag {required_tag!r} does not exist.")
    tag_commit = tag_proc.stdout.strip()
    if tag_commit != head_commit:
        raise ValueError(
            f"Refusing real holdout run: git tag {required_tag!r} ({tag_commit}) does not point at HEAD ({head_commit})."
        )
    return head_commit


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
    bal_summary["auc"] = _safe_auc(y_test, test_scores)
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
    comb_summary["auc"] = _safe_auc(y_combined, combined_scores)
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
    pool_fpr_recall = recall_at_fixed_pool_fpr(
        test_scores[y_test == 1],
        pool_scores,
        max_fprs=(0.005, 0.01),
    )

    return {
        "balanced_test": bal_summary,
        "benign_pool": pool_summary,
        "combined_holdout": comb_summary,
        "recall_at_fixed_pool_fpr": pool_fpr_recall,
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
        bal["auc"] = _safe_auc(y_test, test_scores)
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
        comb["auc"] = _safe_auc(y_combined, comb_scores)
        comb_cm = comb["confusion_matrix"]
        comb["precision_at_1_to_100"] = precision_at_prior_ratio(
            comb_cm["tp"],
            comb["mal_total"],
            comb_cm["fp"],
            comb["ben_total"],
            ratio=100.0,
        )
        pool_fpr_recall = recall_at_fixed_pool_fpr(
            test_scores[y_test == 1],
            pool_scores,
            max_fprs=(0.005, 0.01),
        )

        results[name] = {
            "oof_calibrated_threshold": threshold,
            "train_params": extra,
            "balanced_test": bal,
            "benign_pool": pool,
            "combined_holdout": comb,
            "recall_at_fixed_pool_fpr": pool_fpr_recall,
        }
    return results


def run_holdout_evaluation(
    *,
    train_path: Path,
    test_path: Path | None,
    pool_path: Path | None,
    rules_path: Path,
    lock_path: Path,
    out_json: Path,
    features_path: Path | None = None,
    lists_dir: Path | None = None,
    repo_root: Path | None = None,
    n_boot: int = 2000,
    dry_run_on_train: bool = False,
    required_tag: str | None = None,
    exploratory: bool = False,
    motivated_by: str | None = None,
) -> dict[str, Any]:
    """Verify release/lock/one-shot guards, run evaluation, and atomically write JSON."""
    eff_root = (
        repo_root.resolve()
        if repo_root is not None
        else (rules_path.resolve().parent.parent if rules_path.resolve().parent.name == "configs" else Path.cwd())
    )

    if dry_run_on_train:
        if out_json.name == "holdout_result.json":
            raise ValueError("Refusing to write --dry-run-on-train output to holdout_result.json.")
    else:
        if out_json.exists():
            raise FileExistsError(
                f"Refusing to run evaluation: {out_json} already exists (result files are single-shot)."
            )

    lock_data = verify_rules_lock(
        rules_path,
        lock_path,
        features_path=features_path,
        lists_dir=lists_dir,
        repo_root=repo_root,
        verify_git=not dry_run_on_train,
    )
    engine = RuleEngine.from_locked(
        rules_path,
        lock_path,
        features_path=features_path,
        lists_dir=lists_dir,
        repo_root=repo_root,
        verify_git=not dry_run_on_train,
    )
    eff_exploratory = exploratory or (engine.config.version >= 3)
    eff_tag = required_tag or f"rules-v{engine.config.version}-frozen"
    if not dry_run_on_train and eff_exploratory and out_json.name == "holdout_result.json":
        raise ValueError(
            "Exploratory post-holdout versions (>= v3) may never overwrite reports/holdout_result.json."
        )

    if dry_run_on_train:
        head_proc = subprocess.run(
            ["git", "-C", str(eff_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        head_commit = head_proc.stdout.strip() if head_proc.returncode == 0 else "unknown"
    else:
        head_commit = _verify_release_git_state(eff_root, required_tag=eff_tag)

    seed = int(lock_data["seed"])

    train_records = load_train_only_records(train_path)
    if dry_run_on_train:
        test_records = list(train_records)
        pool_records = [r for r in train_records if int(r["label"]) == 0]
    else:
        if test_path is None or pool_path is None:
            raise ValueError("test_path and pool_path are required for real holdout evaluation.")
        if test_path.resolve() == train_path.resolve() or pool_path.resolve() == train_path.resolve():
            raise ValueError("Refusing real holdout run when test_path or pool_path points to train_path.")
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
        *[("balanced_test" if not dry_run_on_train else "dry_run_train_as_test", rec, feats) for rec, feats in zip(test_records, test_feats)],
        *[("benign_pool" if not dry_run_on_train else "dry_run_train_benign_as_pool", rec, feats) for rec, feats in zip(pool_records, pool_feats)],
    ]
    top_errors = collect_top_errors(records_with_split, engine, limit=None)

    baselines = _evaluate_train_fitted_baselines(
        train_records=train_records,
        test_records=test_records,
        test_feats=test_feats,
        pool_records=pool_records,
        pool_feats=pool_feats,
        seed=seed,
        n_boot=n_boot,
    )

    eval_status = (
        "dry_run_on_train"
        if dry_run_on_train
        else ("exploratory_post_holdout" if eff_exploratory else "confirmatory_single_shot")
    )
    result: dict[str, Any] = {
        "evaluation_status": eval_status,
        "motivated_by": motivated_by or ("v2_holdout_errors" if eff_exploratory else None),
        "git_head_commit": head_commit,
        "frozen_tag": eff_tag if not dry_run_on_train else None,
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

    _atomic_write_json(out_json, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-shot holdout evaluation (or exploratory version run) against frozen configs/rules.lock.",
    )
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--test-path", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--pool-path", type=Path, default=Path("data/processed/test_benign_pool.jsonl"))
    parser.add_argument("--rules-path", type=Path, default=Path("configs/rules.yaml"))
    parser.add_argument("--lock-path", type=Path, default=Path("configs/rules.lock"))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument(
        "--dry-run-on-train",
        action="store_true",
        help="Run identical code path on train.jsonl (and benign train as pool) -> reports/dry_run_train.json.",
    )
    parser.add_argument(
        "--exploratory",
        action="store_true",
        help="Mark run as exploratory_post_holdout (required for rule versions >= v3).",
    )
    parser.add_argument("--motivated-by", type=str, default=None)
    parser.add_argument("--required-tag", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_json = (
        args.out_json
        if args.out_json is not None
        else (
            Path("reports/dry_run_train.json")
            if args.dry_run_on_train
            else (Path("reports/exploratory_v3.json") if args.exploratory else Path("reports/holdout_result.json"))
        )
    )
    try:
        res = run_holdout_evaluation(
            train_path=args.train_path,
            test_path=None if args.dry_run_on_train else args.test_path,
            pool_path=None if args.dry_run_on_train else args.pool_path,
            rules_path=args.rules_path,
            lock_path=args.lock_path,
            out_json=out_json,
            n_boot=args.n_boot,
            dry_run_on_train=args.dry_run_on_train,
            required_tag=args.required_tag,
            exploratory=args.exploratory,
            motivated_by=args.motivated_by,
        )
    except (FileExistsError, ValueError) as exc:
        raise SystemExit(f"Holdout evaluation refused: {exc}") from exc

    h_bal = res["headline"]["balanced_test"]
    h_pool = res["headline"]["benign_pool"]
    h_comb = res["headline"]["combined_holdout"]
    mode_lbl = res["evaluation_status"].upper()
    print(f"=== {mode_lbl} (lock_sha256={res['lock']['lock_sha256']}, head={res['git_head_commit']}) ===")
    print(
        f"Balanced ({h_bal['mal_total']}/{h_bal['ben_total']}): "
        f"P={100*h_bal['precision']:.2f}%, R={100*h_bal['recall']:.2f}%, "
        f"F1={100*h_bal['f1']:.2f}%, FPR={100*h_bal['fpr']:.2f}%"
    )
    print(
        f"Pool ({h_pool['ben_total']}): FPR={100*h_pool['fpr']:.2f}% | "
        f"Combined ({h_comb['mal_total']}/{h_comb['ben_total']}): FPR={100*h_comb['fpr']:.2f}%"
    )
    print(f"Saved report to {out_json}")


if __name__ == "__main__":
    main()
