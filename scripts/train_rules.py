"""Phase 5 train-only CLI: fit rule weights via grouped CV, compare baselines, audit YAML, and freeze lock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from url_analyzer.evaluation import (
    analyze_tp_rule_attribution,
    cluster_bootstrap_metrics,
    leave_one_rule_out_ablation,
    list_benign_false_positives,
)
from url_analyzer.rule_engine import RuleEngine, write_rules_lock
from url_analyzer.rule_trainer import (
    compute_detailed_classification_metrics,
    evaluate_yaml_rules_oof,
    find_threshold_at_max_fpr,
    load_train_only_records,
    run_grouped_cv_comparison,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit non-negative L1 rule weights on train.jsonl grouped CV and evaluate baselines.",
    )
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--rules-path", type=Path, default=Path("configs/rules.yaml"))
    parser.add_argument("--lock-path", type=Path, default=Path("configs/rules.lock"))
    parser.add_argument("--out-json", type=Path, default=Path("data/processed/phase5_cv_report.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--fit-only", action="store_true", help="Fit weights & baselines without loading configs/rules.yaml.")
    parser.add_argument("--freeze", action="store_true", help="Write configs/rules.lock SHA-256 + seed after auditing rules.yaml.")
    return parser.parse_args()


def _print_cv_report(cv_res: dict[str, Any], records: list[dict[str, object]]) -> dict[str, Any]:
    oof_int_scores = cv_res["oof_nonneg_int_scores"]
    import numpy as np

    y = np.array([int(r["label"]) for r in records], dtype=int)
    oof_thresh_info = find_threshold_at_max_fpr(y, oof_int_scores, max_fpr=0.01)
    oof_detailed = compute_detailed_classification_metrics(
        records,
        oof_int_scores,
        threshold=float(oof_thresh_info["threshold"]),
        borderline_low=40.0,
        borderline_high=70.0,
    )

    print(
        f"=== PHASE 5 GROUPED CV FIT & BASELINE COMPARISON (TRAIN ONLY, n={cv_res['n_records']}, "
        f"clusters={cv_res['n_joint_clusters']}, folds={cv_res['n_folds']}) ==="
    )
    print(f"Selected alpha (non-neg L1): {cv_res['selected_alpha']} | Selected C (std L1): {cv_res['selected_C']}")
    print(f"Non-neg L1 bias: {cv_res['nonneg_l1_bias']} | Integer point scale factor: {cv_res['scale_factor']}")

    print("\n1. LEARNED WEIGHTS & SELECTED FEATURES VS HAND-WRITTEN RULES")
    hdr = f"{'Rule ID':<34} | {'NonNeg L1':>10} | {'Sug Pts':>7} | {'Std L1':>10} | {'Tree Imp':>10}"
    print(hdr)
    print("-" * len(hdr))
    for name in cv_res["rule_names"]:
        print(
            f"{name:<34} | {cv_res['nonneg_l1_weights'][name]:>10.4f} | "
            f"{cv_res['suggested_integer_points'][name]:>7d} | "
            f"{cv_res['std_l1_weights'][name]:>10.4f} | "
            f"{cv_res['tree_feature_importances'][name]:>10.4f}"
        )

    print("\n2. OUT-OF-FOLD COMPARISON AT FPR <= 1.0%")
    print(f"{'Model':<26} | {'AUC':>7} | {'Thresh':>8} | {'Recall':>8} | {'Precision':>9} | {'FPR':>8} | {'TP':>4} | {'FP':>3}")
    print("-" * 92)
    for m_name, metrics in cv_res["oof_comparisons"].items():
        print(
            f"{m_name:<26} | {metrics['auc']:>7.4f} | {metrics['threshold']:>8.4f} | "
            f"{100.0 * metrics['recall']:>7.2f}% | {100.0 * metrics['precision']:>8.2f}% | "
            f"{100.0 * metrics['fpr']:>7.2f}% | {metrics['tp']:>4d} | {metrics['fp']:>3d}"
        )

    print("\n3. OOF NON-NEGATIVE INTEGER RULE SCORE DETAILS (AT OOF FPR <= 1% THRESHOLD)")
    print(
        f"OOF Threshold: {oof_detailed['threshold']} | "
        f"Precision: {100.0 * oof_detailed['precision']:.2f}% "
        f"[{100.0 * oof_detailed['precision_ci_95'][1]:.2f}%, {100.0 * oof_detailed['precision_ci_95'][2]:.2f}%] | "
        f"Recall: {100.0 * oof_detailed['recall']:.2f}% "
        f"[{100.0 * oof_detailed['recall_ci_95'][1]:.2f}%, {100.0 * oof_detailed['recall_ci_95'][2]:.2f}%] | "
        f"FPR: {100.0 * oof_detailed['fpr']:.2f}% "
        f"[{100.0 * oof_detailed['fpr_ci_95'][1]:.2f}%, {100.0 * oof_detailed['fpr_ci_95'][2]:.2f}%]"
    )
    print(
        f"OOF Borderline [40, 70): mal={oof_detailed['borderline_mal_count']}/{oof_detailed['mal_total']}, "
        f"ben={oof_detailed['borderline_ben_count']}/{oof_detailed['ben_total']}"
    )
    print("Per benign stratum (OOF FPR & Wilson 95% CI):")
    for s_name, s_val in oof_detailed["benign_strata"].items():
        print(f"  - {s_name:<16}: {s_val['formatted']} (borderline={s_val['borderline_count']})")
    print("Per malicious source (OOF Recall & Wilson 95% CI):")
    for src, src_val in oof_detailed["per_mal_source"].items():
        print(f"  - {src:<16}: {src_val['formatted']} (borderline={src_val['borderline_count']})")
    return oof_detailed


def _print_yaml_eval(yaml_eval: dict[str, Any]) -> None:
    print("\n4. HAND-REVIEWED CONFIGS/RULES.YAML VERIFICATION (TRAIN SPLIT & 5-FOLD OOF THRESHOLDS)")
    print(f"Configured flag_threshold: {yaml_eval['configured_flag_threshold']} | Borderline band: {yaml_eval['configured_borderline_band']}")
    print(f"OOF fold headline thresholds (FPR <= 1%): {yaml_eval['oof_fold_thresholds_headline']}")
    print(
        f"OOF headline CV @1% FPR -> Recall={100.0 * yaml_eval['oof_headline_cv_at_1pct_fpr']['recall']:.2f}%, "
        f"FPR={100.0 * yaml_eval['oof_headline_cv_at_1pct_fpr']['fpr']:.2f}%"
    )
    print(
        f"OOF full     CV @1% FPR -> Recall={100.0 * yaml_eval['oof_full_cv_at_1pct_fpr']['recall']:.2f}%, "
        f"FPR={100.0 * yaml_eval['oof_full_cv_at_1pct_fpr']['fpr']:.2f}%"
    )
    for label, key in (
        ("HEADLINE (measured rules only)", "headline_metrics_at_configured_threshold"),
        ("FULL (measured + prior_only)", "full_metrics_at_configured_threshold"),
    ):
        m = yaml_eval[key]
        print(
            f"\n  [{label} @ score >= {m['threshold']}] "
            f"Precision={100.0 * m['precision']:.2f}%, Recall={100.0 * m['recall']:.2f}%, FPR={100.0 * m['fpr']:.2f}% | "
            f"Borderline [40,70): mal={m['borderline_mal_count']}, ben={m['borderline_ben_count']}"
        )
        for s_name, s_val in m["benign_strata"].items():
            print(f"    - {s_name:<16}: {s_val['formatted']} (borderline={s_val['borderline_count']})")
        for src, src_val in m["per_mal_source"].items():
            print(f"    - {src:<16}: {src_val['formatted']} (borderline={src_val['borderline_count']})")

    if "cluster_bootstrap_fpr_ci_95" in yaml_eval:
        boot = yaml_eval["cluster_bootstrap_fpr_ci_95"]
        if boot.get("fpr_ci_95") is not None:
            ci_str = f"[{100.0 * boot['fpr_ci_95'][0]:.2f}%, {100.0 * boot['fpr_ci_95'][1]:.2f}%]"
        else:
            ci_str = f"dropped ({boot.get('fpr_dropped_reason', 'zero_events')})"
        print(
            f"\n  [CLUSTER BOOTSTRAP BY REGISTERED DOMAIN (n_domains={boot['n_ben_domains']}, n_boot={boot['n_boot']})] "
            f"FPR 95% CI={ci_str}"
        )
    if "benign_false_positives" in yaml_eval:
        fps = yaml_eval["benign_false_positives"]
        print(
            f"  [BENIGN FPs @ {yaml_eval['configured_flag_threshold']}] "
            f"count={fps['count']}, distinct_domains={fps['distinct_registered_domains_count']} "
            f"{fps['distinct_registered_domains']}"
        )
    if "tp_rule_attribution" in yaml_eval:
        attr = yaml_eval["tp_rule_attribution"]
        coarse = attr["coarse_only_detections"]
        print(
            f"  [TP RULE ATTRIBUTION (TP={attr['tp_total']})] "
            f"{{suspicious_tld, ip_host_or_nondefault_port}} alone: {coarse['total']}/{attr['tp_total']} "
            f"({100.0 * coarse['share']:.2f}%)"
        )


def main() -> None:
    args = parse_args()
    records = load_train_only_records(args.train_path)
    cv_res = run_grouped_cv_comparison(records, n_splits=args.n_splits, seed=args.seed)
    oof_detailed = _print_cv_report(cv_res, records)

    serializable_report: dict[str, Any] = {
        k: v for k, v in cv_res.items() if k not in ("oof_nonneg_int_scores", "extracted_features")
    }
    serializable_report["oof_nonneg_int_detailed"] = oof_detailed

    if not args.fit_only and args.rules_path.exists():
        import numpy as np

        yaml_eval = evaluate_yaml_rules_oof(
            records,
            args.rules_path,
            n_splits=args.n_splits,
            seed=args.seed,
        )
        engine = RuleEngine.from_yaml(args.rules_path)
        feats_list = cv_res["extracted_features"]
        y_arr = np.array([int(r["label"]) for r in records], dtype=int)
        pred_flags = np.array(
            [int(engine.score_features(f)["headline_score"]) >= engine.config.flag_threshold for f in feats_list],  # type: ignore[arg-type]
            dtype=bool,
        )
        yaml_eval["cluster_bootstrap_fpr_ci_95"] = cluster_bootstrap_metrics(
            records,
            y_arr,
            pred_flags,
            n_boot=2000,
            seed=args.seed,
        )
        yaml_eval["benign_false_positives"] = list_benign_false_positives(records, engine, feats_list)
        yaml_eval["tp_rule_attribution"] = analyze_tp_rule_attribution(engine, feats_list, y_arr)
        yaml_eval["leave_one_rule_out_ablation"] = leave_one_rule_out_ablation(engine, y_arr, feats_list)
        _print_yaml_eval(yaml_eval)
        serializable_report["yaml_eval"] = yaml_eval

    if args.freeze:
        if not args.rules_path.exists():
            raise SystemExit(f"Cannot freeze missing rules file: {args.rules_path}")
        lock_payload = write_rules_lock(args.rules_path, args.lock_path, seed=args.seed)
        print(
            f"\nFrozen lock v{lock_payload['lock_version']} written to {args.lock_path}: "
            f"lock_sha256={lock_payload['lock_sha256']} | git_commit={lock_payload['git_commit']}"
        )
        serializable_report["rules_lock"] = lock_payload

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(serializable_report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
