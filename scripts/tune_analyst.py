"""Phase 7 train-only Tier-2 analyst prompt evaluation, comparison, and lock CLI.

Strictly train-only: never loads or inspects ``test.jsonl`` or ``test_benign_pool.jsonl``.
Supports prompt tuning iterations (<= 3), computes per-class precision/recall,
``uncertain`` shares, and combined Tier-1 + Tier-2 recall/FPR vs Tier-1 alone and L1 LogReg.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

from url_analyzer.analyst import (
    ANALYST_MAX_OUTPUT_TOKENS,
    ANALYST_TEMPERATURE,
    AnalystBatchItem,
    AnalystCache,
    BorderlineAnalyst,
    DailyQuotaInterrupted,
    atomic_write_json,
    compute_band_metrics,
    compute_band_slices_and_audit,
    compute_combined_system_metrics,
    evaluate_borderline_batch,
    write_analyst_lock,
)
from url_analyzer.defang import defang_url
from url_analyzer.evaluation import precision_at_prior_ratio, summarize_binary_classification
from url_analyzer.llm_client import AttemptCapExceededError, EX_TEMPFAIL_EXIT_CODE, GeminiClient
from url_analyzer.prompt_audit import assert_prompt_has_no_train_literals
from url_analyzer.rule_engine import RuleEngine
from url_analyzer.rule_trainer import (
    find_threshold_at_max_fpr,
    load_train_only_records,
    run_grouped_cv_comparison,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate & tune the Tier-2 borderline analyst on train.jsonl [40, 70) only.",
    )
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--rules-path", type=Path, default=Path("configs/rules.yaml"))
    parser.add_argument("--rules-lock-path", type=Path, default=Path("configs/rules.lock"))
    parser.add_argument("--prompt-path", type=Path, default=Path("prompts/borderline_analyst.md"))
    parser.add_argument("--analyst-lock-path", type=Path, default=Path("configs/analyst.lock"))
    parser.add_argument("--cache-path", type=Path, default=Path("data/processed/analyst_cache.jsonl"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/analyst_train_tuning.json"))
    parser.add_argument("--iteration", type=int, default=1)
    parser.add_argument("--mal-sample", type=int, default=0, help="0 = evaluate ALL train borderline malicious URLs; >0 = stratified sample size.")
    parser.add_argument("--min-interval", type=float, default=1.2, help="Min seconds between live Gemini calls.")
    parser.add_argument("--max-api-calls", type=int, default=480, help="Daily/run cap on live API calls (resumable via cache without writing partial report).")
    parser.add_argument("--model", type=str, default=None, help="Override GEMINI_MODEL from .env.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze", action="store_true", help="Write configs/analyst.lock binding prompt + model + schema + list files.")
    return parser.parse_args()


def _select_stratified_mal_indices(
    band_mal_items: list[tuple[int, str]],
    target_n: int,
    seed: int,
) -> set[int]:
    if target_n <= 0 or target_n >= len(band_mal_items):
        return {idx for idx, _ in band_mal_items}
    rng = np.random.default_rng(seed)
    by_rule: dict[str, list[int]] = {}
    for idx, top_rule in band_mal_items:
        by_rule.setdefault(top_rule, []).append(idx)
    selected: list[int] = []
    # Proportional allocation with at least 1 per stratum where possible.
    total = len(band_mal_items)
    for rkey, idxs in sorted(by_rule.items()):
        perm = rng.permutation(idxs).tolist()
        k = max(1, round(target_n * (len(idxs) / total)))
        selected.extend(perm[:k])
    chosen = set(selected[:target_n])
    if len(chosen) < target_n:
        remaining = [idx for idx, _ in band_mal_items if idx not in chosen]
        extra = rng.permutation(remaining).tolist()[: target_n - len(chosen)]
        chosen.update(extra)
    return chosen


def run_train_tuning(
    *,
    train_path: Path,
    rules_path: Path,
    rules_lock_path: Path,
    prompt_path: Path,
    analyst_lock_path: Path,
    cache_path: Path,
    out_json: Path,
    iteration: int = 3,
    mal_sample: int = 0,
    min_interval: float = 1.2,
    max_api_calls: int = 480,
    model: str | None = None,
    seed: int = 42,
    freeze: bool = False,
    llm_client: Any = None,
) -> dict[str, Any]:
    """Run train-only borderline evaluation with literal gate, daily API cap, and atomic output."""
    literal_audit = assert_prompt_has_no_train_literals(
        prompt_path=prompt_path,
        train_path=train_path,
    )

    engine = RuleEngine.from_locked(rules_path, rules_lock_path, verify_git=False)
    records = load_train_only_records(train_path)
    y = np.array([int(r["label"]) for r in records], dtype=int)

    tier1_results = [engine.score(str(r["url"])) for r in records]
    tier1_scores = [int(res["headline_score"]) for res in tier1_results]  # type: ignore[arg-type]

    band_mal_items: list[tuple[int, str]] = []
    band_ben_indices: list[int] = []
    for idx, (rec, res) in enumerate(zip(records, tier1_results)):
        sc = int(res["headline_score"])  # type: ignore[arg-type]
        if 40 <= sc < 70:
            if int(rec["label"]) == 1:
                trig = res.get("headline_triggered_rules", [])
                top_rule = str(trig[0]["id"]) if trig else "none"  # type: ignore[index]
                band_mal_items.append((idx, top_rule))
            else:
                band_ben_indices.append(idx)

    selected_mal = _select_stratified_mal_indices(band_mal_items, mal_sample, seed)
    eval_indices = sorted(selected_mal | set(band_ben_indices))

    client = llm_client or GeminiClient(
        model=model,
        min_interval_seconds=min_interval,
        max_output_tokens=ANALYST_MAX_OUTPUT_TOKENS,
    )
    cache = AnalystCache(cache_path)
    analyst = BorderlineAnalyst(
        prompt_path=prompt_path,
        llm_client=client,
        cache=cache,
        temperature=ANALYST_TEMPERATURE,
        max_output_tokens=ANALYST_MAX_OUTPUT_TOKENS,
    )

    batch_items = [
        AnalystBatchItem(
            split_name="train",
            index=idx,
            record=records[idx],
            tier1_result=tier1_results[idx],
        )
        for idx in eval_indices
    ]
    batch_res = evaluate_borderline_batch(
        analyst=analyst,
        items=batch_items,
        max_api_calls=max_api_calls,
        include_split=False,
    )
    band_entries = batch_res.entries
    verdict_by_index: dict[int, Any] = {
        idx: verdict for (_, idx), verdict in batch_res.verdicts_by_split_index.items()
    }
    cache_hits = batch_res.cache_hits
    api_calls = batch_res.api_calls

    if len(band_entries) != len(eval_indices):
        raise RuntimeError(
            f"Incomplete train-band run ({len(band_entries)}/{len(eval_indices)}); refusing to write partial result."
        )

    band_metrics = compute_band_metrics(band_entries, n_boot=2000, seed=seed)
    slices_and_audit = compute_band_slices_and_audit(band_entries, n_boot=2000, seed=seed)
    full_band_evaluated = len(selected_mal) == len(band_mal_items)

    # Tier-1 alone & L1 LogReg OOF baselines on train.jsonl
    t1_flags = np.array([sc >= engine.config.flag_threshold for sc in tier1_scores], dtype=bool)
    tier1_summary = summarize_binary_classification(records, y, t1_flags, n_boot=2000, seed=seed)
    tier1_cm = tier1_summary["confusion_matrix"]
    tier1_summary["precision_at_1_to_100"] = precision_at_prior_ratio(
        tier1_cm["tp"], tier1_summary["mal_total"], tier1_cm["fp"], tier1_summary["ben_total"]
    )

    cv_res = run_grouped_cv_comparison(records, n_splits=5, seed=seed)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from url_analyzer.rule_trainer import MEASURED_RULE_SPECS, assign_joint_cluster_ids, build_rule_feature_matrix

    x_mat, _, _ = build_rule_feature_matrix(records, MEASURED_RULE_SPECS)
    groups = assign_joint_cluster_ids(records)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_l1 = np.zeros(len(records), dtype=np.float64)
    best_c = float(cv_res["selected_C"])
    for tr_idx, va_idx in splitter.split(x_mat, y, groups):
        clf = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=best_c, random_state=seed, max_iter=1000)
        clf.fit(x_mat[tr_idx], y[tr_idx])
        oof_l1[va_idx] = clf.predict_proba(x_mat[va_idx])[:, 1]
    l1_th = float(find_threshold_at_max_fpr(y, oof_l1, max_fpr=0.01)["threshold"])
    l1_summary = summarize_binary_classification(records, y, oof_l1 >= l1_th, n_boot=2000, seed=seed)
    l1_cm = l1_summary["confusion_matrix"]
    l1_summary["precision_at_1_to_100"] = precision_at_prior_ratio(
        l1_cm["tp"], l1_summary["mal_total"], l1_cm["fp"], l1_summary["ben_total"]
    )

    combined_summary: dict[str, Any] | None = None
    if full_band_evaluated:
        combined_summary = compute_combined_system_metrics(
            records=records,
            tier1_scores=tier1_scores,
            verdict_by_index=verdict_by_index,
            flag_threshold=engine.config.flag_threshold,
            n_boot=2000,
            seed=seed,
        )

    err_by_rule: dict[str, Counter[str]] = {}
    for entry in band_entries:
        rkey = ",".join(entry["tier1_rules"])
        bucket = err_by_rule.setdefault(rkey, Counter())
        bucket[f"y{entry['label']}_{entry['verdict']}"] += 1

    output: dict[str, Any] = {
        "scope": "train_only_band_tuning",
        "iteration": iteration,
        "full_train_band_evaluated": full_band_evaluated,
        "train_band_total_counts": {"malicious": len(band_mal_items), "benign": len(band_ben_indices)},
        "evaluated_counts": {"malicious": len(selected_mal), "benign": len(band_ben_indices)},
        "prompt_path": prompt_path.as_posix(),
        "prompt_sha256": analyst.prompt_sha256,
        "prompt_literal_audit": literal_audit,
        "schema_sha256": analyst.schema_sha256,
        "model": analyst.model,
        "temperature": analyst.temperature,
        "max_output_tokens": analyst.max_output_tokens,
        "api_attempts": batch_res.attempts,
        "api_calls": api_calls,
        "cache_hits": cache_hits,
        "cached_verdicts": batch_res.cached_verdicts,
        "band_metrics": band_metrics,
        "slices": slices_and_audit["slices"],
        "reasoning_audit": slices_and_audit["reasoning_audit"],
        "tier1_alone_train": tier1_summary,
        "std_l1_logreg_train_oof": {"oof_threshold": l1_th, "selected_C": best_c, **l1_summary},
        "combined_system_train": combined_summary,
        "verdicts_by_rule_combo": {k: dict(sorted(v.items())) for k, v in sorted(err_by_rule.items())},
        "verdicts": band_entries,
    }

    if freeze:
        lock_payload = write_analyst_lock(
            prompt_path=prompt_path,
            lock_path=analyst_lock_path,
            rules_lock_path=rules_lock_path,
            model=analyst.model,
            temperature=analyst.temperature,
            max_output_tokens=analyst.max_output_tokens,
            seed=seed,
        )
        output["analyst_lock"] = lock_payload
        print(
            f"Frozen analyst lock written to {analyst_lock_path}: "
            f"lock_sha256={lock_payload['lock_sha256']} | model={analyst.model}"
        )

    atomic_write_json(out_json, output)
    return output


def main() -> None:
    args = parse_args()
    env_file = Path(".env")
    if env_file.exists():
        load_dotenv(env_file)

    try:
        output = run_train_tuning(
            train_path=args.train_path,
            rules_path=args.rules_path,
            rules_lock_path=args.rules_lock_path,
            prompt_path=args.prompt_path,
            analyst_lock_path=args.analyst_lock_path,
            cache_path=args.cache_path,
            out_json=args.out_json,
            iteration=args.iteration,
            mal_sample=args.mal_sample,
            min_interval=args.min_interval,
            max_api_calls=args.max_api_calls,
            model=args.model,
            seed=args.seed,
            freeze=args.freeze,
        )
    except DailyQuotaInterrupted as exc:
        print(exc.format_message(), flush=True)
        sys.exit(EX_TEMPFAIL_EXIT_CODE)
    except AttemptCapExceededError as exc:
        print(str(exc), flush=True)
        sys.exit(EX_TEMPFAIL_EXIT_CODE)

    band_metrics = output["band_metrics"]
    combined_summary = output["combined_system_train"]
    print(f"\n=== TRAIN BAND METRICS (iter={args.iteration}, model={output['model']}) ===")
    print(
        f"Run summary: attempts={output['api_attempts']} vs cached_verdicts={output['cached_verdicts']} "
        f"(cache_hits={output['cache_hits']}, new_api_calls={output['api_calls']})"
    )
    print(f"Band counts: {band_metrics['counts']}")
    print(f"Malicious precision : {band_metrics['malicious_class']['precision']['formatted']}")
    print(f"Malicious recall    : {band_metrics['malicious_class']['recall']['formatted']} | cluster_boot={band_metrics['malicious_class']['recall']['cluster_bootstrap_ci_95']}")
    print(f"Benign precision    : {band_metrics['benign_class']['precision']['formatted']}")
    print(f"Benign recall       : {band_metrics['benign_class']['recall']['formatted']}")
    print(f"Benign FPR          : {band_metrics['benign_class']['fpr']['formatted']} | cluster_boot={band_metrics['benign_class']['fpr']['cluster_bootstrap_ci_95']}")
    print(f"Uncertain overall   : {band_metrics['uncertain_share']['overall']['formatted']} | cluster_boot={band_metrics['uncertain_share']['overall']['cluster_bootstrap_ci_95']}")
    print(f"Uncertain malicious : {band_metrics['uncertain_share']['malicious']['formatted']} | cluster_boot={band_metrics['uncertain_share']['malicious']['cluster_bootstrap_ci_95']}")
    print(f"Uncertain benign    : {band_metrics['uncertain_share']['benign']['formatted']} | cluster_boot={band_metrics['uncertain_share']['benign']['cluster_bootstrap_ci_95']}")
    if combined_summary is not None:
        cb = combined_summary["balanced_test"]
        print(
            f"\nCombined Train OOF -> TP={combined_summary['tier1_tp']}+{combined_summary['analyst_tp_in_band']}, "
            f"FP={combined_summary['tier1_fp']}+{combined_summary['analyst_fp_in_band']} | "
            f"R={100*cb['recall']:.2f}% {cb['recall_wilson_ci_95']}, "
            f"P={100*cb['precision']:.2f}% {cb['precision_wilson_ci_95']}, "
            f"FPR={100*cb['fpr']:.2f}% {cb['fpr_wilson_ci_95']}"
        )


if __name__ == "__main__":
    main()
