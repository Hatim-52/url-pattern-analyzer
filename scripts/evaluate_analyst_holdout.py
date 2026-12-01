"""Phase 7 single-shot holdout evaluation for Tier-1 rules + frozen Tier-2 LLM analyst.

METHODOLOGY & SECURITY GUARDS:
1. Refuses to run unless ``configs/analyst.lock`` verifies (prompt_sha256, model,
   temperature, max_output_tokens, schema_sha256, rules_lock_sha256, seed, git_commit)
   AND ``configs/rules.lock`` verifies.
2. Refuses to run if ``git status --porcelain`` is non-empty or tag
   ``analyst-v1-frozen`` does not point directly at ``git rev-parse HEAD``.
3. Refuses to run if ``reports/analyst_holdout_result.json`` (or ``--out-json``)
   already exists (single-shot guard).
4. Caches every verdict by ``prompt_sha256 + model + schema_sha256 + url_sha256``,
   saves ALL borderline verdicts, and writes atomically via temp file + rename.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from url_analyzer.analyst import (
    ANALYST_MAX_OUTPUT_TOKENS,
    ANALYST_TEMPERATURE,
    AnalystBatchItem,
    AnalystCache,
    BorderlineAnalyst,
    DailyQuotaInterrupted,
    VerdictLiteral,
    compute_band_metrics,
    compute_combined_system_metrics,
    evaluate_borderline_batch,
    verify_analyst_lock,
)
from url_analyzer.defang import defang_url
from url_analyzer.evaluation import precision_at_prior_ratio, summarize_binary_classification
from url_analyzer.llm_client import AttemptCapExceededError, EX_TEMPFAIL_EXIT_CODE, GeminiClient, LLMClient
from url_analyzer.prompt_audit import assert_prompt_has_no_train_literals
from url_analyzer.rule_engine import RuleDefinition, RuleEngine, matches_rule
from url_analyzer.rule_trainer import (
    MEASURED_RULE_SPECS,
    assign_joint_cluster_ids,
    build_rule_feature_matrix,
    find_threshold_at_max_fpr,
    load_train_only_records,
    run_grouped_cv_comparison,
)


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _atomic_write_json(out_path: Path, payload: Mapping[str, object]) -> None:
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


def _verify_analyst_git_state(repo_root: Path, required_tag: str = "analyst-v1-frozen") -> str:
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
            "Refusing analyst holdout run: git working tree is not clean (git status --porcelain is non-empty)."
        )

    tag_proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", f"refs/tags/{required_tag}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if tag_proc.returncode != 0 or not tag_proc.stdout.strip():
        raise ValueError(f"Refusing analyst holdout run: git tag {required_tag!r} does not exist.")
    tag_commit = tag_proc.stdout.strip()
    if tag_commit != head_commit:
        raise ValueError(
            f"Refusing analyst holdout run: git tag {required_tag!r} ({tag_commit}) does not point at HEAD ({head_commit})."
        )
    return head_commit


def _eval_rule_matrix(records: Sequence[Mapping[str, object]]) -> np.ndarray:
    x_mat, _, _ = build_rule_feature_matrix(records, MEASURED_RULE_SPECS)
    return x_mat


def _evaluate_train_logreg_baseline(
    *,
    train_records: Sequence[Mapping[str, object]],
    test_records: Sequence[Mapping[str, object]],
    pool_records: Sequence[Mapping[str, object]],
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    cv_res = run_grouped_cv_comparison(train_records, n_splits=5, seed=seed)
    best_c = float(cv_res["selected_C"])

    x_train = _eval_rule_matrix(train_records)
    y_train = np.array([int(r["label"]) for r in train_records], dtype=int)
    groups = assign_joint_cluster_ids(train_records)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_l1 = np.zeros(len(train_records), dtype=np.float64)
    for tr_idx, va_idx in splitter.split(x_train, y_train, groups):
        clf = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=best_c, random_state=seed, max_iter=1000)
        clf.fit(x_train[tr_idx], y_train[tr_idx])
        oof_l1[va_idx] = clf.predict_proba(x_train[va_idx])[:, 1]
    threshold = float(find_threshold_at_max_fpr(y_train, oof_l1, max_fpr=0.01)["threshold"])

    full_l1 = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=best_c, random_state=seed, max_iter=1000)
    full_l1.fit(x_train, y_train)

    x_test = _eval_rule_matrix(test_records)
    x_pool = _eval_rule_matrix(pool_records)
    y_test = np.array([int(r["label"]) for r in test_records], dtype=int)
    y_pool = np.array([int(r["label"]) for r in pool_records], dtype=int)
    comb_records = [*test_records, *pool_records]
    y_comb = np.concatenate([y_test, y_pool])

    test_flags = full_l1.predict_proba(x_test)[:, 1] >= threshold
    pool_flags = full_l1.predict_proba(x_pool)[:, 1] >= threshold
    comb_flags = np.concatenate([test_flags, pool_flags])

    bal = summarize_binary_classification(test_records, y_test, test_flags, n_boot=n_boot, seed=seed)
    bal_cm = bal["confusion_matrix"]
    bal["precision_at_1_to_100"] = precision_at_prior_ratio(
        bal_cm["tp"], bal["mal_total"], bal_cm["fp"], bal["ben_total"]
    )
    pool = summarize_binary_classification(pool_records, y_pool, pool_flags, n_boot=n_boot, seed=seed)
    comb = summarize_binary_classification(comb_records, y_comb, comb_flags, n_boot=n_boot, seed=seed)
    comb_cm = comb["confusion_matrix"]
    comb["precision_at_1_to_100"] = precision_at_prior_ratio(
        comb_cm["tp"], comb["mal_total"], comb_cm["fp"], comb["ben_total"]
    )
    return {
        "oof_calibrated_threshold": threshold,
        "selected_C": best_c,
        "balanced_test": bal,
        "benign_pool": pool,
        "combined_holdout": comb,
    }


def run_analyst_holdout_evaluation(
    *,
    train_path: Path,
    test_path: Path,
    pool_path: Path,
    rules_path: Path,
    rules_lock_path: Path,
    prompt_path: Path,
    analyst_lock_path: Path,
    cache_path: Path,
    out_json: Path,
    llm_client: LLMClient | None = None,
    repo_root: Path | None = None,
    required_tag: str = "analyst-v1-frozen",
    n_boot: int = 2000,
    min_interval_seconds: float = 1.2,
    max_api_calls: int = 480,
) -> dict[str, Any]:
    """Run locked single-shot Phase 7 analyst holdout evaluation and save every verdict."""
    if out_json.exists():
        raise FileExistsError(
            f"Refusing to run analyst holdout evaluation: {out_json} already exists (single-shot only)."
        )
    if test_path.resolve() == train_path.resolve() or pool_path.resolve() == train_path.resolve():
        raise ValueError("Refusing holdout run when test_path or pool_path points to train_path.")

    eff_root = (
        repo_root.resolve()
        if repo_root is not None
        else (rules_path.resolve().parent.parent if rules_path.resolve().parent.name == "configs" else Path.cwd())
    )
    head_commit = _verify_analyst_git_state(eff_root, required_tag=required_tag)

    analyst_lock = verify_analyst_lock(
        prompt_path=prompt_path,
        lock_path=analyst_lock_path,
        rules_path=rules_path,
        rules_lock_path=rules_lock_path,
        model=(str(getattr(llm_client, "model", "")) if llm_client is not None else None),
        repo_root=eff_root,
        verify_git=True,
    )
    assert_prompt_has_no_train_literals(
        prompt_path=prompt_path,
        train_path=train_path,
        brands_path=eff_root / "configs" / "lists" / "brands.json",
        lure_keywords_path=eff_root / "configs" / "lists" / "credential_lure_keywords.json",
    )
    engine = RuleEngine.from_locked(
        rules_path,
        rules_lock_path,
        repo_root=eff_root,
        verify_git=False,
    )
    seed = int(analyst_lock["seed"])
    locked_model = str(analyst_lock["model"])

    if llm_client is None:
        llm_client = GeminiClient(
            model=locked_model,
            min_interval_seconds=min_interval_seconds,
            max_output_tokens=int(analyst_lock.get("max_output_tokens", ANALYST_MAX_OUTPUT_TOKENS)),
        )

    cache = AnalystCache(cache_path)
    analyst = BorderlineAnalyst(
        prompt_path=prompt_path,
        llm_client=llm_client,
        cache=cache,
        temperature=float(analyst_lock.get("temperature", ANALYST_TEMPERATURE)),
        max_output_tokens=int(analyst_lock.get("max_output_tokens", ANALYST_MAX_OUTPUT_TOKENS)),
    )

    train_records = load_train_only_records(train_path)
    test_records = _load_jsonl(test_path)
    pool_records = _load_jsonl(pool_path)

    test_t1 = [engine.score(str(r["url"])) for r in test_records]
    pool_t1 = [engine.score(str(r["url"])) for r in pool_records]
    test_scores = [int(r["headline_score"]) for r in test_t1]  # type: ignore[arg-type]
    pool_scores = [int(r["headline_score"]) for r in pool_t1]  # type: ignore[arg-type]

    bd_low = engine.config.borderline_low
    bd_high = engine.config.borderline_high
    expected_band_total = sum(1 for sc in [*test_scores, *pool_scores] if bd_low <= sc < bd_high)

    batch_items: list[AnalystBatchItem] = []
    for split_name, recs, t1_list in (
        ("balanced_test", test_records, test_t1),
        ("benign_pool", pool_records, pool_t1),
    ):
        for idx, (rec, t1) in enumerate(zip(recs, t1_list)):
            sc = int(t1["headline_score"])  # type: ignore[arg-type]
            if bd_low <= sc < bd_high:
                batch_items.append(
                    AnalystBatchItem(
                        split_name=split_name,
                        index=idx,
                        record=rec,
                        tier1_result=t1,
                    )
                )

    batch_res = evaluate_borderline_batch(
        analyst=analyst,
        items=batch_items,
        max_api_calls=max_api_calls,
        include_split=True,
    )
    all_verdict_entries = batch_res.entries
    verdict_by_test_idx: dict[int, VerdictLiteral] = {
        idx: v for (sp, idx), v in batch_res.verdicts_by_split_index.items() if sp == "balanced_test"
    }
    verdict_by_pool_idx: dict[int, VerdictLiteral] = {
        idx: v for (sp, idx), v in batch_res.verdicts_by_split_index.items() if sp == "benign_pool"
    }
    cache_hits = batch_res.cache_hits
    api_calls = batch_res.api_calls

    if len(all_verdict_entries) != expected_band_total:
        raise RuntimeError(
            f"Incomplete holdout borderline evaluation ({len(all_verdict_entries)}/{expected_band_total}); refusing to write result."
        )

    band_test_entries = [e for e in all_verdict_entries if e["split"] == "balanced_test"]
    band_all_entries = all_verdict_entries

    combined_system = compute_combined_system_metrics(
        records=test_records,
        tier1_scores=test_scores,
        verdict_by_index=verdict_by_test_idx,
        flag_threshold=engine.config.flag_threshold,
        n_boot=n_boot,
        seed=seed,
        pool_records=pool_records,
        pool_tier1_scores=pool_scores,
        pool_verdict_by_index=verdict_by_pool_idx,
    )

    # Tier-1 alone summary for clean side-by-side comparison
    y_test = np.array([int(r["label"]) for r in test_records], dtype=int)
    y_pool = np.array([int(r["label"]) for r in pool_records], dtype=int)
    t1_flags_test = np.array([sc >= engine.config.flag_threshold for sc in test_scores], dtype=bool)
    t1_flags_pool = np.array([sc >= engine.config.flag_threshold for sc in pool_scores], dtype=bool)
    t1_bal = summarize_binary_classification(test_records, y_test, t1_flags_test, n_boot=n_boot, seed=seed)
    t1_pool = summarize_binary_classification(pool_records, y_pool, t1_flags_pool, n_boot=n_boot, seed=seed)
    t1_comb = summarize_binary_classification(
        [*test_records, *pool_records],
        np.concatenate([y_test, y_pool]),
        np.concatenate([t1_flags_test, t1_flags_pool]),
        n_boot=n_boot,
        seed=seed,
    )
    t1_bal_cm = t1_bal["confusion_matrix"]
    t1_bal["precision_at_1_to_100"] = precision_at_prior_ratio(
        t1_bal_cm["tp"], t1_bal["mal_total"], t1_bal_cm["fp"], t1_bal["ben_total"]
    )
    t1_comb_cm = t1_comb["confusion_matrix"]
    t1_comb["precision_at_1_to_100"] = precision_at_prior_ratio(
        t1_comb_cm["tp"], t1_comb["mal_total"], t1_comb_cm["fp"], t1_comb["ben_total"]
    )

    logreg_baseline = _evaluate_train_logreg_baseline(
        train_records=train_records,
        test_records=test_records,
        pool_records=pool_records,
        seed=seed,
        n_boot=n_boot,
    )

    result: dict[str, Any] = {
        "evaluation_status": "confirmatory_analyst_holdout_post_v3",
        "git_head_commit": head_commit,
        "frozen_tag": required_tag,
        "analyst_lock": analyst_lock,
        "api_stats": {
            "total_band_urls": len(all_verdict_entries),
            "api_attempts": batch_res.attempts,
            "api_calls": api_calls,
            "cache_hits": cache_hits,
            "cached_verdicts": batch_res.cached_verdicts,
        },
        "band_metrics_all_holdout": compute_band_metrics(band_all_entries),
        "band_metrics_balanced_test": compute_band_metrics(band_test_entries),
        "combined_system": combined_system,
        "tier1_alone_v3": {
            "balanced_test": t1_bal,
            "benign_pool": t1_pool,
            "combined_holdout": t1_comb,
        },
        "std_l1_logreg_baseline": logreg_baseline,
        "verdicts": all_verdict_entries,
    }

    _atomic_write_json(out_json, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-shot Phase 7 holdout evaluation for frozen Tier-1 rules + Tier-2 LLM analyst.",
    )
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--test-path", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--pool-path", type=Path, default=Path("data/processed/test_benign_pool.jsonl"))
    parser.add_argument("--rules-path", type=Path, default=Path("configs/rules.yaml"))
    parser.add_argument("--rules-lock-path", type=Path, default=Path("configs/rules.lock"))
    parser.add_argument("--prompt-path", type=Path, default=Path("prompts/borderline_analyst.md"))
    parser.add_argument("--analyst-lock-path", type=Path, default=Path("configs/analyst.lock"))
    parser.add_argument("--cache-path", type=Path, default=Path("data/processed/analyst_cache.jsonl"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/analyst_holdout_result.json"))
    parser.add_argument("--required-tag", type=str, default="analyst-v1-frozen")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--min-interval", type=float, default=1.2)
    parser.add_argument("--max-api-calls", type=int, default=480)
    return parser.parse_args()


def main() -> None:
    env_file = Path(".env")
    if env_file.exists():
        load_dotenv(env_file)
    args = parse_args()
    try:
        res = run_analyst_holdout_evaluation(
            train_path=args.train_path,
            test_path=args.test_path,
            pool_path=args.pool_path,
            rules_path=args.rules_path,
            rules_lock_path=args.rules_lock_path,
            prompt_path=args.prompt_path,
            analyst_lock_path=args.analyst_lock_path,
            cache_path=args.cache_path,
            out_json=args.out_json,
            required_tag=args.required_tag,
            n_boot=args.n_boot,
            min_interval_seconds=args.min_interval,
            max_api_calls=args.max_api_calls,
        )
    except DailyQuotaInterrupted as exc:
        print(exc.format_message(), flush=True)
        sys.exit(EX_TEMPFAIL_EXIT_CODE)
    except AttemptCapExceededError as exc:
        print(str(exc), flush=True)
        sys.exit(EX_TEMPFAIL_EXIT_CODE)
    except (FileExistsError, ValueError) as exc:
        print(f"Analyst holdout evaluation refused: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)

    comb_all = res["combined_system"]["combined_holdout"]
    bm = res["band_metrics_all_holdout"]
    api_st = res["api_stats"]
    print(f"=== PHASE 7 ANALYST HOLDOUT RESULT (head={res['git_head_commit']}) ===")
    print(
        f"Run summary: attempts={api_st['api_attempts']} vs cached_verdicts={api_st['cached_verdicts']} "
        f"(cache_hits={api_st['cache_hits']}, new_api_calls={api_st['api_calls']})"
    )
    print(
        f"Band ({bm['band_malicious_total']}/{bm['band_benign_total']}): "
        f"Mal P={bm['malicious_class']['precision']['formatted']} | "
        f"Mal R={bm['malicious_class']['recall']['formatted']} | "
        f"Uncertain={bm['uncertain_share']['overall']['formatted']}"
    )
    print(
        f"Combined (405/2855): R={100*comb_all['recall']:.2f}%, "
        f"P={100*comb_all['precision']:.2f}%, FPR={100*comb_all['fpr']:.2f}%"
    )
    print(f"Saved report to {args.out_json}")


if __name__ == "__main__":
    main()
