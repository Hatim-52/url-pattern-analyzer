"""Shared evaluation metrics, CIs, ablations, attribution, and breakdown utilities.

Used by both train OOF diagnostics (Phase 5) and single-shot holdout evaluation (Phase 6).
All URLs emitted in diagnostic summaries are sanitized with ``defang_url``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from url_analyzer.dataset import extract_group_key, normalize_path_template
from url_analyzer.defang import defang_url
from url_analyzer.features import extract_features
from url_analyzer.rule_engine import RuleEngine
from url_analyzer.rule_trainer import assign_joint_cluster_ids, find_threshold_at_max_fpr, wilson_ci_95


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0.0 else 0.0


def _compute_binary_metrics_tuple(tp: int, fp: int, mal_total: int, ben_total: int) -> dict[str, float]:
    precision = _safe_div(float(tp), float(tp + fp))
    recall = _safe_div(float(tp), float(mal_total))
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    fpr = _safe_div(float(fp), float(ben_total))
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
    }


def _record_domain_key(rec: Mapping[str, object]) -> str:
    reg = str(rec.get("registered_domain") or "").strip()
    if reg:
        return defang_url(reg)
    return defang_url(extract_group_key(str(rec["url"])))


def _record_path_template(rec: Mapping[str, object]) -> str:
    tpl = str(rec.get("path_template") or "").strip()
    return tpl if tpl else normalize_path_template(str(rec["url"]))


def _format_rate_dict(hits: int, total: int, borderline: int | None = None) -> dict[str, Any]:
    ci = wilson_ci_95(hits, total)
    if ci is None:
        out: dict[str, Any] = {
            "hits": hits,
            "total": total,
            "rate": None,
            "wilson_ci_95": None,
            "formatted": "unmeasured (n=0)",
        }
    elif hits == 0:
        r3_upper = min(1.0, 3.0 / total)
        out = {
            "hits": 0,
            "total": total,
            "zero_events": True,
            "rate": 0.0,
            "wilson_ci_95": [0.0, round(ci[2], 6)],
            "wilson_upper_bound_95": round(ci[2], 6),
            "rule_of_three_upper_95": round(r3_upper, 6),
            "formatted": (
                f"0/{total} (0.00%; Wilson<={100.0 * ci[2]:.2f}%, rule-of-3<={100.0 * r3_upper:.2f}%)"
            ),
        }
    else:
        out = {
            "hits": hits,
            "total": total,
            "zero_events": False,
            "rate": round(ci[0], 6),
            "wilson_ci_95": [round(ci[1], 6), round(ci[2], 6)],
            "formatted": f"{hits}/{total} ({100.0 * ci[0]:.2f}% [{100.0 * ci[1]:.2f}%, {100.0 * ci[2]:.2f}%])",
        }
    if borderline is not None:
        out["borderline_count"] = borderline
    return out


def cluster_bootstrap_metrics(
    records: Sequence[Mapping[str, object]],
    y_true: np.ndarray,
    pred_flags: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 95% cluster-bootstrap CIs by resampling registered domains with replacement.

    Drops any bootstrap interval whose event count is 0 (degenerate zero-width interval);
    callers report Wilson upper bound and rule-of-three instead for zero-event strata.
    """
    mal_clusters_map: dict[str, list[int]] = {}
    ben_clusters_map: dict[str, list[int]] = {}
    for idx, (rec, yi) in enumerate(zip(records, y_true)):
        dom = _record_domain_key(rec)
        if int(yi) == 1:
            mal_clusters_map.setdefault(dom, []).append(idx)
        else:
            ben_clusters_map.setdefault(dom, []).append(idx)

    mal_hits = np.array([int(np.sum(pred_flags[idxs])) for idxs in mal_clusters_map.values()], dtype=int)
    mal_sizes = np.array([len(idxs) for idxs in mal_clusters_map.values()], dtype=int)
    ben_hits = np.array([int(np.sum(pred_flags[idxs])) for idxs in ben_clusters_map.values()], dtype=int)
    ben_sizes = np.array([len(idxs) for idxs in ben_clusters_map.values()], dtype=int)

    n_mal_dom = len(mal_hits)
    n_ben_dom = len(ben_hits)
    total_mal_events = int(np.sum(mal_hits)) if n_mal_dom > 0 else 0
    total_ben_events = int(np.sum(ben_hits)) if n_ben_dom > 0 else 0

    out: dict[str, Any] = {
        "n_boot": n_boot,
        "seed": seed,
        "n_mal_domains": n_mal_dom,
        "n_ben_domains": n_ben_dom,
        "fpr_ci_95": None,
    }
    if total_ben_events == 0:
        out["fpr_dropped_reason"] = "zero_events (degenerate bootstrap interval omitted)"
    if n_mal_dom > 0:
        out["recall_ci_95"] = None
        out["precision_ci_95"] = None
        out["f1_ci_95"] = None
        if total_mal_events == 0:
            out["mal_dropped_reason"] = "zero_events (degenerate bootstrap interval omitted)"
        elif total_ben_events == 0:
            out["precision_dropped_reason"] = "zero_fp_events (degenerate [1.0, 1.0] bootstrap interval omitted)"

    if (total_ben_events == 0) and (total_mal_events == 0):
        return out

    rng = np.random.default_rng(seed)
    fpr_draws = np.zeros(n_boot, dtype=np.float64)
    recall_draws = np.zeros(n_boot, dtype=np.float64)
    prec_draws = np.zeros(n_boot, dtype=np.float64)
    f1_draws = np.zeros(n_boot, dtype=np.float64)

    for b in range(n_boot):
        if n_ben_dom > 0 and total_ben_events > 0:
            ben_idx = rng.integers(0, n_ben_dom, size=n_ben_dom)
            fp_b = int(np.sum(ben_hits[ben_idx]))
            ben_b = int(np.sum(ben_sizes[ben_idx]))
            fpr_b = _safe_div(float(fp_b), float(ben_b))
        else:
            fp_b = 0
            fpr_b = 0.0

        fpr_draws[b] = fpr_b

        if n_mal_dom > 0 and total_mal_events > 0:
            mal_idx = rng.integers(0, n_mal_dom, size=n_mal_dom)
            tp_b = int(np.sum(mal_hits[mal_idx]))
            mal_b = int(np.sum(mal_sizes[mal_idx]))
            rec_b = _safe_div(float(tp_b), float(mal_b))
            prec_b = _safe_div(float(tp_b), float(tp_b + fp_b))
            f1_b = _safe_div(2.0 * prec_b * rec_b, prec_b + rec_b)
        else:
            rec_b = 0.0
            prec_b = 0.0
            f1_b = 0.0

        recall_draws[b] = rec_b
        prec_draws[b] = prec_b
        f1_draws[b] = f1_b

    def _ci_bounds(arr: np.ndarray) -> list[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    if n_ben_dom > 0 and total_ben_events > 0:
        out["fpr_ci_95"] = _ci_bounds(fpr_draws)
    if n_mal_dom > 0 and total_mal_events > 0:
        out["recall_ci_95"] = _ci_bounds(recall_draws)
        out["f1_ci_95"] = _ci_bounds(f1_draws)
        if total_ben_events > 0:
            out["precision_ci_95"] = _ci_bounds(prec_draws)
    return out


def precision_at_prior_ratio(
    tp: int,
    mal_total: int,
    fp: int,
    ben_total: int,
    *,
    ratio: float = 100.0,
) -> dict[str, Any]:
    """Compute Bayes precision at 1:``ratio`` mal:ben prevalence from Recall and FPR + Wilson/R3 bounds."""
    tpr_ci = wilson_ci_95(tp, mal_total) or (0.0, 0.0, 0.0)
    fpr_ci = wilson_ci_95(fp, ben_total) or (0.0, 0.0, 0.0)
    tpr, tpr_lo, tpr_hi = tpr_ci
    fpr, fpr_lo, fpr_hi = fpr_ci

    point = _safe_div(tpr, tpr + ratio * fpr)
    lower_bound = _safe_div(tpr_lo, tpr_lo + ratio * fpr_hi)
    if fpr_lo <= 0.0 and tpr_hi > 0.0:
        upper_bound = 1.0
    else:
        upper_bound = _safe_div(tpr_hi, tpr_hi + ratio * fpr_lo)

    out: dict[str, Any] = {
        "ratio": f"1:{int(ratio)}",
        "formula": "TPR / (TPR + ratio * FPR)",
        "recall": round(tpr, 6),
        "recall_wilson_ci_95": [round(tpr_lo, 6), round(tpr_hi, 6)],
        "fpr": round(fpr, 6),
        "fpr_wilson_ci_95": [round(fpr_lo, 6), round(fpr_hi, 6)],
        "precision": round(point, 6),
        "wilson_lower_bound": round(lower_bound, 6),
        "wilson_upper_bound": round(upper_bound, 6),
    }
    if fp == 0 and ben_total > 0:
        r3_fpr_hi = min(1.0, 3.0 / ben_total)
        out["fpr_wilson_upper_bound_95"] = round(fpr_hi, 6)
        out["fpr_rule_of_three_upper_95"] = round(r3_fpr_hi, 6)
        out["rule_of_three_lower_bound"] = round(_safe_div(tpr_lo, tpr_lo + ratio * r3_fpr_hi), 6)
    return out


def summarize_binary_classification(
    records: Sequence[Mapping[str, object]],
    y_true: np.ndarray,
    pred_flags: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute precision, recall, F1, FPR, confusion matrix, Wilson/rule-of-3 CIs, and cluster-bootstrap CIs."""
    mal_mask = y_true == 1
    ben_mask = y_true == 0
    tp = int(np.sum(pred_flags & mal_mask))
    fp = int(np.sum(pred_flags & ben_mask))
    fn = int(np.sum((~pred_flags) & mal_mask))
    tn = int(np.sum((~pred_flags) & ben_mask))
    mal_total = int(np.sum(mal_mask))
    ben_total = int(np.sum(ben_mask))

    pts = _compute_binary_metrics_tuple(tp, fp, mal_total, ben_total)
    prec_w = wilson_ci_95(tp, tp + fp) or (0.0, 0.0, 0.0)
    rec_w = wilson_ci_95(tp, mal_total) or (0.0, 0.0, 0.0)
    fpr_w = wilson_ci_95(fp, ben_total) or (0.0, 0.0, 0.0)
    f1_lo_prop = _safe_div(2.0 * prec_w[1] * rec_w[1], prec_w[1] + rec_w[1])
    f1_hi_prop = _safe_div(2.0 * prec_w[2] * rec_w[2], prec_w[2] + rec_w[2])

    boot = cluster_bootstrap_metrics(records, y_true, pred_flags, n_boot=n_boot, seed=seed)

    out: dict[str, Any] = {
        "n_total": len(records),
        "mal_total": mal_total,
        "ben_total": ben_total,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "fpr": round(pts["fpr"], 6),
        "fpr_wilson_ci_95": [round(fpr_w[1], 6), round(fpr_w[2], 6)],
        "fpr_cluster_bootstrap_ci_95": boot["fpr_ci_95"],
        "cluster_bootstrap_meta": {
            "n_boot": boot["n_boot"],
            "seed": boot["seed"],
            "n_mal_domains": boot["n_mal_domains"],
            "n_ben_domains": boot["n_ben_domains"],
        },
    }
    if fp == 0 and ben_total > 0:
        out["fpr_wilson_upper_bound_95"] = round(fpr_w[2], 6)
        out["fpr_rule_of_three_upper_95"] = round(min(1.0, 3.0 / ben_total), 6)
        out["fpr_cluster_bootstrap_note"] = boot.get("fpr_dropped_reason", "dropped (zero events)")

    if mal_total > 0:
        out.update(
            {
                "precision": round(pts["precision"], 6),
                "recall": round(pts["recall"], 6),
                "f1": round(pts["f1"], 6),
                "precision_wilson_ci_95": [round(prec_w[1], 6), round(prec_w[2], 6)],
                "recall_wilson_ci_95": [round(rec_w[1], 6), round(rec_w[2], 6)],
                "f1_wilson_propagated_bounds": [round(f1_lo_prop, 6), round(f1_hi_prop, 6)],
                "precision_cluster_bootstrap_ci_95": boot["precision_ci_95"],
                "recall_cluster_bootstrap_ci_95": boot["recall_ci_95"],
                "f1_cluster_bootstrap_ci_95": boot["f1_ci_95"],
            }
        )
        if tp == 0:
            out["recall_wilson_upper_bound_95"] = round(rec_w[2], 6)
            out["recall_rule_of_three_upper_95"] = round(min(1.0, 3.0 / mal_total), 6)
            out["mal_cluster_bootstrap_note"] = boot.get("mal_dropped_reason", "dropped (zero events)")
        elif fp == 0:
            out["precision_cluster_bootstrap_note"] = boot.get(
                "precision_dropped_reason", "dropped (zero false-positive events)"
            )
    return out


def analyze_tp_rule_attribution(
    engine: RuleEngine,
    extracted_features: Sequence[Mapping[str, int | float | bool]],
    y_true: np.ndarray,
    *,
    score_mode: str = "headline",
) -> dict[str, Any]:
    """Analyze which rules fire on flagged malicious URLs and dependency on coarse host/TLD rules."""
    measured_ids = [r.id for r in engine.config.rules if r.enabled and r.status == "measured"]
    thresh = engine.config.flag_threshold
    score_key = "headline_score" if score_mode == "headline" else "full_score"
    trig_key = "headline_triggered_rules" if score_mode == "headline" else "triggered_rules"

    coarse_ip_port_ids = {"ip_host_or_nondefault_port", "ip_host", "nondefault_port_on_hostname"}
    coarse_all_ids = {"suspicious_tld", *coarse_ip_port_ids}

    tp_rule_counts: Counter[str] = Counter()
    tp_total = 0
    susp_tld_only = 0
    ip_port_only = 0
    both_coarse_only = 0
    coarse_union_alone = 0

    for feats, yi in zip(extracted_features, y_true):
        if int(yi) != 1:
            continue
        res = engine.score_features(feats)
        if int(res[score_key]) < thresh:  # type: ignore[arg-type]
            continue
        tp_total += 1
        fired = {str(item["id"]) for item in res[trig_key]}  # type: ignore[attr-defined]
        for rid in fired:
            tp_rule_counts[rid] += 1
        if fired <= coarse_all_ids and fired:
            coarse_union_alone += 1
            if fired == {"suspicious_tld"}:
                susp_tld_only += 1
            elif fired <= coarse_ip_port_ids:
                ip_port_only += 1
            else:
                both_coarse_only += 1

    rule_ids_to_report = list(measured_ids)
    if score_mode != "headline":
        rule_ids_to_report.extend(
            r.id for r in engine.config.rules if r.enabled and r.status == "prior_only"
        )

    per_rule: dict[str, dict[str, Any]] = {}
    for rid in rule_ids_to_report:
        cnt = tp_rule_counts[rid]
        per_rule[rid] = {
            "tp_hits": cnt,
            "tp_total": tp_total,
            "tp_share": round(_safe_div(float(cnt), float(tp_total)), 6),
        }

    return {
        "score_mode": score_mode,
        "flag_threshold": thresh,
        "tp_total": tp_total,
        "per_rule_tp_share": per_rule,
        "coarse_only_detections": {
            "total": coarse_union_alone,
            "tp_total": tp_total,
            "share": round(_safe_div(float(coarse_union_alone), float(tp_total)), 6),
            "suspicious_tld_only": susp_tld_only,
            "suspicious_tld_only_share": round(_safe_div(float(susp_tld_only), float(tp_total)), 6),
            "ip_host_or_nondefault_port_only": ip_port_only,
            "ip_host_or_nondefault_port_only_share": round(_safe_div(float(ip_port_only), float(tp_total)), 6),
            "both_together_only": both_coarse_only,
        },
    }


def leave_one_rule_out_ablation(
    engine: RuleEngine,
    y_true: np.ndarray,
    extracted_features: Sequence[Mapping[str, int | float | bool]],
    *,
    pool_features: Sequence[Mapping[str, int | float | bool]] | None = None,
    score_mode: str = "headline",
) -> dict[str, Any]:
    """Evaluate recall and FPR at configured flag_threshold with and without each measured rule."""
    thresh = engine.config.flag_threshold
    score_key = "headline_score" if score_mode == "headline" else "full_score"
    measured_rules = [r for r in engine.config.rules if r.enabled and r.status == "measured"]

    def _eval_engine(eng: RuleEngine) -> dict[str, Any]:
        scores = np.array([int(eng.score_features(f)[score_key]) for f in extracted_features], dtype=int)  # type: ignore[arg-type]
        flags = scores >= thresh
        mal_mask = y_true == 1
        ben_mask = y_true == 0
        tp = int(np.sum(flags & mal_mask))
        fp = int(np.sum(flags & ben_mask))
        mal_tot = int(np.sum(mal_mask))
        ben_tot = int(np.sum(ben_mask))
        rec = _safe_div(float(tp), float(mal_tot))
        fpr = _safe_div(float(fp), float(ben_tot))
        res: dict[str, Any] = {
            "tp": tp,
            "mal_total": mal_tot,
            "recall": round(rec, 6),
            "fp": fp,
            "ben_total": ben_tot,
            "fpr": round(fpr, 6),
        }
        if pool_features is not None:
            pool_scores = np.array([int(eng.score_features(f)[score_key]) for f in pool_features], dtype=int)  # type: ignore[arg-type]
            pool_fp = int(np.sum(pool_scores >= thresh))
            pool_tot = len(pool_features)
            pool_fpr = _safe_div(float(pool_fp), float(pool_tot))
            comb_fp = fp + pool_fp
            comb_tot = ben_tot + pool_tot
            comb_fpr = _safe_div(float(comb_fp), float(comb_tot))
            res.update(
                {
                    "pool_fp": pool_fp,
                    "pool_total": pool_tot,
                    "pool_fpr": round(pool_fpr, 6),
                    "combined_benign_fp": comb_fp,
                    "combined_benign_total": comb_tot,
                    "combined_benign_fpr": round(comb_fpr, 6),
                }
            )
        return res

    baseline = _eval_engine(engine)
    rows: list[dict[str, Any]] = []
    for target_rule in measured_rules:
        abl_cfg = engine.config.model_copy(
            update={
                "rules": [
                    (r.model_copy(update={"enabled": False}) if r.id == target_rule.id else r)
                    for r in engine.config.rules
                ]
            }
        )
        without = _eval_engine(RuleEngine(abl_cfg))
        row: dict[str, Any] = {
            "rule_id": target_rule.id,
            "weight": target_rule.weight,
            "tp_without": without["tp"],
            "recall_without": without["recall"],
            "recall_delta": round(without["recall"] - baseline["recall"], 6),
            "fp_without": without["fp"],
            "fpr_without": without["fpr"],
            "fpr_delta": round(without["fpr"] - baseline["fpr"], 6),
        }
        if pool_features is not None:
            row["pool_fp_without"] = without["pool_fp"]
            row["pool_fpr_without"] = without["pool_fpr"]
            row["pool_fpr_delta"] = round(without["pool_fpr"] - baseline["pool_fpr"], 6)
            row["combined_benign_fpr_without"] = without["combined_benign_fpr"]
            row["combined_benign_fpr_delta"] = round(
                without["combined_benign_fpr"] - baseline["combined_benign_fpr"],
                6,
            )
        rows.append(row)

    return {
        "flag_threshold": thresh,
        "score_mode": score_mode,
        "baseline": baseline,
        "without_rule": rows,
    }


def list_benign_false_positives(
    records: Sequence[Mapping[str, object]],
    engine: RuleEngine,
    extracted_features: Sequence[Mapping[str, int | float | bool]],
    *,
    score_mode: str = "headline",
) -> dict[str, Any]:
    """List flagged benign URLs (defanged) with their distinct registered domains."""
    thresh = engine.config.flag_threshold
    score_key = "headline_score" if score_mode == "headline" else "full_score"
    trig_key = "headline_triggered_rules" if score_mode == "headline" else "triggered_rules"

    fps: list[dict[str, Any]] = []
    domains: set[str] = set()
    for rec, feats in zip(records, extracted_features):
        if int(rec["label"]) != 0:
            continue
        res = engine.score_features(feats, url=str(rec["url"]))
        sc = int(res[score_key])  # type: ignore[arg-type]
        if sc >= thresh:
            dom = _record_domain_key(rec)
            domains.add(dom)
            fps.append(
                {
                    "url": defang_url(str(rec["url"])),
                    "registered_domain": dom,
                    "source": str(rec.get("source", "")),
                    "score": sc,
                    "full_score": int(res["full_score"]),  # type: ignore[arg-type]
                    "triggered_rules": [str(item["id"]) for item in res[trig_key]],  # type: ignore[attr-defined]
                }
            )

    return {
        "count": len(fps),
        "distinct_registered_domains_count": len(domains),
        "distinct_registered_domains": sorted(domains),
        "items": fps,
    }


def compute_slice_breakdowns(
    test_records: Sequence[Mapping[str, object]],
    test_scores: np.ndarray,
    *,
    flag_threshold: int,
    borderline_low: int = 40,
    borderline_high: int = 70,
    pool_records: Sequence[Mapping[str, object]] | None = None,
    pool_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute source, stratum, root/non-root, borderline, and campaign-exclusion breakdowns."""
    y_test = np.array([int(r["label"]) for r in test_records], dtype=int)
    flagged_test = test_scores >= flag_threshold
    bd_test = (test_scores >= borderline_low) & (test_scores < borderline_high)

    # 1. Per malicious source
    mal_sources = sorted({str(r.get("source", "unknown")) for r in test_records if int(r["label"]) == 1})
    per_mal_source: dict[str, Any] = {}
    for src in mal_sources:
        mask = (y_test == 1) & np.array([str(r.get("source", "unknown")) == src for r in test_records])
        per_mal_source[src] = _format_rate_dict(
            int(np.sum(flagged_test & mask)),
            int(np.sum(mask)),
            borderline=int(np.sum(bd_test & mask)),
        )

    # 2. Per benign stratum (balanced test, optional pool, and combined holdout benign)
    def _benign_strata_for(
        recs: Sequence[Mapping[str, object]],
        scores: np.ndarray,
    ) -> dict[str, Any]:
        y_sub = np.array([int(r["label"]) for r in recs], dtype=int)
        flg = scores >= flag_threshold
        bd = (scores >= borderline_low) & (scores < borderline_high)
        strata_defs = {
            "benign_all": y_sub == 0,
            "benign_html": (y_sub == 0) & np.array([str(r.get("source", "")) == "commoncrawl_cdx" for r in recs]),
            "benign_platform": (y_sub == 0) & np.array([str(r.get("source", "")) == "commoncrawl_cdx_platform" for r in recs]),
            "benign_files": (y_sub == 0) & np.array([str(r.get("source", "")) == "commoncrawl_cdx_files" for r in recs]),
        }
        return {
            name: _format_rate_dict(int(np.sum(flg & m)), int(np.sum(m)), borderline=int(np.sum(bd & m)))
            for name, m in strata_defs.items()
        }

    benign_strata_test = _benign_strata_for(test_records, test_scores)
    out: dict[str, Any] = {
        "per_mal_source": per_mal_source,
        "benign_strata_test": benign_strata_test,
    }
    if pool_records is not None and pool_scores is not None:
        out["benign_strata_pool"] = _benign_strata_for(pool_records, pool_scores)
        all_recs = [*test_records, *pool_records]
        all_scores = np.concatenate([test_scores, pool_scores])
        out["benign_strata_combined"] = _benign_strata_for(all_recs, all_scores)

    # 3. Root vs non-root URLs
    is_root_test = np.array([_record_path_template(r) == "/" for r in test_records], dtype=bool)
    root_breakdown: dict[str, Any] = {
        "malicious_root": _format_rate_dict(
            int(np.sum(flagged_test & (y_test == 1) & is_root_test)),
            int(np.sum((y_test == 1) & is_root_test)),
            borderline=int(np.sum(bd_test & (y_test == 1) & is_root_test)),
        ),
        "malicious_non_root": _format_rate_dict(
            int(np.sum(flagged_test & (y_test == 1) & (~is_root_test))),
            int(np.sum((y_test == 1) & (~is_root_test))),
            borderline=int(np.sum(bd_test & (y_test == 1) & (~is_root_test))),
        ),
        "benign_test_root": _format_rate_dict(
            int(np.sum(flagged_test & (y_test == 0) & is_root_test)),
            int(np.sum((y_test == 0) & is_root_test)),
            borderline=int(np.sum(bd_test & (y_test == 0) & is_root_test)),
        ),
        "benign_test_non_root": _format_rate_dict(
            int(np.sum(flagged_test & (y_test == 0) & (~is_root_test))),
            int(np.sum((y_test == 0) & (~is_root_test))),
            borderline=int(np.sum(bd_test & (y_test == 0) & (~is_root_test))),
        ),
    }
    if pool_records is not None and pool_scores is not None:
        all_ben_recs = [r for r in test_records if int(r["label"]) == 0] + list(pool_records)
        all_ben_scores = np.concatenate([test_scores[y_test == 0], pool_scores])
        all_ben_flg = all_ben_scores >= flag_threshold
        all_ben_bd = (all_ben_scores >= borderline_low) & (all_ben_scores < borderline_high)
        is_root_all_ben = np.array([_record_path_template(r) == "/" for r in all_ben_recs], dtype=bool)
        root_breakdown["benign_combined_root"] = _format_rate_dict(
            int(np.sum(all_ben_flg & is_root_all_ben)),
            int(np.sum(is_root_all_ben)),
            borderline=int(np.sum(all_ben_bd & is_root_all_ben)),
        )
        root_breakdown["benign_combined_non_root"] = _format_rate_dict(
            int(np.sum(all_ben_flg & (~is_root_all_ben))),
            int(np.sum(~is_root_all_ben)),
            borderline=int(np.sum(all_ben_bd & (~is_root_all_ben))),
        )
    out["root_vs_non_root"] = root_breakdown

    # 4. Recall with top campaigns excluded (joint clusters + non-root templates)
    mal_indices = [i for i, yi in enumerate(y_test) if yi == 1]
    mal_recs = [test_records[i] for i in mal_indices]
    mal_flg = flagged_test[mal_indices]
    mal_bd = bd_test[mal_indices]
    joint_cids = assign_joint_cluster_ids(mal_recs)
    cid_counts = Counter(joint_cids.tolist())
    ranked_cids = [cid for cid, _ in sorted(cid_counts.items(), key=lambda kv: (-kv[1], kv[0]))]

    def _recall_excluding_cids(exclude_set: set[int]) -> dict[str, Any]:
        keep = np.array([int(cid) not in exclude_set for cid in joint_cids], dtype=bool)
        res = _format_rate_dict(
            int(np.sum(mal_flg & keep)),
            int(np.sum(keep)),
            borderline=int(np.sum(mal_bd & keep)),
        )
        res["excluded_urls"] = int(np.sum(~keep))
        res["excluded_clusters"] = len(exclude_set)
        return res

    nonroot_tpls = [_record_path_template(r) for r in mal_recs if _record_path_template(r) != "/"]
    top_tpl_names = [tpl for tpl, _ in Counter(nonroot_tpls).most_common(5)]
    keep_no_top5_tpl = np.array([_record_path_template(r) not in set(top_tpl_names) for r in mal_recs], dtype=bool)
    tpl_excl = _format_rate_dict(
        int(np.sum(mal_flg & keep_no_top5_tpl)),
        int(np.sum(keep_no_top5_tpl)),
        borderline=int(np.sum(mal_bd & keep_no_top5_tpl)),
    )
    tpl_excl["excluded_urls"] = int(np.sum(~keep_no_top5_tpl))
    tpl_excl["excluded_templates"] = top_tpl_names

    out["campaign_exclusion_recall"] = {
        "all_malicious": _format_rate_dict(int(np.sum(mal_flg)), len(mal_recs), borderline=int(np.sum(mal_bd))),
        "excluding_top_5_joint_clusters": _recall_excluding_cids(set(ranked_cids[:5])),
        "excluding_top_10_joint_clusters": _recall_excluding_cids(set(ranked_cids[:10])),
        "excluding_all_multi_url_joint_clusters": _recall_excluding_cids(
            {cid for cid, cnt in cid_counts.items() if cnt >= 2}
        ),
        "excluding_top_5_nonroot_templates": tpl_excl,
    }

    # 5. Borderline [40, 70) counts summary for Phase 7
    bd_summary: dict[str, Any] = {
        "band": [borderline_low, borderline_high],
        "test_malicious": int(np.sum(bd_test & (y_test == 1))),
        "test_benign": int(np.sum(bd_test & (y_test == 0))),
        "test_mal_sources": {src: per_mal_source[src]["borderline_count"] for src in mal_sources},
        "test_benign_strata": {k: v["borderline_count"] for k, v in benign_strata_test.items()},
    }
    if pool_records is not None and pool_scores is not None:
        bd_pool = (pool_scores >= borderline_low) & (pool_scores < borderline_high)
        bd_summary["benign_pool"] = int(np.sum(bd_pool))
        bd_summary["benign_pool_strata"] = {
            k: v["borderline_count"] for k, v in out["benign_strata_pool"].items()
        }
        bd_summary["all_holdout_benign"] = bd_summary["test_benign"] + int(np.sum(bd_pool))
    out["borderline_counts"] = bd_summary
    return out


def recall_at_fixed_pool_fpr(
    mal_scores: np.ndarray,
    pool_scores: np.ndarray,
    *,
    max_fprs: Sequence[float] = (0.005, 0.01),
) -> dict[str, Any]:
    """Compute post-hoc recall on malicious test URLs at fixed max FPR caps on ``test_benign_pool``."""
    y_eval = np.concatenate(
        [np.ones(len(mal_scores), dtype=int), np.zeros(len(pool_scores), dtype=int)]
    )
    s_eval = np.concatenate([mal_scores.astype(np.float64), pool_scores.astype(np.float64)])
    out: dict[str, Any] = {}
    for cap in max_fprs:
        info = find_threshold_at_max_fpr(y_eval, s_eval, max_fpr=cap)
        key = f"fpr_le_{100.0 * cap:g}pct"
        rec_formatted = _format_rate_dict(int(info["tp"]), int(info["mal_total"]))
        pool_fpr_formatted = _format_rate_dict(int(info["fp"]), int(info["ben_total"]))
        out[key] = {
            "max_fpr_cap": cap,
            "threshold": info["threshold"],
            "tp": info["tp"],
            "mal_total": info["mal_total"],
            "recall": info["recall"],
            "recall_wilson_ci_95": rec_formatted["wilson_ci_95"],
            "recall_formatted": rec_formatted["formatted"],
            "pool_fp": info["fp"],
            "pool_total": info["ben_total"],
            "pool_fpr": info["fpr"],
            "pool_fpr_wilson_ci_95": pool_fpr_formatted["wilson_ci_95"],
            "pool_fpr_formatted": pool_fpr_formatted["formatted"],
        }
    return out


def collect_top_errors(
    records_with_split: Sequence[tuple[str, Mapping[str, object], Mapping[str, int | float | bool]]],
    engine: RuleEngine,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    """Collect defanged false positives, borderline benign hits, and false negatives (all if ``limit is None``)."""
    thresh = engine.config.flag_threshold
    bd_low = engine.config.borderline_low

    fps: list[tuple[tuple[int, int, str], dict[str, Any]]] = []
    bd_ben: list[tuple[tuple[int, int, str], dict[str, Any]]] = []
    fns: list[tuple[tuple[int, int, str], dict[str, Any]]] = []

    for split_name, rec, feats in records_with_split:
        yi = int(rec["label"])
        url_def = defang_url(str(rec["url"]))
        res = engine.score_features(feats, url=url_def)
        h_score = int(res["headline_score"])  # type: ignore[arg-type]
        f_score = int(res["full_score"])  # type: ignore[arg-type]
        entry = {
            "split": split_name,
            "url": url_def,
            "registered_domain": _record_domain_key(rec),
            "source": str(rec.get("source", "")),
            "headline_score": h_score,
            "full_score": f_score,
            "headline_triggered_rules": res["headline_triggered_rules"],
            "prior_triggered_rules": res["prior_triggered_rules"],
            "triggered_rules": res["triggered_rules"],
        }
        if yi == 0:
            if h_score >= thresh:
                fps.append(((-h_score, -f_score, url_def), entry))
            elif h_score >= bd_low:
                bd_ben.append(((-h_score, -f_score, url_def), entry))
        else:
            if h_score < thresh:
                fns.append(((-h_score, -f_score, url_def), entry))

    fps.sort(key=lambda pair: pair[0])
    bd_ben.sort(key=lambda pair: pair[0])
    fns.sort(key=lambda pair: pair[0])

    fp_items = [item for _, item in (fps if limit is None else fps[:limit])]
    bd_items = [item for _, item in (bd_ben if limit is None else bd_ben[:limit])]
    fn_items = [item for _, item in (fns if limit is None else fns[:limit])]
    fn_score_hist = Counter(item["headline_score"] for _, item in fns)
    return {
        "flag_threshold": thresh,
        "truncated": limit is not None,
        "limit": limit,
        "false_positives_total": len(fps),
        "false_positives": [item for _, item in fps],
        "top_false_positives": fp_items,
        "borderline_benign_total": len(bd_ben),
        "borderline_benign": [item for _, item in bd_ben],
        "top_borderline_benign": bd_items,
        "false_negatives_total": len(fns),
        "false_negatives": [item for _, item in fns],
        "top_false_negatives": fn_items,
        "false_negative_score_histogram": {str(k): fn_score_hist[k] for k in sorted(fn_score_hist, reverse=True)},
    }


def extract_features_matrix(records: Sequence[Mapping[str, object]]) -> list[dict[str, int | float | bool]]:
    """Extract lexical feature dicts for every record cleanly via extract_features."""
    return [extract_features(str(rec["url"])) for rec in records]
