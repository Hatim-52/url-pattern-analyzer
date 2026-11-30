"""Phase 5 rule weight fitting, grouped CV evaluation, threshold calibration, and baseline comparison.

Strictly train-only: never loads or inspects ``test.jsonl`` or ``test_benign_pool.jsonl``.
Uses the exact joint (registered_domain, non-root path_template, non-IP host_shape)
cluster grouping across 5-fold ``StratifiedGroupKFold``.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from url_analyzer.dataset import (
    _UnionFind,
    extract_group_key,
    normalize_host_shape,
    normalize_path_template,
)
from url_analyzer.features import extract_features
from url_analyzer.rule_engine import RuleDefinition, RuleEngine, matches_rule

_WILSON_Z_95 = 1.959963984540054

# Canonical 12 measured v3 rules (single-rule weights capped <= 60; explicit conjunctions marked).
MEASURED_RULE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "ip_host_payload",
        "description": "Explicit conjunction: public IP literal AND executable/architecture payload, /bins/, or non-default port.",
        "reason": "Public IP address serving executable/architecture payload or non-standard service port",
        "features": ["ip_host", "payload_or_nondefault_port"],
        "match": "all",
        "conjunction": True,
        "status": "measured",
    },
    {
        "id": "ip_host",
        "description": "Direct public IPv4/IPv6 literal host (private/loopback/link-local excluded).",
        "reason": "Direct public IP literal host in URL authority",
        "features": ["ip_host"],
        "match": "all",
        "conjunction": False,
        "status": "measured",
    },
    {
        "id": "nondefault_port_on_hostname",
        "description": "Weak signal: non-default HTTP/HTTPS/FTP port specified on a domain hostname (non-IP).",
        "reason": "Non-standard port specified on a domain hostname",
        "features": ["nondefault_port_on_hostname"],
        "match": "all",
        "conjunction": False,
        "status": "measured",
    },
    {
        "id": "brand_mismatch",
        "description": "Target brand token in subdomain or path while registered domain differs from brand.",
        "reason": "Targeted brand keyword appears in subdomain or path of unrelated registered domain",
        "features": ["brand_in_subdomain_or_path"],
        "match": "all",
        "conjunction": False,
        "status": "measured",
    },
    {
        "id": "brand_typosquat",
        "description": "Registered domain or hyphenated piece (len >= 6) within Levenshtein distance 1-2 of target brand (len >= 6).",
        "reason": "Domain resembles a targeted brand (Levenshtein edit distance 1-2, len>=6)",
        "features": ["brand_typosquat_levenshtein"],
        "match": "all",
        "conjunction": False,
        "status": "measured",
    },
    {
        "id": "hosting_random_label",
        "description": "Random/high-entropy/low-vowel tenant label on free/cloud hosting platform.",
        "reason": "Generated or high-entropy subdomain on a free/cloud hosting platform",
        "features": ["random_label_on_hosting_platform"],
        "match": "all",
        "conjunction": False,
        "status": "measured",
    },
    {
        "id": "hosting_random_label_corroborated",
        "description": "Explicit conjunction: random hosting-platform label corroborated by brand term, 32+ hex segment, or credential lure keyword.",
        "reason": "Generated hosting-platform subdomain combined with brand, hex tracking segment, or credential lure term",
        "features": [
            "random_label_on_hosting_platform",
            "brand_in_subdomain_or_path",
            "long_hex_segment",
            "credential_lure_keyword",
        ],
        "match": "first_and_any_rest",
        "conjunction": True,
        "status": "measured",
    },
    {
        "id": "embedded_domain",
        "description": "Foreign registered domain embedded inside the URL path.",
        "reason": "Foreign registered domain embedded in URL path",
        "features": ["embedded_domain_in_path"],
        "match": "all",
        "conjunction": False,
        "status": "measured",
    },
    {
        "id": "email_in_url",
        "description": "Email address embedded inside path or query parameter (raw or percent-decoded).",
        "reason": "Email address embedded in URL path or query parameters",
        "features": ["email_in_path_or_query"],
        "match": "all",
        "conjunction": False,
        "status": "measured",
    },
    {
        "id": "base64_chunk",
        "description": "Base64-padded chunk (>=16 chars, multiple of 4 ending in = or ==) in path or query.",
        "reason": "Base64-padded payload chunk in path segment or query value",
        "features": ["base64_chunk_ending_equals"],
        "match": "all",
        "conjunction": False,
        "status": "measured",
    },
    {
        "id": "long_hex_segment",
        "description": "Contiguous 32+ character hexadecimal hash/identifier segment in path or query.",
        "reason": "Long (32+ char) hexadecimal identifier in URL path or query",
        "features": ["long_hex_segment"],
        "match": "all",
        "conjunction": False,
        "status": "measured",
    },
    {
        "id": "suspicious_tld",
        "description": "Top-level domain belonging to free/abused ccTLD or bulk low-cost gTLD category.",
        "reason": "Domain uses high-abuse free or low-cost TLD category",
        "features": ["suspicious_tld"],
        "match": "all",
        "conjunction": False,
        "status": "measured",
    },
)

# Six unmeasured / low-domain-support (<10 malicious domains or 0 benign) prior_only rules.
PRIOR_ONLY_RULE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "executable_extension",
        "description": "Path terminates in an executable, installer, archive-binary, or script extension (benign executable FPR unmeasured).",
        "reason": "Executable, installer, or script file extension in URL path (prior_only: FPR unmeasured)",
        "features": ["executable_extension"],
        "match": "all",
        "status": "prior_only",
        "default_weight": 20,
    },
    {
        "id": "double_extension",
        "description": "Filename masquerading with decoy document/media extension before final delivery extension.",
        "reason": "Double-extension masquerade (decoy document/image before executable/delivery suffix; prior_only)",
        "features": ["double_extension"],
        "match": "all",
        "status": "prior_only",
        "default_weight": 25,
    },
    {
        "id": "percent_encoded_utf8_4byte",
        "description": "Percent-encoded 4-byte UTF-8 sequence (e.g., mathematical homoglyph spoofing).",
        "reason": "4-byte UTF-8 percent-encoded character spoofing in URL (prior_only)",
        "features": ["percent_encoded_utf8_4byte"],
        "match": "all",
        "status": "prior_only",
        "default_weight": 20,
    },
    {
        "id": "percent_in_host",
        "description": "Percent encoding appearing inside host/authority portion of URL.",
        "reason": "Percent-encoded bytes inside URL hostname authority (prior_only)",
        "features": ["percent_in_host"],
        "match": "all",
        "status": "prior_only",
        "default_weight": 25,
    },
    {
        "id": "punycode_or_homoglyph",
        "description": "Punycode (xn--) domain label or non-ASCII characters in host/path.",
        "reason": "Punycode (xn--) or non-ASCII homoglyph characters in URL (prior_only)",
        "features": ["punycode_or_homoglyph"],
        "match": "all",
        "status": "prior_only",
        "default_weight": 20,
    },
    {
        "id": "at_or_double_slash_trick",
        "description": "Authority '@' userinfo spoofing or unexpected '//' trick inside path/query.",
        "reason": "Authority '@' credential spoofing or embedded '//' redirect trick (prior_only)",
        "features": ["at_or_double_slash_trick"],
        "match": "all",
        "status": "prior_only",
        "default_weight": 15,
    },
)


def load_train_only_records(path: Path) -> list[dict[str, object]]:
    """Load train.jsonl strictly refusing test or benign-pool files."""
    lowered = path.name.lower()
    if "test" in lowered or "pool" in lowered:
        raise ValueError(f"Refusing to fit rules on non-train file: {path}")
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def assign_joint_cluster_ids(records: Sequence[Mapping[str, object]]) -> np.ndarray:
    """Assign joint (registered_domain, non-root path_template, non-IP host_shape) cluster IDs."""
    uf = _UnionFind(len(records))
    key_owners: dict[str, int] = {}

    for idx, rec in enumerate(records):
        url = str(rec["url"])
        reg_domain = str(rec.get("registered_domain") or extract_group_key(url))
        keys: list[str] = []
        if reg_domain:
            keys.append(f"dom:{reg_domain}")
        tpl = str(rec.get("path_template") or normalize_path_template(url))
        if tpl and tpl != "/":
            keys.append(f"tpl:{tpl}")
        hshape = str(rec.get("host_shape") or normalize_host_shape(url))
        if hshape and not hshape.startswith("__ip__:"):
            keys.append(f"shp:{hshape}")

        for k in keys:
            prev = key_owners.get(k)
            if prev is None:
                key_owners[k] = idx
            else:
                uf.union(prev, idx)

    roots: dict[int, int] = {}
    out = np.zeros(len(records), dtype=int)
    for idx in range(len(records)):
        root = uf.find(idx)
        if root not in roots:
            roots[root] = len(roots)
        out[idx] = roots[root]
    return out


def build_rule_feature_matrix(
    records: Sequence[Mapping[str, object]],
    specs: Sequence[Mapping[str, Any]] = MEASURED_RULE_SPECS,
) -> tuple[np.ndarray, list[str], list[dict[str, int | float | bool]]]:
    """Extract features once per URL and evaluate binary rule indicator matrix X."""
    extracted = [extract_features(str(rec["url"])) for rec in records]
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
    mat = np.zeros((len(records), len(rule_defs)), dtype=np.float64)
    for i, feat_dict in enumerate(extracted):
        for j, rule_def in enumerate(rule_defs):
            mat[i, j] = 1.0 if matches_rule(rule_def, feat_dict) else 0.0
    return mat, [r.id for r in rule_defs], extracted


def fit_nonneg_l1_logistic(
    x_mat: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float = 0.002,
) -> tuple[float, np.ndarray]:
    """Fit exact non-negative L1-regularized logistic regression (w >= 0) via L-BFGS-B.

    Because weights are constrained to w_j >= 0, the L1 penalty ``alpha * sum(w)`` is exact
    and smooth over the non-negative orthant.
    """
    n_samples, n_features = x_mat.shape
    y_signed = 2.0 * y.astype(np.float64) - 1.0

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        bias = params[0]
        weights = params[1:]
        margin = y_signed * (bias + x_mat @ weights)
        log_loss = float(np.mean(np.logaddexp(0.0, -margin)))
        reg = float(alpha * np.sum(weights))
        neg_sig = expit(-np.clip(margin, -50.0, 50.0))
        d_margin = (-y_signed * neg_sig) / n_samples
        grad_b = float(np.sum(d_margin))
        grad_w = x_mat.T @ d_margin + alpha
        grad = np.concatenate(([grad_b], grad_w))
        return log_loss + reg, grad

    x0 = np.zeros(n_features + 1, dtype=np.float64)
    bounds = [(None, None)] + [(0.0, None)] * n_features
    res = minimize(
        _loss_and_grad,
        x0=x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 600},
    )
    bias = float(res.x[0])
    weights = np.where(res.x[1:] < 1e-6, 0.0, res.x[1:])
    return bias, weights


def wilson_ci_95(hits: int, total: int) -> tuple[float, float, float] | None:
    """Return (rate, lower_95, upper_95) using Wilson 95% CI, or None if total == 0."""
    if total <= 0:
        return None
    p = hits / total
    z2 = _WILSON_Z_95**2
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (_WILSON_Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)


def format_rate_ci(hits: int, total: int) -> str:
    ci = wilson_ci_95(hits, total)
    if ci is None:
        return "FPR unmeasured (n=0)"
    rate, lo, hi = ci
    return f"{hits}/{total} ({100.0 * rate:.2f}% [{100.0 * lo:.2f}%, {100.0 * hi:.2f}%])"


def find_threshold_at_max_fpr(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    max_fpr: float = 0.01,
) -> dict[str, Any]:
    """Find the lowest score threshold achieving benign FPR <= ``max_fpr`` without interpolation."""
    ben_scores = scores[y_true == 0]
    mal_scores = scores[y_true == 1]
    n_ben = len(ben_scores)
    n_mal = len(mal_scores)

    uniq = sorted({float(s) for s in scores})
    best: dict[str, Any] | None = None
    for thresh in uniq:
        fp = int(np.sum(ben_scores >= thresh))
        fpr = fp / max(1, n_ben)
        if fpr <= max_fpr + 1e-12:
            tp = int(np.sum(mal_scores >= thresh))
            recall = tp / max(1, n_mal)
            precision = tp / max(1, tp + fp)
            best = {
                "threshold": thresh,
                "tp": tp,
                "fp": fp,
                "mal_total": n_mal,
                "ben_total": n_ben,
                "recall": round(recall, 6),
                "precision": round(precision, 6),
                "fpr": round(fpr, 6),
            }
            break

    if best is None:
        top_thresh = max(uniq) + 1.0 if uniq else 1.0
        best = {
            "threshold": top_thresh,
            "tp": 0,
            "fp": 0,
            "mal_total": n_mal,
            "ben_total": n_ben,
            "recall": 0.0,
            "precision": 0.0,
            "fpr": 0.0,
        }
    return best


def compute_detailed_classification_metrics(
    records: Sequence[Mapping[str, object]],
    scores: np.ndarray,
    *,
    threshold: float,
    borderline_low: float = 40.0,
    borderline_high: float = 70.0,
) -> dict[str, Any]:
    """Compute overall precision/recall/FPR, per-stratum benign FPR & CI, and per-source recall & CI."""
    y_true = np.array([int(r["label"]) for r in records], dtype=int)
    flagged = scores >= threshold
    borderline = (scores >= borderline_low) & (scores < borderline_high)

    mal_mask = y_true == 1
    ben_mask = y_true == 0
    tp = int(np.sum(flagged & mal_mask))
    fp = int(np.sum(flagged & ben_mask))
    n_mal = int(np.sum(mal_mask))
    n_ben = int(np.sum(ben_mask))

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, n_mal)
    fpr = fp / max(1, n_ben)

    strata_map = {
        "benign_all": ben_mask,
        "benign_html": np.array([int(r["label"]) == 0 and str(r.get("source", "")) == "commoncrawl_cdx" for r in records]),
        "benign_platform": np.array([int(r["label"]) == 0 and str(r.get("source", "")) == "commoncrawl_cdx_platform" for r in records]),
        "benign_files": np.array([int(r["label"]) == 0 and str(r.get("source", "")) == "commoncrawl_cdx_files" for r in records]),
    }
    benign_strata: dict[str, dict[str, Any]] = {}
    for s_name, mask in strata_map.items():
        tot = int(np.sum(mask))
        hits = int(np.sum(flagged & mask))
        bd_hits = int(np.sum(borderline & mask))
        ci = wilson_ci_95(hits, tot)
        benign_strata[s_name] = {
            "fp": hits,
            "total": tot,
            "borderline_count": bd_hits,
            "formatted": format_rate_ci(hits, tot),
            "fpr": round(ci[0], 6) if ci else None,
            "ci_95_low": round(ci[1], 6) if ci else None,
            "ci_95_high": round(ci[2], 6) if ci else None,
        }

    mal_sources = sorted({str(r.get("source", "unknown")) for r in records if int(r["label"]) == 1})
    per_mal_source: dict[str, dict[str, Any]] = {}
    for src in mal_sources:
        mask = np.array([int(r["label"]) == 1 and str(r.get("source", "unknown")) == src for r in records])
        tot = int(np.sum(mask))
        hits = int(np.sum(flagged & mask))
        bd_hits = int(np.sum(borderline & mask))
        ci = wilson_ci_95(hits, tot)
        per_mal_source[src] = {
            "tp": hits,
            "total": tot,
            "borderline_count": bd_hits,
            "formatted": format_rate_ci(hits, tot),
            "recall": round(ci[0], 6) if ci else None,
            "ci_95_low": round(ci[1], 6) if ci else None,
            "ci_95_high": round(ci[2], 6) if ci else None,
        }

    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "mal_total": n_mal,
        "ben_total": n_ben,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "fpr": round(fpr, 6),
        "precision_ci_95": [round(v, 6) for v in (wilson_ci_95(tp, tp + fp) or (0.0, 0.0, 0.0))],
        "recall_ci_95": [round(v, 6) for v in (wilson_ci_95(tp, n_mal) or (0.0, 0.0, 0.0))],
        "fpr_ci_95": [round(v, 6) for v in (wilson_ci_95(fp, n_ben) or (0.0, 0.0, 0.0))],
        "borderline_mal_count": int(np.sum(borderline & mal_mask)),
        "borderline_ben_count": int(np.sum(borderline & ben_mask)),
        "benign_strata": benign_strata,
        "per_mal_source": per_mal_source,
    }


def scale_coefficients_to_points(
    weights: np.ndarray,
    x_mat: np.ndarray,
    y: np.ndarray,
    *,
    target_threshold: int = 70,
    min_positive_weight: int = 5,
) -> tuple[np.ndarray, float]:
    """Scale non-negative continuous weights to integer rule points aligning FPR<=1% near 70."""
    raw_scores = x_mat @ weights
    oof_raw = find_threshold_at_max_fpr(y, raw_scores, max_fpr=0.01)
    cutoff = float(oof_raw["threshold"])
    if cutoff <= 0.0:
        max_w = float(np.max(weights)) if len(weights) else 1.0
        scale = float(target_threshold) / max(1e-6, max_w)
    else:
        scale = float(target_threshold) / cutoff

    points = np.zeros_like(weights, dtype=int)
    for j, w in enumerate(weights):
        if w > 0.0:
            points[j] = max(min_positive_weight, int(round(w * scale)))
    return points, round(scale, 4)


def run_grouped_cv_comparison(
    records: Sequence[Mapping[str, object]],
    *,
    n_splits: int = 5,
    seed: int = 42,
    alpha_grid: tuple[float, ...] = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02),
    c_grid: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0),
) -> dict[str, Any]:
    """Run leak-free 5-fold grouped CV comparing non-negative L1, standard L1 LogReg, and Decision Tree."""
    x_mat, rule_names, extracted = build_rule_feature_matrix(records, MEASURED_RULE_SPECS)
    y = np.array([int(r["label"]) for r in records], dtype=int)
    groups = assign_joint_cluster_ids(records)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(x_mat, y, groups))

    # 1. Tune non-negative L1 alpha strictly via OOF grouped CV performance at FPR <= 1%.
    best_alpha = alpha_grid[0]
    best_alpha_tuple = (-1.0, -1.0, 0.0)
    oof_nonneg_by_alpha: dict[float, np.ndarray] = {}
    for alpha in alpha_grid:
        oof_scores = np.zeros(len(records), dtype=np.float64)
        for tr_idx, va_idx in folds:
            bias, weights = fit_nonneg_l1_logistic(x_mat[tr_idx], y[tr_idx], alpha=alpha)
            oof_scores[va_idx] = x_mat[va_idx] @ weights
        oof_nonneg_by_alpha[alpha] = oof_scores
        at_1pct = find_threshold_at_max_fpr(y, oof_scores, max_fpr=0.01)
        auc = float(roc_auc_score(y, oof_scores))
        cand_tuple = (float(at_1pct["recall"]), auc, alpha)
        if cand_tuple > best_alpha_tuple:
            best_alpha_tuple = cand_tuple
            best_alpha = alpha

    oof_nonneg_raw = oof_nonneg_by_alpha[best_alpha]
    full_bias, full_weights = fit_nonneg_l1_logistic(x_mat, y, alpha=best_alpha)

    # Compute out-of-fold integer rule scores using fold-fitted weights scaled independently per fold.
    oof_nonneg_int = np.zeros(len(records), dtype=np.float64)
    for tr_idx, va_idx in folds:
        _, f_w = fit_nonneg_l1_logistic(x_mat[tr_idx], y[tr_idx], alpha=best_alpha)
        f_pts, _ = scale_coefficients_to_points(f_w, x_mat[tr_idx], y[tr_idx], target_threshold=70)
        oof_nonneg_int[va_idx] = np.minimum(100.0, x_mat[va_idx] @ f_pts)

    # 2. Standard L1 LogisticRegression baseline (unconstrained weights) on the exact same folds.
    best_c = c_grid[0]
    best_c_tuple = (-1.0, -1.0)
    oof_l1_by_c: dict[float, np.ndarray] = {}
    for c_val in c_grid:
        oof_probs = np.zeros(len(records), dtype=np.float64)
        for tr_idx, va_idx in folds:
            clf = LogisticRegression(
                l1_ratio=1.0,
                solver="liblinear",
                C=c_val,
                random_state=seed,
                max_iter=1000,
            )
            clf.fit(x_mat[tr_idx], y[tr_idx])
            oof_probs[va_idx] = clf.predict_proba(x_mat[va_idx])[:, 1]
        oof_l1_by_c[c_val] = oof_probs
        at_1pct = find_threshold_at_max_fpr(y, oof_probs, max_fpr=0.01)
        auc = float(roc_auc_score(y, oof_probs))
        cand_tuple = (float(at_1pct["recall"]), auc)
        if cand_tuple > best_c_tuple:
            best_c_tuple = cand_tuple
            best_c = c_val

    oof_l1_std = oof_l1_by_c[best_c]
    full_l1_clf = LogisticRegression(
        l1_ratio=1.0,
        solver="liblinear",
        C=best_c,
        random_state=seed,
        max_iter=1000,
    )
    full_l1_clf.fit(x_mat, y)

    # 3. Shallow Decision Tree baseline (max_depth=3) on the exact same folds.
    oof_tree = np.zeros(len(records), dtype=np.float64)
    for tr_idx, va_idx in folds:
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=seed)
        tree.fit(x_mat[tr_idx], y[tr_idx])
        oof_tree[va_idx] = tree.predict_proba(x_mat[va_idx])[:, 1]
    full_tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=seed)
    full_tree.fit(x_mat, y)

    scaled_points, scale_factor = scale_coefficients_to_points(
        full_weights,
        x_mat,
        y,
        target_threshold=70,
    )

    return {
        "n_records": len(records),
        "n_malicious": int(np.sum(y == 1)),
        "n_benign": int(np.sum(y == 0)),
        "n_joint_clusters": int(len(set(groups.tolist()))),
        "n_folds": n_splits,
        "rule_names": rule_names,
        "selected_alpha": best_alpha,
        "selected_C": best_c,
        "nonneg_l1_bias": round(full_bias, 6),
        "nonneg_l1_weights": {name: round(float(w), 6) for name, w in zip(rule_names, full_weights)},
        "suggested_integer_points": {name: int(p) for name, p in zip(rule_names, scaled_points)},
        "scale_factor": scale_factor,
        "std_l1_weights": {
            name: round(float(w), 6) for name, w in zip(rule_names, full_l1_clf.coef_[0])
        },
        "tree_feature_importances": {
            name: round(float(imp), 6) for name, imp in zip(rule_names, full_tree.feature_importances_)
        },
        "oof_comparisons": {
            "nonneg_l1_continuous": {
                "auc": round(float(roc_auc_score(y, oof_nonneg_raw)), 6),
                **find_threshold_at_max_fpr(y, oof_nonneg_raw, max_fpr=0.01),
            },
            "nonneg_l1_integer_points": {
                "auc": round(float(roc_auc_score(y, oof_nonneg_int)), 6),
                **find_threshold_at_max_fpr(y, oof_nonneg_int, max_fpr=0.01),
            },
            "std_l1_logreg": {
                "auc": round(float(roc_auc_score(y, oof_l1_std)), 6),
                **find_threshold_at_max_fpr(y, oof_l1_std, max_fpr=0.01),
            },
            "shallow_decision_tree": {
                "auc": round(float(roc_auc_score(y, oof_tree)), 6),
                **find_threshold_at_max_fpr(y, oof_tree, max_fpr=0.01),
            },
        },
        "oof_nonneg_int_scores": oof_nonneg_int,
        "extracted_features": extracted,
    }


def evaluate_yaml_rules_oof(
    records: Sequence[Mapping[str, object]],
    rules_path: Path,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate the hand-reviewed configs/rules.yaml under 5-fold grouped CV and per-stratum breakdown.

    For the ``headline`` score (measured rules), ``flag_threshold`` is chosen strictly from
    out-of-fold benign score distribution (``FPR <= 1%``); for integer rule systems trained with
    fixed YAML weights, this also verifies how fold-level thresholds behave vs the configured
    ``flag_threshold`` and ``40-70`` borderline band.
    """
    engine = RuleEngine.from_yaml(rules_path)
    y = np.array([int(r["label"]) for r in records], dtype=int)
    groups = assign_joint_cluster_ids(records)

    headline_scores = np.zeros(len(records), dtype=np.float64)
    full_scores = np.zeros(len(records), dtype=np.float64)
    for idx, rec in enumerate(records):
        res = engine.score(str(rec["url"]))
        headline_scores[idx] = float(res["headline_score"])
        full_scores[idx] = float(res["full_score"])

    # Compute out-of-fold quantile thresholds across the 5 grouped folds so threshold choice
    # is verified strictly out-of-fold.
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_headline_flags = np.zeros(len(records), dtype=bool)
    oof_full_flags = np.zeros(len(records), dtype=bool)
    fold_thresholds_headline: list[float] = []
    fold_thresholds_full: list[float] = []

    for tr_idx, va_idx in splitter.split(headline_scores.reshape(-1, 1), y, groups):
        th_h = find_threshold_at_max_fpr(y[tr_idx], headline_scores[tr_idx], max_fpr=0.01)["threshold"]
        th_f = find_threshold_at_max_fpr(y[tr_idx], full_scores[tr_idx], max_fpr=0.01)["threshold"]
        fold_thresholds_headline.append(float(th_h))
        fold_thresholds_full.append(float(th_f))
        oof_headline_flags[va_idx] = headline_scores[va_idx] >= float(th_h)
        oof_full_flags[va_idx] = full_scores[va_idx] >= float(th_f)

    cfg = engine.config
    return {
        "configured_flag_threshold": cfg.flag_threshold,
        "configured_borderline_band": [cfg.borderline_low, cfg.borderline_high],
        "oof_fold_thresholds_headline": fold_thresholds_headline,
        "oof_fold_thresholds_full": fold_thresholds_full,
        "oof_headline_cv_at_1pct_fpr": {
            "tp": int(np.sum(oof_headline_flags & (y == 1))),
            "fp": int(np.sum(oof_headline_flags & (y == 0))),
            "recall": round(float(np.sum(oof_headline_flags & (y == 1)) / max(1, np.sum(y == 1))), 6),
            "fpr": round(float(np.sum(oof_headline_flags & (y == 0)) / max(1, np.sum(y == 0))), 6),
        },
        "oof_full_cv_at_1pct_fpr": {
            "tp": int(np.sum(oof_full_flags & (y == 1))),
            "fp": int(np.sum(oof_full_flags & (y == 0))),
            "recall": round(float(np.sum(oof_full_flags & (y == 1)) / max(1, np.sum(y == 1))), 6),
            "fpr": round(float(np.sum(oof_full_flags & (y == 0)) / max(1, np.sum(y == 0))), 6),
        },
        "headline_metrics_at_configured_threshold": compute_detailed_classification_metrics(
            records,
            headline_scores,
            threshold=float(cfg.flag_threshold),
            borderline_low=float(cfg.borderline_low),
            borderline_high=float(cfg.borderline_high),
        ),
        "full_metrics_at_configured_threshold": compute_detailed_classification_metrics(
            records,
            full_scores,
            threshold=float(cfg.flag_threshold),
            borderline_low=float(cfg.borderline_low),
            borderline_high=float(cfg.borderline_high),
        ),
    }
