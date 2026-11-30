"""Audit train.jsonl for dataset artifacts and per-source separability (train split only, no network).

Checks:
1. Numeric feature distributions & top path/query tokens (benign vs malicious).
2. Adversarial validation: LogisticRegression on char n-gram TF-IDF of path+query
   (host removed) with 5-fold StratifiedGroupKFold by registered domain.
3. Per-source adversarial AUC and top distinguishing path+query n-grams per source.
4. Per-source breakdown of scheme, IP-host rate, has-path rate, and has-query rate.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from urllib.parse import parse_qsl, urlsplit

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from url_analyzer.cdx import PLATFORM_HOSTED_DOMAINS, extract_file_extension, is_executable_extension
from url_analyzer.dataset import match_hosted_platform, normalize_path_template
from url_analyzer.defang import refang_url

_TOKEN_SPLIT_RE = re.compile(r"[/\-_.]+")


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits/char) of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def is_ip_host(hostname: str | None) -> bool:
    """Return True if hostname is an IPv4 or IPv6 literal."""
    if not hostname:
        return False
    cleaned = hostname.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        return False


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, pct))


def _cohens_d(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled_std = math.sqrt(((len(a) - 1) * var_a + (len(b) - 1) * var_b) / (len(a) + len(b) - 2))
    if pooled_std == 0.0:
        return 0.0
    return (mean(a) - mean(b)) / pooled_std


def load_train_records(path: Path) -> list[dict[str, object]]:
    """Load train JSONL records with an explicit guard against touching test splits."""
    if "test" in path.name.lower():
        raise SystemExit(f"Refusing to run artifact check on non-train file: {path}")
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def extract_audit_metrics(records: list[dict[str, object]]) -> dict[str, object]:
    """Extract per-record lexical stats strictly in memory."""
    per_class: dict[str, dict[str, list[float]]] = {
        "malicious": defaultdict(list),
        "benign": defaultdict(list),
    }
    path_tokens: dict[str, Counter[str]] = {"malicious": Counter(), "benign": Counter()}
    query_keys: dict[str, Counter[str]] = {"malicious": Counter(), "benign": Counter()}
    source_stats: dict[str, dict[str, Counter[str] | int]] = {}

    adv_texts: list[str] = []
    adv_labels: list[int] = []
    adv_groups: list[str] = []
    adv_sources: list[str] = []
    mal_templates: Counter[str] = Counter()
    ben_templates: Counter[str] = Counter()
    plat_stats: dict[str, dict[str, set[str] | int]] = {
        plat: {"ben_urls": 0, "mal_urls": 0, "ben_domains": set(), "mal_domains": set()}
        for plat in PLATFORM_HOSTED_DOMAINS
    }
    file_ext_counts: Counter[str] = Counter()
    file_exec_count = 0

    for rec in records:
        label = int(rec["label"])
        cls_name = "malicious" if label == 1 else "benign"
        source = str(rec.get("source", "unknown"))
        group = str(rec.get("registered_domain", ""))
        url = refang_url(str(rec["url"]))
        parsed = urlsplit(url)

        path = parsed.path or ""
        query = parsed.query or ""
        path_query = f"{path}?{query}" if query else path
        segments = [seg for seg in path.split("/") if seg]
        q_pairs = parse_qsl(query, keep_blank_values=True)

        per_class[cls_name]["url_length"].append(float(len(url)))
        per_class[cls_name]["path_depth"].append(float(len(segments)))
        per_class[cls_name]["path_query_entropy"].append(shannon_entropy(path_query))
        digit_ratio = sum(ch.isdigit() for ch in url) / max(1, len(url))
        per_class[cls_name]["digit_ratio"].append(digit_ratio)
        per_class[cls_name]["query_param_count"].append(float(len(q_pairs)))

        for tok in _TOKEN_SPLIT_RE.split(path.lower()):
            if tok:
                path_tokens[cls_name][tok] += 1
        for k, _ in q_pairs:
            if k:
                query_keys[cls_name][k.lower()] += 1

        if source not in source_stats:
            source_stats[source] = {
                "count": 0,
                "schemes": Counter(),
                "ip_host": 0,
                "has_path": 0,
                "has_query": 0,
                "has_upper": 0,
                "upper_char_ratio_sum": 0.0,
            }
        src_entry = source_stats[source]
        src_entry["count"] = int(src_entry["count"]) + 1
        schemes = src_entry["schemes"]
        assert isinstance(schemes, Counter)
        schemes[parsed.scheme.lower()] += 1
        if is_ip_host(parsed.hostname):
            src_entry["ip_host"] = int(src_entry["ip_host"]) + 1
        if path not in ("", "/"):
            src_entry["has_path"] = int(src_entry["has_path"]) + 1
        if query:
            src_entry["has_query"] = int(src_entry["has_query"]) + 1
        upper_chars = sum(1 for ch in url if "A" <= ch <= "Z")
        if upper_chars > 0:
            src_entry["has_upper"] = int(src_entry["has_upper"]) + 1
        src_entry["upper_char_ratio_sum"] = float(src_entry["upper_char_ratio_sum"]) + (
            upper_chars / max(1, len(url))
        )

        adv_texts.append(path_query)
        adv_labels.append(label)
        adv_groups.append(group)
        adv_sources.append(source)
        tpl = str(rec.get("path_template") or normalize_path_template(url))
        if label == 1:
            mal_templates[tpl] += 1
        else:
            ben_templates[tpl] += 1

        plat = match_hosted_platform(url)
        if plat:
            if label == 1:
                plat_stats[plat]["mal_urls"] = int(plat_stats[plat]["mal_urls"]) + 1
                cast_set = plat_stats[plat]["mal_domains"]
                assert isinstance(cast_set, set)
                cast_set.add(group)
            else:
                plat_stats[plat]["ben_urls"] = int(plat_stats[plat]["ben_urls"]) + 1
                cast_set = plat_stats[plat]["ben_domains"]
                assert isinstance(cast_set, set)
                cast_set.add(group)

        if label == 0 and source == "commoncrawl_cdx_files":
            ext = extract_file_extension(url)
            file_ext_counts[ext] += 1
            if is_executable_extension(ext):
                file_exec_count += 1

    return {
        "per_class": per_class,
        "path_tokens": path_tokens,
        "query_keys": query_keys,
        "source_stats": source_stats,
        "adv_texts": adv_texts,
        "adv_labels": adv_labels,
        "adv_groups": adv_groups,
        "adv_sources": adv_sources,
        "mal_templates": mal_templates,
        "ben_templates": ben_templates,
        "plat_stats": plat_stats,
        "file_ext_counts": file_ext_counts,
        "file_exec_count": file_exec_count,
    }


def run_adversarial_validation(
    texts: list[str],
    labels: list[int],
    groups: list[str],
    seed: int = 42,
) -> dict[str, object]:
    """5-fold CV LogisticRegression on path+query char n-grams grouped by registered domain."""
    y = np.array(labels)
    g = np.array(groups)
    n_pos_groups = len({g[i] for i in range(len(y)) if y[i] == 1})
    n_splits = min(5, max(2, n_pos_groups))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    fold_aucs: list[float] = []
    for train_idx, val_idx in splitter.split(texts, y, g):
        if len(set(y[val_idx])) < 2:
            continue
        pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=(3, 5),
                        min_df=3,
                        max_features=30000,
                        lowercase=True,
                    ),
                ),
                ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=seed)),
            ]
        )
        x_tr = [texts[i] for i in train_idx]
        x_va = [texts[i] for i in val_idx]
        pipe.fit(x_tr, y[train_idx])
        probs = pipe.predict_proba(x_va)[:, 1]
        fold_aucs.append(float(roc_auc_score(y[val_idx], probs)))

    full_pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=30000,
                    lowercase=True,
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=seed)),
        ]
    )
    full_pipe.fit(texts, y)
    vec: TfidfVectorizer = full_pipe.named_steps["tfidf"]
    clf: LogisticRegression = full_pipe.named_steps["clf"]
    feature_names = vec.get_feature_names_out()
    coefs = clf.coef_[0]
    top_mal_idx = np.argsort(coefs)[-10:][::-1]
    top_ben_idx = np.argsort(coefs)[:10]

    return {
        "fold_aucs": [round(a, 4) for a in fold_aucs],
        "mean_auc": float(np.mean(fold_aucs)) if fold_aucs else 0.0,
        "std_auc": float(np.std(fold_aucs)) if fold_aucs else 0.0,
        "top_malicious_ngrams": [(str(feature_names[i]), round(float(coefs[i]), 3)) for i in top_mal_idx],
        "top_benign_ngrams": [(str(feature_names[i]), round(float(coefs[i]), 3)) for i in top_ben_idx],
    }


def run_per_source_adversarial(
    texts: list[str],
    labels: list[int],
    groups: list[str],
    sources: list[str],
    seed: int = 42,
) -> dict[str, dict[str, object]]:
    """Run adversarial validation separately for each malicious source against all benign samples."""
    ben_indices = [i for i, lbl in enumerate(labels) if lbl == 0]
    mal_sources = sorted({sources[i] for i, lbl in enumerate(labels) if lbl == 1})

    results: dict[str, dict[str, object]] = {}
    for src in mal_sources:
        pos_indices = [i for i, (lbl, s) in enumerate(zip(labels, sources)) if lbl == 1 and s == src]
        sub_indices = pos_indices + ben_indices
        sub_texts = [texts[i] for i in sub_indices]
        sub_labels = [labels[i] for i in sub_indices]
        sub_groups = [groups[i] for i in sub_indices]
        adv = run_adversarial_validation(sub_texts, sub_labels, sub_groups, seed=seed)
        adv["mal_count"] = len(pos_indices)
        adv["ben_count"] = len(ben_indices)
        results[src] = adv
    return results


def print_report(
    data: dict[str, object],
    adv: dict[str, object],
    per_source_adv: dict[str, dict[str, object]],
    total_records: int,
) -> None:
    """Print formatted tables and explicit artifact flags."""
    per_class = data["per_class"]
    path_tokens = data["path_tokens"]
    query_keys = data["query_keys"]
    source_stats = data["source_stats"]

    print(f"=== TRAIN DATASET ARTIFACT AUDIT (n={total_records}, train split only, no network) ===\n")

    # 1. Numeric Distributions Table
    print("1. DISTRIBUTION COMPARISON (Malicious vs Benign)")
    header = (
        f"{'Metric':<22} | {'Mal Mean':>8} {'Mal Med':>8} {'Mal P90':>8} | "
        f"{'Ben Mean':>8} {'Ben Med':>8} {'Ben P90':>8} | {'Cohen d':>8} | Flag"
    )
    print(header)
    print("-" * len(header))

    metrics_order = [
        "url_length",
        "path_depth",
        "path_query_entropy",
        "digit_ratio",
        "query_param_count",
    ]
    for metric in metrics_order:
        mal_vals = per_class["malicious"][metric]
        ben_vals = per_class["benign"][metric]
        d = _cohens_d(mal_vals, ben_vals)
        flag = "FLAG (large gap)" if abs(d) >= 0.40 else "ok"
        print(
            f"{metric:<22} | {mean(mal_vals):>8.3f} {median(mal_vals):>8.3f} {_percentile(mal_vals, 90):>8.3f} | "
            f"{mean(ben_vals):>8.3f} {median(ben_vals):>8.3f} {_percentile(ben_vals, 90):>8.3f} | "
            f"{d:>8.3f} | {flag}"
        )

    # 2. Top 20 Path Tokens
    print("\n2. TOP 20 PATH TOKENS PER CLASS")
    print(f"{'Rank':<4} | {'Malicious Token (count)':<32} | {'Benign Token (count)':<32} | Notes")
    print("-" * 92)
    mal_toks = path_tokens["malicious"].most_common(20)
    ben_toks = path_tokens["benign"].most_common(20)
    n_ben = max(1, len(per_class["benign"]["url_length"]))
    for rank in range(20):
        mt = f"{mal_toks[rank][0]} ({mal_toks[rank][1]})" if rank < len(mal_toks) else "-"
        bt_word, bt_cnt = ben_toks[rank] if rank < len(ben_toks) else ("-", 0)
        bt = f"{bt_word} ({bt_cnt})" if bt_cnt else "-"
        note = ""
        if bt_cnt and bt_cnt / n_ben >= 0.05 and path_tokens["malicious"][bt_word] <= 2:
            note = "FLAG: high-freq benign token"
        print(f"{rank + 1:<4} | {mt:<32} | {bt:<32} | {note}")

    # 3. Top 20 Query Param Names
    print("\n3. TOP 20 QUERY PARAMETER NAMES PER CLASS")
    print(f"{'Rank':<4} | {'Malicious Param (count)':<32} | {'Benign Param (count)':<32} | Notes")
    print("-" * 92)
    mal_q = query_keys["malicious"].most_common(20)
    ben_q = query_keys["benign"].most_common(20)
    for rank in range(20):
        mq = f"{mal_q[rank][0]} ({mal_q[rank][1]})" if rank < len(mal_q) else "-"
        bq_word, bq_cnt = ben_q[rank] if rank < len(ben_q) else ("-", 0)
        bq = f"{bq_word} ({bq_cnt})" if bq_cnt else "-"
        note = ""
        if bq_cnt and bq_cnt >= 15 and query_keys["malicious"][bq_word] == 0:
            note = "FLAG: benign-only param"
        print(f"{rank + 1:<4} | {mq:<32} | {bq:<32} | {note}")

    # 4. Overall Adversarial Validation
    mean_auc = float(adv["mean_auc"])
    std_auc = float(adv["std_auc"])
    adv_flag = "FLAG: LEAKAGE / ARTIFACT RISK (> 0.75)" if mean_auc > 0.75 else "OK (<= 0.75)"
    print("\n4. ADVERSARIAL VALIDATION (Path+Query Only, Host Removed, 5-Fold StratifiedGroupKFold)")
    print(f"Fold AUCs : {adv['fold_aucs']}")
    print(f"Mean AUC  : {mean_auc:.4f} +/- {std_auc:.4f}  -->  {adv_flag}")
    print(f"Top malicious path+query n-grams: {adv['top_malicious_ngrams'][:8]}")
    print(f"Top benign    path+query n-grams: {adv['top_benign_ngrams'][:8]}")

    # 5. Per-Source Adversarial Validation
    print("\n5. PER-SOURCE ADVERSARIAL VALIDATION (Source vs Benign, Path+Query Only)")
    for src, res in sorted(per_source_adv.items()):
        s_auc = float(res["mean_auc"])
        s_std = float(res["std_auc"])
        s_flag = "FLAG (> 0.75)" if s_auc > 0.75 else "OK (<= 0.75)"
        print(f"  - {src} (n={res['mal_count']} vs ben={res['ben_count']}): AUC = {s_auc:.4f} +/- {s_std:.4f}  [{s_flag}]")
        print(f"      Top {src} n-grams : {res['top_malicious_ngrams'][:6]}")
        print(f"      Top benign n-grams     : {res['top_benign_ngrams'][:6]}")

    # 6. Per-Source Breakdown
    print("\n6. PER-SOURCE BREAKDOWN (Scheme, IP-Host, Has-Path, Has-Query, Uppercase Rates)")
    src_hdr = (
        f"{'Source':<15} | {'Count':>6} | {'https%':>7} {'http%':>7} {'ftp%':>6} | "
        f"{'IP-Host%':>9} | {'Has-Path%':>9} | {'Has-Query%':>10} | {'Upper-URL%':>10} | {'Upper-Chr%':>10}"
    )
    print(src_hdr)
    print("-" * len(src_hdr))
    for src in sorted(source_stats):
        entry = source_stats[src]
        cnt = int(entry["count"])
        schemes = entry["schemes"]
        https_pct = 100.0 * schemes.get("https", 0) / cnt
        http_pct = 100.0 * schemes.get("http", 0) / cnt
        ftp_pct = 100.0 * schemes.get("ftp", 0) / cnt
        ip_pct = 100.0 * int(entry["ip_host"]) / cnt
        path_pct = 100.0 * int(entry["has_path"]) / cnt
        query_pct = 100.0 * int(entry["has_query"]) / cnt
        upper_url_pct = 100.0 * int(entry["has_upper"]) / cnt
        upper_chr_pct = 100.0 * float(entry["upper_char_ratio_sum"]) / cnt
        print(
            f"{src:<15} | {cnt:>6} | {https_pct:>6.1f}% {http_pct:>6.1f}% {ftp_pct:>5.1f}% | "
            f"{ip_pct:>8.1f}% | {path_pct:>8.1f}% | {query_pct:>9.1f}% | {upper_url_pct:>9.1f}% | {upper_chr_pct:>9.2f}%"
        )

    # 7. Dominant Malicious Path Templates in Train
    mal_templates: Counter[str] = data["mal_templates"]
    n_mal = max(1, len(per_class["malicious"]["url_length"]))
    print("\n7. DOMINANT MALICIOUS PATH TEMPLATES (Train Split, Post-Cap)")
    print(f"{'Rank':<4} | {'Count':>5} | {'Share%':>7} | Path Template")
    print("-" * 72)
    for idx, (tpl, cnt) in enumerate(mal_templates.most_common(15), start=1):
        print(f"{idx:<4} | {cnt:>5} | {100.0 * cnt / n_mal:>6.2f}% | {tpl}")

    # 8. Platform-Hosted Stratum Breakdown
    plat_stats: dict[str, dict[str, set[str] | int]] = data["plat_stats"]
    print("\n8. PLATFORM-HOSTED URLS BREAKDOWN (Train Split: Benign vs Malicious)")
    print(f"{'Platform':<20} | {'Ben URLs':>8} {'Ben Doms':>8} | {'Mal URLs':>8} {'Mal Doms':>8}")
    print("-" * 64)
    tot_bu, tot_bd, tot_mu, tot_md = 0, 0, 0, 0
    for plat in PLATFORM_HOSTED_DOMAINS:
        entry = plat_stats[plat]
        bu = int(entry["ben_urls"])
        mu = int(entry["mal_urls"])
        bd = len(entry["ben_domains"])  # type: ignore[arg-type]
        md = len(entry["mal_domains"])  # type: ignore[arg-type]
        tot_bu += bu
        tot_bd += bd
        tot_mu += mu
        tot_md += md
        print(f"{plat:<20} | {bu:>8} {bd:>8} | {mu:>8} {md:>8}")
    print("-" * 64)
    print(f"{'TOTAL':<20} | {tot_bu:>8} {tot_bd:>8} | {tot_mu:>8} {tot_md:>8}")

    # 9. File/Download Benign Stratum Extension Breakdown
    file_ext_counts: Counter[str] = data["file_ext_counts"]
    file_exec_count: int = int(data["file_exec_count"])
    print("\n9. FILE / DOWNLOAD STRATUM (Train Split Benign Extensions)")
    if not file_ext_counts:
        print("  (none present in train split)")
    else:
        print(f"{'Extension':<15} | {'Count':>6} | Executable?")
        print("-" * 40)
        for ext, cnt in file_ext_counts.most_common():
            is_exec = "yes" if is_executable_extension(ext) else "no"
            print(f"{ext:<15} | {cnt:>6} | {is_exec}")
        print(f"Total file/download URLs: {sum(file_ext_counts.values())} | Executable-type count: {file_exec_count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit train split for dataset artifacts (no network).")
    parser.add_argument("--input", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = load_train_records(args.input)
    metrics = extract_audit_metrics(records)
    adv = run_adversarial_validation(
        metrics["adv_texts"],
        metrics["adv_labels"],
        metrics["adv_groups"],
        seed=args.seed,
    )
    per_source_adv = run_per_source_adversarial(
        metrics["adv_texts"],
        metrics["adv_labels"],
        metrics["adv_groups"],
        metrics["adv_sources"],
        seed=args.seed,
    )
    print_report(metrics, adv, per_source_adv, len(records))


if __name__ == "__main__":
    main()
