"""Phase 4 train-only feature evaluation report (no test split, no network).

Computes per-feature:
- Malicious coverage & distinct malicious registered domains (flagging < 10)
- Per-malicious-source coverage
- Benign hit rate with Wilson 95% CI overall and stratified by:
  - benign HTML (commoncrawl_cdx)
  - benign platform-hosted (commoncrawl_cdx_platform)
  - benign file/download (commoncrawl_cdx_files)
- Explicit "FPR unmeasured" markers for executable-extension URLs, pages.dev,
  and any empty benign strata.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Mapping

from url_analyzer.cdx import PLATFORM_HOSTED_DOMAINS
from url_analyzer.dataset import match_hosted_platform
from url_analyzer.features import (
    BINARY_RULE_FEATURES,
    DIAGNOSTIC_CONTINUOUS_FEATURES,
    extract_features,
)

_WILSON_Z_95 = 1.959963984540054
_MIN_DISTINCT_MAL_DOMAINS = 10


def load_train_only(path: Path) -> list[dict[str, object]]:
    """Load train.jsonl strictly refusing test or benign-pool files."""
    lowered = path.name.lower()
    if "test" in lowered or "pool" in lowered:
        raise ValueError(f"Refusing to run feature report on held-out/non-train file: {path}")
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def wilson_ci_95(hits: int, total: int) -> tuple[float, float, float] | None:
    """Compute (rate, lower_95, upper_95) using the Wilson score interval, or None if total == 0."""
    if total <= 0:
        return None
    p = hits / total
    z2 = _WILSON_Z_95**2
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (_WILSON_Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)


def format_rate_ci(hits: int, total: int) -> str:
    """Format hit count and Wilson 95% CI, marking empty strata as FPR unmeasured."""
    ci = wilson_ci_95(hits, total)
    if ci is None:
        return "FPR unmeasured (n=0)"
    rate, lo, hi = ci
    return f"{hits}/{total} ({100.0 * rate:.2f}% [{100.0 * lo:.2f}%, {100.0 * hi:.2f}%])"


def build_feature_report(records: list[Mapping[str, object]]) -> dict[str, object]:
    """Compute full feature coverage, Wilson 95% CIs, and unmeasured strata metadata on train records."""
    extracted = [extract_features(str(rec["url"])) for rec in records]
    mal_rows = [(rec, feat) for rec, feat in zip(records, extracted) if int(rec["label"]) == 1]
    ben_rows = [(rec, feat) for rec, feat in zip(records, extracted) if int(rec["label"]) == 0]

    mal_sources = sorted({str(rec.get("source", "unknown")) for rec, _ in mal_rows})
    mal_by_source = {
        src: [(rec, feat) for rec, feat in mal_rows if str(rec.get("source", "unknown")) == src]
        for src in mal_sources
    }

    ben_strata: dict[str, list[tuple[Mapping[str, object], dict[str, int | float | bool]]]] = {
        "benign_all": ben_rows,
        "benign_html": [(r, f) for r, f in ben_rows if str(r.get("source", "")) == "commoncrawl_cdx"],
        "benign_platform": [(r, f) for r, f in ben_rows if str(r.get("source", "")) == "commoncrawl_cdx_platform"],
        "benign_files": [(r, f) for r, f in ben_rows if str(r.get("source", "")) == "commoncrawl_cdx_files"],
    }

    # Check unmeasured benign strata (executable extension, pages.dev, individual platforms, empty source strata).
    ben_exec_count = sum(1 for _, f in ben_rows if bool(f["executable_extension"]))
    platform_benign_counts = {
        plat: sum(1 for r, _ in ben_rows if match_hosted_platform(str(r["url"])) == plat)
        for plat in PLATFORM_HOSTED_DOMAINS
    }
    unmeasured_strata: list[dict[str, object]] = []
    if ben_exec_count == 0:
        unmeasured_strata.append(
            {
                "stratum": "executable",
                "benign_count": 0,
                "status": "FPR unmeasured",
                "reason": "0 benign URLs with executable_extension in train split.",
            }
        )
    for plat, cnt in platform_benign_counts.items():
        if cnt == 0:
            unmeasured_strata.append(
                {
                    "stratum": plat,
                    "benign_count": 0,
                    "status": "FPR unmeasured",
                    "reason": f"0 benign URLs on {plat} in train split.",
                }
            )
    for s_name, rows in ben_strata.items():
        if len(rows) == 0:
            unmeasured_strata.append(
                {
                    "stratum": s_name,
                    "benign_count": 0,
                    "status": "FPR unmeasured",
                    "reason": f"0 benign URLs in {s_name} stratum.",
                }
            )

    continuous_summary: list[dict[str, object]] = []
    for fname in DIAGNOSTIC_CONTINUOUS_FEATURES:
        mal_vals = [float(f[fname]) for _, f in mal_rows]
        ben_vals = [float(f[fname]) for _, f in ben_rows]
        continuous_summary.append(
            {
                "feature": fname,
                "mal_mean": round(mean(mal_vals), 4) if mal_vals else 0.0,
                "mal_median": round(median(mal_vals), 4) if mal_vals else 0.0,
                "ben_mean": round(mean(ben_vals), 4) if ben_vals else 0.0,
                "ben_median": round(median(ben_vals), 4) if ben_vals else 0.0,
                "standalone_allowed": False,
            }
        )

    binary_reports: list[dict[str, object]] = []
    total_mal = len(mal_rows)
    for fname in BINARY_RULE_FEATURES:
        mal_hits = [(r, f) for r, f in mal_rows if bool(f[fname])]
        distinct_mal_domains = len({str(r.get("registered_domain", "")) for r, _ in mal_hits if r.get("registered_domain")})
        low_domain_support = distinct_mal_domains < _MIN_DISTINCT_MAL_DOMAINS

        per_source = {}
        for src in mal_sources:
            src_rows = mal_by_source[src]
            s_hits = sum(1 for _, f in src_rows if bool(f[fname]))
            per_source[src] = {
                "hits": s_hits,
                "total": len(src_rows),
                "rate_pct": round(100.0 * s_hits / max(1, len(src_rows)), 2),
            }

        ben_metrics: dict[str, dict[str, object]] = {}
        for s_name, rows in ben_strata.items():
            b_total = len(rows)
            b_hits = sum(1 for _, f in rows if bool(f[fname]))
            ci = wilson_ci_95(b_hits, b_total)
            if ci is None:
                ben_metrics[s_name] = {
                    "hits": 0,
                    "total": 0,
                    "status": "FPR unmeasured",
                    "formatted": "FPR unmeasured (n=0)",
                }
            else:
                rate, lo, hi = ci
                ben_metrics[s_name] = {
                    "hits": b_hits,
                    "total": b_total,
                    "rate": round(rate, 6),
                    "ci_95_low": round(lo, 6),
                    "ci_95_high": round(hi, 6),
                    "status": "measured",
                    "formatted": format_rate_ci(b_hits, b_total),
                }

        flags: list[str] = []
        if low_domain_support:
            flags.append(f"FLAG: <{_MIN_DISTINCT_MAL_DOMAINS} mal domains ({distinct_mal_domains})")
        if fname == "executable_extension" and ben_exec_count == 0:
            flags.append("FPR unmeasured (executable: 0 benign)")
        if fname == "random_label_on_hosting_platform" and platform_benign_counts.get("pages.dev", 0) == 0:
            flags.append("pages.dev FPR unmeasured (0 benign)")

        binary_reports.append(
            {
                "feature": fname,
                "mal_hits": len(mal_hits),
                "mal_total": total_mal,
                "mal_coverage_pct": round(100.0 * len(mal_hits) / max(1, total_mal), 2),
                "distinct_mal_domains": distinct_mal_domains,
                "low_domain_support_flag": low_domain_support,
                "per_mal_source": per_source,
                "benign_strata": ben_metrics,
                "flags": flags,
            }
        )

    return {
        "train_total": len(records),
        "mal_total": total_mal,
        "ben_total": len(ben_rows),
        "benign_strata_counts": {k: len(v) for k, v in ben_strata.items()},
        "benign_executable_extension_count": ben_exec_count,
        "platform_benign_counts": platform_benign_counts,
        "unmeasured_strata": unmeasured_strata,
        "continuous_summary": continuous_summary,
        "binary_features": binary_reports,
    }


def print_feature_report(report: dict[str, object]) -> None:
    """Print readable CLI tables for the train-split feature audit."""
    print(
        f"=== PHASE 4 FEATURE REPORT (TRAIN ONLY, n={report['train_total']}: "
        f"mal={report['mal_total']}, ben={report['ben_total']}) ==="
    )

    print("\n1. DIAGNOSTIC CONTINUOUS FEATURES (Record Only — Never Use Standalone)")
    print(f"{'Feature':<34} | {'Mal Mean':>9} {'Mal Med':>9} | {'Ben Mean':>9} {'Ben Med':>9}")
    print("-" * 80)
    for row in report["continuous_summary"]:  # type: ignore[attr-defined]
        print(
            f"{row['feature']:<34} | {row['mal_mean']:>9.4f} {row['mal_median']:>9.4f} | "
            f"{row['ben_mean']:>9.4f} {row['ben_median']:>9.4f}"
        )

    binary_rows: list[dict[str, object]] = report["binary_features"]  # type: ignore[assignment]
    first_sources = sorted(binary_rows[0]["per_mal_source"].keys()) if binary_rows else []  # type: ignore[union-attr]

    print("\n2. BINARY LEXICAL FEATURES: MALICIOUS COVERAGE, DOMAIN DIVERSITY & SOURCE BREAKDOWN")
    src_cols = " | ".join(f"{s:<15}" for s in first_sources)
    hdr_a = f"{'Feature':<32} | {'Mal Cov':>15} | {'MalDoms':>7} | {src_cols} | Flags"
    print(hdr_a)
    print("-" * max(len(hdr_a), 115))
    for row in binary_rows:
        mal_str = f"{row['mal_hits']}/{row['mal_total']} ({row['mal_coverage_pct']:5.1f}%)"
        per_src = row["per_mal_source"]  # type: ignore[assignment]
        src_vals = " | ".join(
            f"{per_src[s]['hits']:>3}/{per_src[s]['total']:<3} ({per_src[s]['rate_pct']:4.1f}%)"
            for s in first_sources
        )
        flag_str = "; ".join(row["flags"])  # type: ignore[arg-type]
        print(
            f"{row['feature']:<32} | {mal_str:>15} | {row['distinct_mal_domains']:>7} | "
            f"{src_vals} | {flag_str}"
        )

    print("\n3. BENIGN HIT RATES & WILSON 95% CONFIDENCE INTERVALS BY STRATUM")
    counts = report["benign_strata_counts"]  # type: ignore[assignment]
    print(
        f"Strata sizes: all={counts['benign_all']}, html={counts['benign_html']}, "
        f"platform={counts['benign_platform']}, files={counts['benign_files']}"
    )
    hdr_b = (
        f"{'Feature':<32} | {'Overall Benign (95% CI)':<29} | {'Benign HTML (95% CI)':<29} | "
        f"{'Benign Platform (95% CI)':<29} | {'Benign Files (95% CI)':<29}"
    )
    print(hdr_b)
    print("-" * len(hdr_b))
    for row in binary_rows:
        bs = row["benign_strata"]  # type: ignore[assignment]
        print(
            f"{row['feature']:<32} | "
            f"{bs['benign_all']['formatted']:<29} | "
            f"{bs['benign_html']['formatted']:<29} | "
            f"{bs['benign_platform']['formatted']:<29} | "
            f"{bs['benign_files']['formatted']:<29}"
        )

    print("\n4. UNMEASURED BENIGN STRATA (EXPLICIT GAPS)")
    unmeasured: list[dict[str, object]] = report["unmeasured_strata"]  # type: ignore[assignment]
    if not unmeasured:
        print("  None (all monitored benign strata non-empty).")
    else:
        for item in unmeasured:
            print(f"  - {item['stratum']}: {item['status']} ({item['reason']})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 4 lexical features on train split only (no network).")
    parser.add_argument("--input", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--out-json", type=Path, default=Path("data/processed/feature_report_train.json"))
    args = parser.parse_args()

    records = load_train_only(args.input)
    report = build_feature_report(records)
    print_feature_report(report)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
