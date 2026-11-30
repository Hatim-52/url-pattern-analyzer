"""Phase 2 CLI script: download threat feeds + Common Crawl CDX benign URLs, balance, defang, and split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from url_analyzer.cdx import DEFAULT_CRAWL_ID
from url_analyzer.dataset import run_data_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download threat feeds + real Common Crawl CDX benign URLs, dedupe, balance, defang, and split.",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-per-class", type=int, default=3000)
    parser.add_argument("--max-per-priority-source", type=int, default=None)
    parser.add_argument("--max-per-domain", type=int, default=5)
    parser.add_argument("--max-per-template", type=int, default=5)
    parser.add_argument("--max-per-host-shape", type=int, default=5)
    parser.add_argument("--benign-pool-target", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refresh", action="store_true", help="Re-download feeds even if cached locally.")
    parser.add_argument("--cdx-mode", choices=["shard", "api"], default="shard")
    parser.add_argument("--cdx-crawl-id", type=str, default=DEFAULT_CRAWL_ID)
    parser.add_argument("--cdx-workers", type=int, default=2)
    parser.add_argument("--cdx-rate-limit", type=float, default=2.0)
    parser.add_argument("--cdx-offline", action="store_true", help="Use cached CDX responses only (no network).")
    parser.add_argument(
        "--cdx-general-offline",
        action="store_true",
        help="Use cached general CDX responses while allowing platform-hosted stratum fetch.",
    )
    parser.add_argument(
        "--cdx-html-offline",
        action="store_true",
        help="Use cached general & platform HTML CDX responses while allowing file/download stratum fetch.",
    )
    parser.add_argument("--no-platform-stratum", action="store_true", help="Skip benign platform-hosted stratum.")
    parser.add_argument("--platform-max-urls", type=int, default=120, help="Max URLs per platform host.")
    parser.add_argument("--no-files-stratum", action="store_true", help="Skip benign CDX file/download stratum.")
    parser.add_argument("--cdx-files-target", type=int, default=500, help="Target non-HTML file/download URLs.")
    parser.add_argument(
        "--cdx-files-max-domains",
        type=int,
        default=600,
        help="Maximum cached/sampled Tranco domains to probe for file/download stratum.",
    )
    parser.add_argument(
        "--urlhaus-auth-key",
        type=str,
        default=None,
        help="Optional abuse.ch Auth-Key (or set URLHAUS_AUTH_KEY env var).",
    )
    parser.add_argument("--urlhaus-csv", type=Path, default=None, help="Optional local URLhaus CSV file.")
    parser.add_argument("--include-phishtank", action="store_true", help="Fetch optional PhishTank feed.")
    parser.add_argument("--phishtank-csv", type=Path, default=None, help="Optional local PhishTank CSV file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = run_data_pipeline(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        max_per_class=args.max_per_class,
        max_per_priority_source=args.max_per_priority_source,
        max_per_domain=args.max_per_domain,
        max_per_template=args.max_per_template,
        max_per_host_shape=args.max_per_host_shape,
        benign_pool_target=args.benign_pool_target,
        seed=args.seed,
        refresh=args.refresh,
        cdx_mode=args.cdx_mode,
        cdx_crawl_id=args.cdx_crawl_id,
        cdx_workers=args.cdx_workers,
        cdx_rate_limit=args.cdx_rate_limit,
        cdx_offline=args.cdx_offline,
        cdx_general_offline=args.cdx_general_offline,
        cdx_html_offline=args.cdx_html_offline,
        include_platform_stratum=not args.no_platform_stratum,
        platform_max_urls_per_host=args.platform_max_urls,
        include_files_stratum=not args.no_files_stratum,
        cdx_files_target=args.cdx_files_target,
        cdx_files_max_domains=args.cdx_files_max_domains,
        urlhaus_auth_key=args.urlhaus_auth_key,
        urlhaus_csv=args.urlhaus_csv,
        include_phishtank=args.include_phishtank,
        phishtank_csv=args.phishtank_csv,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
