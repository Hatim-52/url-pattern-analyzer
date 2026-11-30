"""Phase 3 CLI script: AI pattern discovery (supports --dry-run and --only-batches)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from url_analyzer.discovery import (
    DEFAULT_CONSOLIDATION_PROMPT_PATH,
    DEFAULT_DISCOVERY_PROMPT_PATH,
    run_consolidation_only,
    run_discovery_pipeline,
)
from url_analyzer.llm_client import GeminiClient


def _load_dotenv_if_present() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run contrastive 50/50 batch lexical URL pattern discovery on train.jsonl.",
    )
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/discovery"))
    parser.add_argument("--num-batches", type=int, default=4)
    parser.add_argument("--per-class-per-batch", type=int, default=50)
    parser.add_argument("--max-per-template-per-batch", type=int, default=5)
    parser.add_argument("--max-per-domain-per-batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only-batches", type=int, nargs="*", default=None, help="Run specific 1-based batch indices.")
    parser.add_argument("--skip-consolidation", action="store_true", help="Skip consolidation step.")
    parser.add_argument("--consolidate-only", action="store_true", help="Load batch_N.json files and run consolidation only.")
    parser.add_argument("--dry-run", action="store_true", help="Print Batch 1 prompt without calling LLM API.")
    parser.add_argument("--discovery-prompt", type=Path, default=DEFAULT_DISCOVERY_PROMPT_PATH)
    parser.add_argument("--consolidation-prompt", type=Path, default=DEFAULT_CONSOLIDATION_PROMPT_PATH)
    return parser.parse_args()


def main() -> None:
    _load_dotenv_if_present()
    args = parse_args()
    client = None if args.dry_run else GeminiClient()
    if args.consolidate_only:
        if client is None:
            raise SystemExit("--consolidate-only cannot be used with --dry-run.")
        result = run_consolidation_only(
            out_dir=args.out_dir,
            llm_client=client,
            consolidation_prompt_path=args.consolidation_prompt,
        )
        print(json.dumps(result, indent=2))
        return

    result = run_discovery_pipeline(
        train_path=args.train_path,
        out_dir=args.out_dir,
        llm_client=client,
        num_batches=args.num_batches,
        per_class_per_batch=args.per_class_per_batch,
        max_per_template_per_batch=args.max_per_template_per_batch,
        max_per_domain_per_batch=args.max_per_domain_per_batch,
        seed=args.seed,
        dry_run=args.dry_run,
        only_batches=args.only_batches,
        skip_consolidation=args.skip_consolidation,
        discovery_prompt_path=args.discovery_prompt,
        consolidation_prompt_path=args.consolidation_prompt,
    )
    if args.dry_run:
        print("=== BATCH SUMMARIES (Train Only, Contrastive, <=5/Template, <=2/Domain) ===")
        print(json.dumps(result["batch_summaries"], indent=2))
        print("\n=== FULL DRY-RUN PROMPT FOR BATCH 1 (ZERO API CALLS) ===")
        print(result["batch_1_prompt"])
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
