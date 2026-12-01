"""Verify analyst prompt contains zero literal train domains, path segments, or query keys."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from url_analyzer.prompt_audit import check_prompt_against_train_literals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fail if prompt code-spans/quoted literals (>= 5 chars) match train.jsonl and are unapproved.",
    )
    parser.add_argument("--prompt-path", type=Path, default=Path("prompts/borderline_analyst.md"))
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--brands-path", type=Path, default=Path("configs/lists/brands.json"))
    parser.add_argument(
        "--lure-keywords-path",
        type=Path,
        default=Path("configs/lists/credential_lure_keywords.json"),
    )
    parser.add_argument("--json", action="store_true", help="Print full JSON audit report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = check_prompt_against_train_literals(
        prompt_path=args.prompt_path,
        train_path=args.train_path,
        brands_path=args.brands_path,
        lure_keywords_path=args.lure_keywords_path,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"Prompt literal check [{args.prompt_path}]: "
            f"extracted={report['extracted_literals_count']}, violations={report['violations_count']}"
        )
        for v in report["violations"]:  # type: ignore[attr-defined]
            print(f"  FAIL: {v['raw_literal']!r} -> {v['matched_token']!r} in {v['matched_in']}")

    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
