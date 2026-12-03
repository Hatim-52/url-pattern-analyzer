"""Tests for prompt-literal leak detection against train.jsonl and approved lists."""

from pathlib import Path

import pytest

from url_analyzer.prompt_audit import (
    assert_prompt_has_no_train_literals,
    check_prompt_against_train_literals,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_production_analyst_prompt_passes_literal_gate() -> None:
    prompt_p = _REPO_ROOT / "prompts" / "borderline_analyst.md"
    train_p = _REPO_ROOT / "data" / "processed" / "train.jsonl"
    if not train_p.exists():
        pytest.skip("requires data/processed/train.jsonl; run scripts/download_data.py")
    report = check_prompt_against_train_literals(
        prompt_path=prompt_p,
        train_path=train_p,
        brands_path=_REPO_ROOT / "configs" / "lists" / "brands.json",
        lure_keywords_path=_REPO_ROOT / "configs" / "lists" / "credential_lure_keywords.json",
    )
    assert report["passed"] is True, f"Disallowed train literals found: {report['violations']}"
    for cat_terms in report["approved_generic_categories"].values():  # type: ignore[attr-defined]
        assert len(cat_terms) <= 15


def test_prompt_literal_gate_catches_train_domains_paths_and_query_keys(tmp_path: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    train_p.write_text(
        '{"url": "hxxps://metamaska[.]cc/unlocked[.]php?securessl=1&cmd_login=abc", "registered_domain": "metamaska[.]cc", "label": 1}\n'
        '{"url": "hxxps://evil[.]example[.]org/appeals/submit-appeal", "registered_domain": "example[.]org", "label": 1}\n',
        encoding="utf-8",
    )

    bad_prompt = tmp_path / "bad_prompt.md"
    bad_prompt.write_text(
        "Reject `metamaska[.]cc/unlocked[.]php` and query `?securessl=` or `/appeals/submit-appeal`.\n",
        encoding="utf-8",
    )
    report = check_prompt_against_train_literals(
        prompt_path=bad_prompt,
        train_path=train_p,
        brands_path=_REPO_ROOT / "configs" / "lists" / "brands.json",
        lure_keywords_path=_REPO_ROOT / "configs" / "lists" / "credential_lure_keywords.json",
    )
    assert report["passed"] is False
    matched_tokens = {v["matched_token"] for v in report["violations"]}  # type: ignore[attr-defined]
    assert "metamaska.cc" in matched_tokens
    assert "unlocked.php" in matched_tokens
    assert "securessl" in matched_tokens
    assert "submit-appeal" in matched_tokens

    with pytest.raises(ValueError, match="Prompt literal audit failed"):
        assert_prompt_has_no_train_literals(
            prompt_path=bad_prompt,
            train_path=train_p,
            brands_path=_REPO_ROOT / "configs" / "lists" / "brands.json",
            lure_keywords_path=_REPO_ROOT / "configs" / "lists" / "credential_lure_keywords.json",
        )

    # Approved generic keywords and brand names pass cleanly even if they appear in train.
    clean_prompt = tmp_path / "clean_prompt.md"
    clean_prompt.write_text(
        'Watch for `login`, `verify`, `wallet`, `phishing`, and brand `paypal` under "malicious".\n',
        encoding="utf-8",
    )
    clean_train = tmp_path / "clean_train.jsonl"
    clean_train.write_text(
        '{"url": "hxxps://bad[.]xyz/login/verify/paypal?wallet=1", "registered_domain": "bad[.]xyz", "label": 1}\n',
        encoding="utf-8",
    )
    ok = assert_prompt_has_no_train_literals(
        prompt_path=clean_prompt,
        train_path=clean_train,
        brands_path=_REPO_ROOT / "configs" / "lists" / "brands.json",
        lure_keywords_path=_REPO_ROOT / "configs" / "lists" / "credential_lure_keywords.json",
    )
    assert ok["passed"] is True
