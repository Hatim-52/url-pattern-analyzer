"""Offline unit tests for scripts/check_dataset_artifacts.py."""

import importlib.util
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "check_dataset_artifacts.py"
_SPEC = importlib.util.spec_from_file_location("check_dataset_artifacts", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_helpers_and_test_split_guard(tmp_path: Path) -> None:
    assert _MOD.is_ip_host("192.168.1.1") is True
    assert _MOD.is_ip_host("[2001:db8::1]") is True
    assert _MOD.is_ip_host("example.com") is False
    assert _MOD.shannon_entropy("aaaa") == 0.0
    assert _MOD.shannon_entropy("abcd") == 2.0

    bad_path = tmp_path / "test.jsonl"
    bad_path.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        _MOD.load_train_records(bad_path)


def test_extract_metrics_and_per_source_adversarial() -> None:
    records = []
    for i in range(12):
        records.append(
            {
                "url": f"hxxp://evil{i}[.]example[.]com/login.php?id={i}",
                "label": 1,
                "source": "phishing_db",
                "registered_domain": f"evil{i}[.]example[.]com",
            }
        )
        records.append(
            {
                "url": f"hxxp://10[.]0[.]0[.]{i+1}:8080/i",
                "label": 1,
                "source": "threatview",
                "registered_domain": f"10[.]0[.]0[.]{i+1}",
            }
        )
        records.append(
            {
                "url": f"hxxps://www[.]good{i}[.]org/articles/post-{i}",
                "label": 0,
                "source": "commoncrawl_cdx",
                "registered_domain": f"good{i}[.]org",
            }
        )

    metrics = _MOD.extract_audit_metrics(records)
    adv = _MOD.run_adversarial_validation(
        metrics["adv_texts"],
        metrics["adv_labels"],
        metrics["adv_groups"],
        seed=42,
    )
    per_source = _MOD.run_per_source_adversarial(
        metrics["adv_texts"],
        metrics["adv_labels"],
        metrics["adv_groups"],
        metrics["adv_sources"],
        seed=42,
    )
    assert "mean_auc" in adv
    assert set(per_source.keys()) == {"phishing_db", "threatview"}
    assert per_source["phishing_db"]["mal_count"] == 12
    assert per_source["threatview"]["mal_count"] == 12
