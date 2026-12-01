"""Unit tests for Phase 7 Tier-2 LLM analyst, cache, lock, metrics, and holdout guards."""

import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from url_analyzer.analyst import (
    AnalystCache,
    AnalystVerdict,
    BorderlineAnalyst,
    compute_band_metrics,
    compute_combined_system_metrics,
    compute_schema_sha256,
    verify_analyst_lock,
    write_analyst_lock,
)
from url_analyzer.llm_client import LLMCallResult, LLMSafetyBlockedError, compute_prompt_hash
from url_analyzer.rule_engine import write_rules_lock

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EVAL_ANALYST_SCRIPT = _REPO_ROOT / "scripts" / "evaluate_analyst_holdout.py"


def _load_eval_analyst_module():
    spec = importlib.util.spec_from_file_location("eval_analyst_holdout_mod", _EVAL_ANALYST_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeAnalystLLM:
    def __init__(self, responses_by_substr: dict[str, dict[str, str]], model: str = "fake-gemini") -> None:
        self.responses_by_substr = responses_by_substr
        self.model = model
        self.calls = 0

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_mime_type: str | None = None,
        response_schema: Any = None,
        temperature: float = 0.0,
        max_output_tokens: int | None = None,
    ) -> LLMCallResult:
        self.calls += 1
        ph = compute_prompt_hash(system_prompt, user_prompt)
        if "SAFETY_TRIGGER" in user_prompt:
            raise LLMSafetyBlockedError("blocked for test")
        for needle, payload in self.responses_by_substr.items():
            if needle in user_prompt:
                txt = json.dumps(payload)
                return LLMCallResult(text=txt, model=self.model, prompt_hash=ph, finish_reason="STOP", raw_payload={})
        txt = json.dumps({"verdict": "uncertain", "reasoning": "Default ambiguous case.", "attack_vector": "none"})
        return LLMCallResult(text=txt, model=self.model, prompt_hash=ph, finish_reason="STOP", raw_payload={})


def test_analyst_cache_safety_uncertain_and_metrics(tmp_path: Path) -> None:
    prompt_p = tmp_path / "prompt.md"
    prompt_p.write_text("Score={headline_score}\nRules={triggered_rules_json}\nURL={escaped_defanged_url}\n", encoding="utf-8")
    cache_p = tmp_path / "cache.jsonl"
    fake_llm = _FakeAnalystLLM(
        {
            "paypal": {
                "verdict": "malicious",
                "reasoning": "Brand impersonation phishing clone path.",
                "attack_vector": "phishing",
            },
            "whitepaper": {
                "verdict": "benign",
                "reasoning": "Developer deployment preview serving documentation.",
                "attack_vector": "none",
            },
        }
    )

    analyst = BorderlineAnalyst(prompt_path=prompt_p, llm_client=fake_llm, cache=AnalystCache(cache_p))
    t1 = {"headline_score": 45, "headline_triggered_rules": [{"id": "brand_mismatch", "weight": 45, "reason": "brand"}]}

    v1, m1 = analyst.evaluate_url("hxxps://evil[.]com/paypal/login", t1)
    assert v1.verdict == "malicious" and m1["cache_hit"] is False
    v1_cached, m1_cached = analyst.evaluate_url("https://evil.com/paypal/login", t1)
    assert v1_cached.verdict == "malicious" and m1_cached["cache_hit"] is True
    assert fake_llm.calls == 1

    # Safety-blocked call returns uncertain (never counted as malicious).
    v_safe, m_safe = analyst.evaluate_url("https://bad.xyz/SAFETY_TRIGGER", t1)
    assert v_safe.verdict == "uncertain"
    assert m_safe["safety_blocked"] is True

    # Band & combined metrics verify uncertain is NEVER counted as malicious & no accuracy key.
    band_entries = [
        {"label": 1, "verdict": "malicious"},
        {"label": 1, "verdict": "uncertain"},
        {"label": 1, "verdict": "benign"},
        {"label": 0, "verdict": "benign"},
        {"label": 0, "verdict": "uncertain"},
    ]
    bm = compute_band_metrics(band_entries)
    assert "accuracy" not in bm
    assert bm["malicious_class"]["precision"]["hits"] == 1
    assert bm["malicious_class"]["precision"]["total"] == 1
    assert bm["malicious_class"]["recall"]["hits"] == 1
    assert bm["malicious_class"]["recall"]["total"] == 3
    assert bm["uncertain_share"]["overall"]["hits"] == 2
    assert bm["uncertain_share"]["overall"]["total"] == 5

    recs = [
        {"url": "hxxps://a[.]com/1", "label": 1, "registered_domain": "a[.]com"},  # tier1 >= 70 TP
        {"url": "hxxps://b[.]com/2", "label": 1, "registered_domain": "b[.]com"},  # band -> malicious TP
        {"url": "hxxps://c[.]com/3", "label": 1, "registered_domain": "c[.]com"},  # band -> uncertain (NOT mal!)
        {"url": "hxxps://d[.]org/4", "label": 0, "registered_domain": "d[.]org"},  # tier1 TN
        {"url": "hxxps://e[.]org/5", "label": 0, "registered_domain": "e[.]org"},  # band -> uncertain (NOT FP!)
    ]
    comb = compute_combined_system_metrics(
        records=recs,
        tier1_scores=[80, 45, 45, 0, 45],
        verdict_by_index={1: "malicious", 2: "uncertain", 4: "uncertain"},
        flag_threshold=70,
        n_boot=100,
        seed=42,
    )
    assert comb["tier1_tp"] == 1
    assert comb["analyst_tp_in_band"] == 1
    assert comb["tier1_fp"] == 0
    assert comb["analyst_fp_in_band"] == 0
    assert comb["balanced_test"]["confusion_matrix"] == {"tp": 2, "fp": 0, "fn": 1, "tn": 2}
    assert comb["balanced_test"]["fpr_cluster_bootstrap_ci_95"] is None


def test_analyst_lock_tamper_and_holdout_guards(tmp_path: Path) -> None:
    mod = _load_eval_analyst_module()

    repo = tmp_path / "repo"
    cfg_dir = repo / "configs"
    lists_dir = cfg_dir / "lists"
    feat_dir = repo / "src" / "url_analyzer"
    prompt_dir = repo / "prompts"
    for d in (cfg_dir, lists_dir, feat_dir, prompt_dir):
        d.mkdir(parents=True)

    rules_copy = cfg_dir / "rules.yaml"
    rules_copy.write_text((_REPO_ROOT / "configs" / "rules.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    feat_copy = feat_dir / "features.py"
    feat_copy.write_text((_REPO_ROOT / "src" / "url_analyzer" / "features.py").read_text(encoding="utf-8"), encoding="utf-8")
    for lf in (_REPO_ROOT / "configs" / "lists").glob("*.json"):
        (lists_dir / lf.name).write_text(lf.read_text(encoding="utf-8"), encoding="utf-8")
    prompt_copy = prompt_dir / "borderline_analyst.md"
    prompt_copy.write_text((_REPO_ROOT / "prompts" / "borderline_analyst.md").read_text(encoding="utf-8"), encoding="utf-8")

    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

    rules_lock_p = cfg_dir / "rules.lock"
    write_rules_lock(rules_copy, rules_lock_p, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo, seed=42)
    subprocess.run(["git", "-C", str(repo), "add", "configs/rules.lock"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "rules lock"], check=True, capture_output=True)

    analyst_lock_p = cfg_dir / "analyst.lock"
    alock = write_analyst_lock(
        prompt_path=prompt_copy,
        lock_path=analyst_lock_p,
        rules_lock_path=rules_lock_p,
        model="fake-gemini",
        repo_root=repo,
        seed=42,
    )
    assert alock["schema_sha256"] == compute_schema_sha256()
    subprocess.run(["git", "-C", str(repo), "add", "configs/analyst.lock"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "freeze analyst"], check=True, capture_output=True)

    # Prompt tamper fails verify_analyst_lock immediately.
    orig_prompt = prompt_copy.read_text(encoding="utf-8")
    prompt_copy.write_text(orig_prompt + "\n# tamper\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prompt integrity check failed"):
        verify_analyst_lock(
            prompt_path=prompt_copy,
            lock_path=analyst_lock_p,
            rules_path=rules_copy,
            rules_lock_path=rules_lock_p,
            repo_root=repo,
        )
    prompt_copy.write_text(orig_prompt, encoding="utf-8")

    # Prepare synthetic train/test/pool JSONL outside repo.
    train_rows = []
    for i in range(15):
        train_rows.append({"url": f"hxxp://185[.]232[.]205[.]{10+i}:{8000+i}/b{chr(97+i)}/a[.]arm", "label": 1, "source": "threatview", "registered_domain": f"185[.]232[.]205[.]{10+i}"})
        train_rows.append({"url": f"hxxps://evilbrand{chr(97+i)}[.]com/paypal/{chr(97+i)}/signin", "label": 1, "source": "phishing_db", "registered_domain": f"evilbrand{chr(97+i)}[.]com"})
        train_rows.append({"url": f"hxxps://goodsite{chr(97+i)}[.]org/page/{chr(97+i)}", "label": 0, "source": "commoncrawl_cdx", "registered_domain": f"goodsite{chr(97+i)}[.]org"})

    test_rows = [
        {"url": "hxxp://185[.]232[.]205[.]104:9000/bins/bot[.]mips", "label": 1, "source": "threatview", "registered_domain": "185[.]232[.]205[.]104"},
        {"url": "hxxps://bad-lure[.]xyz/login", "label": 1, "source": "phishing_db", "registered_domain": "bad-lure[.]xyz"},
        {"url": "hxxps://good[.]example[.]org/home", "label": 0, "source": "commoncrawl_cdx", "registered_domain": "good[.]example[.]org"},
    ]
    pool_rows = [
        {"url": "hxxps://niche[.]xyz/career", "label": 0, "source": "commoncrawl_cdx", "registered_domain": "niche[.]xyz"},
        {"url": "hxxps://clean[.]example[.]com/a[.]pdf", "label": 0, "source": "commoncrawl_cdx_files", "registered_domain": "clean[.]example[.]com"},
    ]
    train_p, test_p, pool_p = tmp_path / "train.jsonl", tmp_path / "test.jsonl", tmp_path / "pool.jsonl"
    for p, rows in ((train_p, train_rows), (test_p, test_rows), (pool_p, pool_rows)):
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_p = tmp_path / "analyst_holdout_result.json"
    cache_p = tmp_path / "analyst_cache.jsonl"
    fake_llm = _FakeAnalystLLM(
        {
            "bad-lure": {"verdict": "malicious", "reasoning": "Spoofed TLD with paypal login.", "attack_vector": "phishing"},
            "niche": {"verdict": "benign", "reasoning": "Editorial career page.", "attack_vector": "none"},
        }
    )

    # Missing tag refuses.
    with pytest.raises(ValueError, match="does not exist"):
        mod.run_analyst_holdout_evaluation(
            train_path=train_p,
            test_path=test_p,
            pool_path=pool_p,
            rules_path=rules_copy,
            rules_lock_path=rules_lock_p,
            prompt_path=prompt_copy,
            analyst_lock_path=analyst_lock_p,
            cache_path=cache_p,
            out_json=out_p,
            llm_client=fake_llm,
            repo_root=repo,
            n_boot=50,
        )
    assert not out_p.exists()

    subprocess.run(["git", "-C", str(repo), "tag", "analyst-v1-frozen"], check=True, capture_output=True)
    res = mod.run_analyst_holdout_evaluation(
        train_path=train_p,
        test_path=test_p,
        pool_path=pool_p,
        rules_path=rules_copy,
        rules_lock_path=rules_lock_p,
        prompt_path=prompt_copy,
        analyst_lock_path=analyst_lock_p,
        cache_path=cache_p,
        out_json=out_p,
        llm_client=fake_llm,
        repo_root=repo,
        n_boot=50,
    )
    assert out_p.exists()
    assert res["combined_system"]["tier1_tp"] == 1
    assert res["combined_system"]["analyst_tp_in_band"] == 1
    assert res["combined_system"]["balanced_test"]["confusion_matrix"] == {"tp": 2, "fp": 0, "fn": 0, "tn": 1}
    assert len(res["verdicts"]) == 2

    # Second run refused when out_p exists.
    with pytest.raises(FileExistsError, match="already exists"):
        mod.run_analyst_holdout_evaluation(
            train_path=train_p,
            test_path=test_p,
            pool_path=pool_p,
            rules_path=rules_copy,
            rules_lock_path=rules_lock_p,
            prompt_path=prompt_copy,
            analyst_lock_path=analyst_lock_p,
            cache_path=cache_p,
            out_json=out_p,
            llm_client=fake_llm,
            repo_root=repo,
            n_boot=50,
        )


def test_evaluate_analyst_holdout_resumable_after_failure(tmp_path: Path) -> None:
    mod = _load_eval_analyst_module()

    repo = tmp_path / "repo"
    cfg_dir = repo / "configs"
    lists_dir = cfg_dir / "lists"
    feat_dir = repo / "src" / "url_analyzer"
    prompt_dir = repo / "prompts"
    for d in (cfg_dir, lists_dir, feat_dir, prompt_dir):
        d.mkdir(parents=True)

    rules_copy = cfg_dir / "rules.yaml"
    rules_copy.write_text((_REPO_ROOT / "configs" / "rules.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    feat_copy = feat_dir / "features.py"
    feat_copy.write_text((_REPO_ROOT / "src" / "url_analyzer" / "features.py").read_text(encoding="utf-8"), encoding="utf-8")
    for lf in (_REPO_ROOT / "configs" / "lists").glob("*.json"):
        (lists_dir / lf.name).write_text(lf.read_text(encoding="utf-8"), encoding="utf-8")
    prompt_copy = prompt_dir / "borderline_analyst.md"
    prompt_copy.write_text((_REPO_ROOT / "prompts" / "borderline_analyst.md").read_text(encoding="utf-8"), encoding="utf-8")

    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

    rules_lock_p = cfg_dir / "rules.lock"
    write_rules_lock(rules_copy, rules_lock_p, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo, seed=42)
    subprocess.run(["git", "-C", str(repo), "add", "configs/rules.lock"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "rules lock"], check=True, capture_output=True)

    analyst_lock_p = cfg_dir / "analyst.lock"
    write_analyst_lock(
        prompt_path=prompt_copy,
        lock_path=analyst_lock_p,
        rules_lock_path=rules_lock_p,
        model="fake-gemini",
        repo_root=repo,
        seed=42,
    )
    subprocess.run(["git", "-C", str(repo), "add", "configs/analyst.lock"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "freeze analyst"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "tag", "analyst-v1-frozen"], check=True, capture_output=True)

    train_rows = []
    for i in range(15):
        train_rows.append({"url": f"hxxp://185[.]232[.]205[.]{10+i}:{8000+i}/b{chr(97+i)}/a[.]arm", "label": 1, "source": "threatview", "registered_domain": f"185[.]232[.]205[.]{10+i}"})
        train_rows.append({"url": f"hxxps://evilbrand{chr(97+i)}[.]com/paypal/{chr(97+i)}/signin", "label": 1, "source": "phishing_db", "registered_domain": f"evilbrand{chr(97+i)}[.]com"})
        train_rows.append({"url": f"hxxps://goodsite{chr(97+i)}[.]org/page/{chr(97+i)}", "label": 0, "source": "commoncrawl_cdx", "registered_domain": f"goodsite{chr(97+i)}[.]org"})

    test_rows = [
        {"url": "hxxps://bad-a[.]xyz/login", "label": 1, "source": "phishing_db", "registered_domain": "bad-a[.]xyz"},
        {"url": "hxxps://bad-b[.]xyz/signin", "label": 1, "source": "phishing_db", "registered_domain": "bad-b[.]xyz"},
        {"url": "hxxps://good[.]example[.]org/home", "label": 0, "source": "commoncrawl_cdx", "registered_domain": "good[.]example[.]org"},
    ]
    pool_rows = [
        {"url": "hxxps://niche[.]xyz/career", "label": 0, "source": "commoncrawl_cdx", "registered_domain": "niche[.]xyz"},
    ]
    train_p, test_p, pool_p = tmp_path / "train.jsonl", tmp_path / "test.jsonl", tmp_path / "pool.jsonl"
    for p, rows in ((train_p, train_rows), (test_p, test_rows), (pool_p, pool_rows)):
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_p = tmp_path / "analyst_holdout_result.json"
    cache_p = tmp_path / "analyst_cache.jsonl"

    class _FailOnCall2LLM(_FakeAnalystLLM):
        def generate(self, **kwargs: Any) -> LLMCallResult:
            if self.calls >= 1:
                raise RuntimeError("Simulated 429 RESOURCE_EXHAUSTED quota failure")
            return super().generate(**kwargs)

    failing_llm = _FailOnCall2LLM(
        {
            "bad-a": {"verdict": "malicious", "reasoning": "Lure path on bulk TLD.", "attack_vector": "phishing"},
        }
    )
    with pytest.raises(RuntimeError, match="quota failure"):
        mod.run_analyst_holdout_evaluation(
            train_path=train_p,
            test_path=test_p,
            pool_path=pool_p,
            rules_path=rules_copy,
            rules_lock_path=rules_lock_p,
            prompt_path=prompt_copy,
            analyst_lock_path=analyst_lock_p,
            cache_path=cache_p,
            out_json=out_p,
            llm_client=failing_llm,
            repo_root=repo,
            n_boot=50,
        )
    # Failure leaves NO result file and zero temp files, while preserving the 1st verdict in cache.
    assert not out_p.exists()
    assert list(out_p.parent.glob(f".{out_p.stem}_*.tmp")) == []
    assert len(cache_p.read_text(encoding="utf-8").splitlines()) == 1

    # Resume with a healthy LLM: 1 cache hit, 2 new API calls, all 3 borderline verdicts saved.
    resumed_llm = _FakeAnalystLLM(
        {
            "bad-b": {"verdict": "malicious", "reasoning": "Credential signin lure on bulk TLD.", "attack_vector": "credential_harvesting"},
            "niche": {"verdict": "benign", "reasoning": "Editorial career page.", "attack_vector": "none"},
        }
    )
    res = mod.run_analyst_holdout_evaluation(
        train_path=train_p,
        test_path=test_p,
        pool_path=pool_p,
        rules_path=rules_copy,
        rules_lock_path=rules_lock_p,
        prompt_path=prompt_copy,
        analyst_lock_path=analyst_lock_p,
        cache_path=cache_p,
        out_json=out_p,
        llm_client=resumed_llm,
        repo_root=repo,
        n_boot=50,
    )
    assert out_p.exists()
    assert res["api_stats"] == {
        "total_band_urls": 3,
        "api_attempts": 2,
        "api_calls": 2,
        "cache_hits": 1,
        "cached_verdicts": 3,
    }
    assert resumed_llm.calls == 2
    assert len(res["verdicts"]) == 3


def test_tune_analyst_daily_cap_resumable_cluster_cis_and_list_lock(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("tune_analyst_mod", _REPO_ROOT / "scripts" / "tune_analyst.py")
    assert spec and spec.loader
    tune_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tune_mod)

    repo = tmp_path / "repo"
    cfg_dir = repo / "configs"
    lists_dir = cfg_dir / "lists"
    feat_dir = repo / "src" / "url_analyzer"
    prompt_dir = repo / "prompts"
    for d in (cfg_dir, lists_dir, feat_dir, prompt_dir):
        d.mkdir(parents=True)

    rules_copy = cfg_dir / "rules.yaml"
    rules_copy.write_text((_REPO_ROOT / "configs" / "rules.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    feat_copy = feat_dir / "features.py"
    feat_copy.write_text((_REPO_ROOT / "src" / "url_analyzer" / "features.py").read_text(encoding="utf-8"), encoding="utf-8")
    for lf in (_REPO_ROOT / "configs" / "lists").glob("*.json"):
        (lists_dir / lf.name).write_text(lf.read_text(encoding="utf-8"), encoding="utf-8")
    prompt_copy = prompt_dir / "borderline_analyst.md"
    prompt_copy.write_text((_REPO_ROOT / "prompts" / "borderline_analyst.md").read_text(encoding="utf-8"), encoding="utf-8")

    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

    rules_lock_p = cfg_dir / "rules.lock"
    write_rules_lock(rules_copy, rules_lock_p, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo, seed=42)
    subprocess.run(["git", "-C", str(repo), "add", "configs/rules.lock"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "rules lock"], check=True, capture_output=True)

    # Synthetic train set with >= 5 grouped clusters per class and multiple borderline URLs
    train_rows = []
    for i in range(6):
        c = chr(97 + i)
        train_rows.append({"url": f"hxxp://185[.]232[.]205[.]{10+i}:{8000+i}/b{c}/a[.]arm", "label": 1, "source": "threatview", "registered_domain": f"185[.]232[.]205[.]{10+i}"})
        train_rows.append({"url": f"hxxps://badlure{c}[.]xyz/p{c}", "label": 1, "source": "phishing_db", "registered_domain": f"badlure{c}[.]xyz"})
        train_rows.append({"url": f"hxxps://oksite{c}[.]xyz/r{c}", "label": 0, "source": "commoncrawl_cdx", "registered_domain": f"oksite{c}[.]xyz"})
        train_rows.append({"url": f"hxxps://clean{c}[.]org/page/{c}", "label": 0, "source": "commoncrawl_cdx", "registered_domain": f"clean{c}[.]org"})
    train_p = tmp_path / "train.jsonl"
    train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")

    cache_p = tmp_path / "cache.jsonl"
    out_p = tmp_path / "train_tuning.json"
    analyst_lock_p = cfg_dir / "analyst.lock"

    llm_day1 = _FakeAnalystLLM(
        {
            "badlure": {"verdict": "malicious", "reasoning": "Spoofed bulk TLD.", "attack_vector": "phishing"},
            "oksitee": {"verdict": "malicious", "reasoning": "False positive test.", "attack_vector": "phishing"},
        }
    )
    with pytest.raises(RuntimeError, match="daily API cap"):
        tune_mod.run_train_tuning(
            train_path=train_p,
            rules_path=rules_copy,
            rules_lock_path=rules_lock_p,
            prompt_path=prompt_copy,
            analyst_lock_path=analyst_lock_p,
            cache_path=cache_p,
            out_json=out_p,
            iteration=3,
            max_api_calls=4,
            seed=42,
            llm_client=llm_day1,
        )
    # Day 1 hit cap at 4 API calls -> NO partial output file, 4 verdicts cached.
    assert not out_p.exists()
    assert len(cache_p.read_text(encoding="utf-8").splitlines()) == 4

    # Day 2 resumes from cache and finishes remaining borderline URLs cleanly.
    llm_day2 = _FakeAnalystLLM(
        {
            "badlure": {"verdict": "malicious", "reasoning": "Spoofed bulk TLD.", "attack_vector": "phishing"},
            "oksitee": {"verdict": "malicious", "reasoning": "False positive test.", "attack_vector": "phishing"},
        }
    )
    res = tune_mod.run_train_tuning(
        train_path=train_p,
        rules_path=rules_copy,
        rules_lock_path=rules_lock_p,
        prompt_path=prompt_copy,
        analyst_lock_path=analyst_lock_p,
        cache_path=cache_p,
        out_json=out_p,
        iteration=3,
        max_api_calls=480,
        seed=42,
        freeze=True,
        llm_client=llm_day2,
    )
    assert out_p.exists()
    assert res["cache_hits"] == 4
    assert res["api_calls"] == 8
    assert res["band_metrics"]["benign_class"]["fpr"]["cluster_bootstrap_ci_95"] is not None
    assert res["band_metrics"]["uncertain_share"]["overall"]["cluster_bootstrap_ci_95"] is not None
    assert "phishing_db" in res["band_metrics"]["recall_by_source"]
    assert "list_files_sha256" in res["analyst_lock"]

    # Mutating a list file breaks verify_analyst_lock.
    brands_copy = lists_dir / "brands.json"
    brands_copy.write_text(brands_copy.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="list files integrity check failed"):
        verify_analyst_lock(
            prompt_path=prompt_copy,
            lock_path=analyst_lock_p,
            rules_path=rules_copy,
            rules_lock_path=rules_lock_p,
            repo_root=repo,
            verify_git=False,
        )


def test_mocked_429_daily_quota_exit_75_no_traceback_and_retry_attempts_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys
    from types import SimpleNamespace
    from url_analyzer.llm_client import AttemptCapExceededError, GeminiClient

    tune_spec = importlib.util.spec_from_file_location("tune_analyst_quota_mod", _REPO_ROOT / "scripts" / "tune_analyst.py")
    assert tune_spec and tune_spec.loader
    tune_mod = importlib.util.module_from_spec(tune_spec)
    tune_spec.loader.exec_module(tune_mod)
    holdout_mod = _load_eval_analyst_module()

    repo = tmp_path / "repo"
    cfg_dir = repo / "configs"
    lists_dir = cfg_dir / "lists"
    feat_dir = repo / "src" / "url_analyzer"
    prompt_dir = repo / "prompts"
    for d in (cfg_dir, lists_dir, feat_dir, prompt_dir):
        d.mkdir(parents=True)

    rules_copy = cfg_dir / "rules.yaml"
    rules_copy.write_text((_REPO_ROOT / "configs" / "rules.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    feat_copy = feat_dir / "features.py"
    feat_copy.write_text((_REPO_ROOT / "src" / "url_analyzer" / "features.py").read_text(encoding="utf-8"), encoding="utf-8")
    for lf in (_REPO_ROOT / "configs" / "lists").glob("*.json"):
        (lists_dir / lf.name).write_text(lf.read_text(encoding="utf-8"), encoding="utf-8")
    prompt_copy = prompt_dir / "borderline_analyst.md"
    prompt_copy.write_text((_REPO_ROOT / "prompts" / "borderline_analyst.md").read_text(encoding="utf-8"), encoding="utf-8")

    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

    rules_lock_p = cfg_dir / "rules.lock"
    write_rules_lock(rules_copy, rules_lock_p, features_path=feat_copy, lists_dir=lists_dir, repo_root=repo, seed=42)
    subprocess.run(["git", "-C", str(repo), "add", "configs/rules.lock"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "rules lock"], check=True, capture_output=True)

    analyst_lock_p = cfg_dir / "analyst.lock"
    write_analyst_lock(
        prompt_path=prompt_copy,
        lock_path=analyst_lock_p,
        rules_lock_path=rules_lock_p,
        model="fake-gemini",
        repo_root=repo,
        seed=42,
    )
    subprocess.run(["git", "-C", str(repo), "add", "configs/analyst.lock"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "freeze analyst"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "tag", "analyst-v1-frozen"], check=True, capture_output=True)

    # 1. Verify GeminiClient counts retries toward max_total_attempts & detects daily 429 immediately
    monkeypatch.setattr("time.sleep", lambda _secs: None)
    transient_attempts = {"n": 0}

    def _mock_transient_then_ok(**kwargs: Any) -> Any:
        transient_attempts["n"] += 1
        if transient_attempts["n"] <= 2:
            raise RuntimeError("503 UNAVAILABLE temporary error")
        return SimpleNamespace(
            text=json.dumps({"verdict": "malicious", "reasoning": "Spoofed bulk TLD.", "attack_vector": "phishing"}),
            model_version="fake-gemini",
            candidates=[SimpleNamespace(finish_reason="STOP")],
            prompt_feedback=None,
        )

    gc = GeminiClient(api_key="test", model="fake-gemini", min_interval_seconds=0.0, max_retries=4, max_total_attempts=2)
    gc._client = SimpleNamespace(models=SimpleNamespace(generate_content=_mock_transient_then_ok))
    with pytest.raises(AttemptCapExceededError):
        gc.generate(system_prompt="sys", user_prompt="usr")
    assert gc.attempts == 2  # both retry attempts counted against cap=2

    # 2. Prepare synthetic train / test / pool datasets with 3 borderline train URLs & 3 borderline holdout URLs
    train_rows = []
    for i in range(6):
        c = chr(97 + i)
        train_rows.append({"url": f"hxxp://185[.]232[.]205[.]{10+i}:{8000+i}/b{c}/a[.]arm", "label": 1, "source": "threatview", "registered_domain": f"185[.]232[.]205[.]{10+i}"})
        train_rows.append({"url": f"hxxps://goodsite{c}[.]org/page/{c}", "label": 0, "source": "commoncrawl_cdx", "registered_domain": f"goodsite{c}[.]org"})
    # Exactly 3 borderline URLs in train
    train_rows.extend(
        [
            {"url": "hxxps://bad-one[.]xyz/login", "label": 1, "source": "phishing_db", "registered_domain": "bad-one[.]xyz"},
            {"url": "hxxps://bad-two[.]xyz/signin", "label": 1, "source": "phishing_db", "registered_domain": "bad-two[.]xyz"},
            {"url": "hxxps://ok-three[.]xyz/news", "label": 0, "source": "commoncrawl_cdx", "registered_domain": "ok-three[.]xyz"},
        ]
    )
    test_rows = [
        {"url": "hxxps://hold-a[.]xyz/login", "label": 1, "source": "phishing_db", "registered_domain": "hold-a[.]xyz"},
        {"url": "hxxps://hold-b[.]xyz/verify", "label": 1, "source": "phishing_db", "registered_domain": "hold-b[.]xyz"},
        {"url": "hxxps://good[.]example[.]org/home", "label": 0, "source": "commoncrawl_cdx", "registered_domain": "good[.]example[.]org"},
    ]
    pool_rows = [
        {"url": "hxxps://pool-c[.]xyz/career", "label": 0, "source": "commoncrawl_cdx", "registered_domain": "pool-c[.]xyz"},
    ]
    train_p, test_p, pool_p = tmp_path / "train.jsonl", tmp_path / "test.jsonl", tmp_path / "pool.jsonl"
    for p, rows in ((train_p, train_rows), (test_p, test_rows), (pool_p, pool_rows)):
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Mock GeminiClient returning 1 success then daily 429 RESOURCE_EXHAUSTED (PerDay) with retryDelay
    quota_err_msg = (
        "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier "
        "Please retry in 19h11m20s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'retryDelay': '69080s'}]}}"
    )

    def _make_quota_client(succeed_count: int) -> Any:
        state = {"ok_left": succeed_count}

        class _QuotaMockGeminiClient(GeminiClient):
            def __init__(self, **kwargs: Any) -> None:
                super().__init__(api_key="test", model=str(kwargs.get("model") or "fake-gemini"), min_interval_seconds=0.0)

                def _gen_content(**gkw: Any) -> Any:
                    if state["ok_left"] > 0:
                        state["ok_left"] -= 1
                        return SimpleNamespace(
                            text=json.dumps({"verdict": "malicious", "reasoning": "Bulk TLD lure.", "attack_vector": "phishing"}),
                            model_version="fake-gemini",
                            candidates=[SimpleNamespace(finish_reason="STOP")],
                            prompt_feedback=None,
                        )
                    raise RuntimeError(quota_err_msg)

                self._client = SimpleNamespace(models=SimpleNamespace(generate_content=_gen_content))

        return _QuotaMockGeminiClient

    # 3. Test tune_analyst.main() hits mocked 429 after 1 cached verdict -> exits 75, no traceback, no out_json
    tune_cache = tmp_path / "tune_cache.jsonl"
    tune_out = tmp_path / "tune_out.json"
    monkeypatch.setattr(tune_mod, "GeminiClient", _make_quota_client(1))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tune_analyst.py",
            "--train-path", str(train_p),
            "--rules-path", str(rules_copy),
            "--rules-lock-path", str(rules_lock_p),
            "--prompt-path", str(prompt_copy),
            "--analyst-lock-path", str(analyst_lock_p),
            "--cache-path", str(tune_cache),
            "--out-json", str(tune_out),
            "--max-api-calls", "10",
            "--model", "fake-gemini",
        ],
    )
    with pytest.raises(SystemExit) as tune_exit:
        tune_mod.main()
    assert tune_exit.value.code == 75
    assert not tune_out.exists()
    out_txt = capsys.readouterr().out
    assert "Traceback" not in out_txt
    assert "cached=1/3" in out_txt
    assert "missing=2" in out_txt
    assert "69080s" in out_txt
    assert "attempts=2" in out_txt
    assert "cached_verdicts=1" in out_txt

    # 4. Test evaluate_analyst_holdout.main() hits mocked 429 after 2 cached verdicts -> exits 75, no traceback, no out_json
    hold_cache = tmp_path / "hold_cache.jsonl"
    hold_out = tmp_path / "hold_out.json"
    monkeypatch.setattr(holdout_mod, "GeminiClient", _make_quota_client(2))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_analyst_holdout.py",
            "--train-path", str(train_p),
            "--test-path", str(test_p),
            "--pool-path", str(pool_p),
            "--rules-path", str(rules_copy),
            "--rules-lock-path", str(rules_lock_p),
            "--prompt-path", str(prompt_copy),
            "--analyst-lock-path", str(analyst_lock_p),
            "--cache-path", str(hold_cache),
            "--out-json", str(hold_out),
            "--required-tag", "analyst-v1-frozen",
            "--n-boot", "50",
            "--max-api-calls", "10",
        ],
    )
    with pytest.raises(SystemExit) as hold_exit:
        holdout_mod.main()
    assert hold_exit.value.code == 75
    assert not hold_out.exists()
    hold_txt = capsys.readouterr().out
    assert "Traceback" not in hold_txt
    assert "cached=2/3" in hold_txt
    assert "missing=1" in hold_txt
    assert "69080s" in hold_txt
    assert "attempts=3" in hold_txt
    assert "cached_verdicts=2" in hold_txt
