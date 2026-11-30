# Pre-Registered Phase 6 & Phase 7 Evaluation Plan (`rules-v2-frozen`)

Committed prior to any confirmatory access to `data/processed/test.jsonl` or `data/processed/test_benign_pool.jsonl`.

---

## 1. Frozen System Under Evaluation
- **Rule configuration:** `configs/rules.yaml` (`version: 2`, `seed: 42`, `flag_threshold: 70`, `borderline_low: 40`, `borderline_high: 70`, `suspicious_tld: 45`).
- **Lock verification:** `configs/rules.lock` (`lock_version: 2`) binding SHA-256 hashes of `configs/rules.yaml`, `src/url_analyzer/features.py`, `configs/lists/*.json`, thresholds, `seed`, and git commit.
- **Execution preconditions (`scripts/evaluate_holdout.py`):**
  - Lock verification passes.
  - Working tree is clean (`git status --porcelain` empty).
  - Tag `rules-v2-frozen` points directly to `git rev-parse HEAD`.
  - `reports/holdout_result.json` does not already exist (output is written atomically via temp file + rename only after all sections complete).

---

## 2. Primary Endpoints (Confirmatory, Tier-1 Rule Engine `score >= 70`)
Evaluated using `headline` (`measured` rules only; `full` including `prior_only` rules recorded alongside):
1. **Tier-1 Flag Recall (`TP / (TP + FN)`)** on `data/processed/test.jsonl` (`405` malicious URLs), reported with 95% Wilson CI (and rule-of-three if `events = 0`) plus domain cluster-bootstrap 95% CI when `events > 0`.
2. **Tier-1 Precision (`TP / (TP + FP)`)** on `data/processed/test.jsonl` (`405/405` balanced split), reported with 95% Wilson CI (and domain cluster-bootstrap 95% CI when `FP > 0`).
3. **Tier-1 False Positive Rate (`FP / (FP + TN)`)** across balanced `test.jsonl` (`405` benign), `test_benign_pool.jsonl` (`2,450` benign), and combined holdout benign (`2,855` benign), reported with 95% Wilson CI (for `FP = 0`: Wilson 95% upper bound and rule-of-three upper bound; degenerate `[0, 0]` bootstrap interval omitted).

---

## 3. Secondary & Diagnostic Endpoints
1. **Imbalanced 1:100 Prevalence Precision Range:** Derived analytically via `TPR / (TPR + 100 * FPR)` using point estimates and both 95% Wilson confidence bounds (and rule-of-three bound when `FP = 0`) across balanced test, benign pool, and combined holdout benign. No synthetic class oversampling.
2. **Slice Breakdowns:**
   - Per malicious source (`openphish`, `phishing_db`, `threatview`) with Wilson 95% CIs.
   - Per benign stratum (`commoncrawl_cdx` HTML, `commoncrawl_cdx_platform`, `commoncrawl_cdx_files`) with Wilson 95% CIs.
   - Root (`path_template == "/"`) vs non-root (`!= "/"`) recall and FPR.
   - Campaign-sensitivity recall excluding top-5 / top-10 joint clusters, multi-URL clusters, and top-5 non-root templates.
3. **Rule Diagnostics:** Leave-one-rule-out ablation at `flag_threshold`, TP attribution share (and coarse-only `{suspicious_tld, ip_host_or_nondefault_port}` share), and top-10 defanged false positives / false negatives.
4. **Train-Fitted Baselines:** Standard L1 logistic regression (`std_l1_logreg`) and shallow decision tree (`shallow_decision_tree`, `max_depth=3`) fitted exclusively on `train.jsonl` with OOF-calibrated `FPR <= 1%` thresholds, evaluated once on the same holdout splits.
5. **Phase 7 Escalation Volume:** Count of holdout URLs falling in the `[40, 70)` borderline band (`test_malicious`, `test_benign`, `benign_pool`, per source, per stratum).

---

## 4. Exploratory Post-Holdout Policy
- `reports/holdout_result.json` produced at `rules-v2-frozen` is the **single confirmatory holdout evaluation**.
- Any subsequent change to `configs/rules.yaml`, `src/url_analyzer/features.py`, `configs/lists/*`, or thresholds after inspecting holdout results **creates a new version (`v3`, `v4`, ...) documented in `CHANGELOG.md`**, using train OOF error summaries only (`docs/tuning_prompt.md`), and **every resulting holdout metric MUST be labeled `exploratory`**.

---

## 5. Phase 7 Tier-2 Analyst Prompt Discipline
- The Phase 7 LLM analyst prompt (for reviewing `[40, 70)` borderline URLs) must be **developed and tuned exclusively on `train.jsonl` borderline URLs (`score` in `[40, 70)`)**, never on holdout borderline URLs.
- Before Phase 7 execution, the finalized prompt file and model/schema configuration must be **frozen with a SHA-256 hash in a lockfile** and committed to git, then **run once on the holdout `[40, 70)` borderline URLs**.
