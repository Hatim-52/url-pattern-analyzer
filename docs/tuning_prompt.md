# Exploratory Rule-Tuning Prompt Template (Post-Holdout / Next Version)

Use this prompt **only** after creating a new rule version branch/increment. It enforces strict train-only iteration and prevents holdout leakage or post-hoc test overfitting.

---

## Versioning & Holdout Policy (Mandatory)

1. **Train-Only Evidence Rule:** Paste **only aggregated train out-of-fold (OOF) error summaries** broken down by rule ID, feature name, benign stratum, and malicious source. **NEVER** include raw URLs from `data/processed/test.jsonl`, `data/processed/test_benign_pool.jsonl`, or `reports/holdout_result.json` (`top_false_positives` / `top_false_negatives`).
2. **Version Increment & Lock Update:** Any change to `configs/rules.yaml`, `src/url_analyzer/features.py`, `configs/lists/*`, thresholds, or `seed` **creates a new version** (`v3`, `v4`, ...), requires a rationale entry in `CHANGELOG.md`, and must be re-frozen into a new `configs/rules.lock` + git tag before running evaluation.
3. **Exploratory-Only Labeling:** `rules-v2-frozen` was the single confirmatory holdout test. **All test-split metrics produced by any rule version after `rules-v2-frozen` MUST be labeled `exploratory` in every report, table, and README**, never confirmatory.

---

## Copy-Paste Prompt Template

```text
SYSTEM / TASK:
You are iterating on an explainable lexical URL rule engine. Propose minimal,
mechanism-based rule weight, combination, or threshold adjustments starting from
rules version <CURRENT_VERSION> to target <NEXT_VERSION>.

HARD CONSTRAINTS (MUST OBEY ALL):
1. EVIDENCE SCOPE: Rely solely on the train OOF aggregate statistics below (grouped by
   rule, feature, benign stratum, and malicious source). Never request or inspect raw
   test URLs or holdout per-URL errors.
2. POSITIVE-ONLY SCORING: No negative weights and no allowlist/mitigating rules
   (never use https, URL length, path depth, mixed case, domain rank, or popularity).
3. NO STANDALONE CONTINUOUS METRICS: Length, digit/hyphen ratio, Shannon entropy, and
   edit distance may only appear inside corroborated composite rules.
4. PRE-DECLARED THIN-EVIDENCE POLICY: No rule whose benign evidence is thin,
   domain-concentrated, or popularity-biased (e.g., TLD heuristics or small lists) may
   reach flag_threshold (<FLAG_THRESHOLD>) on its own; require corroboration.
5. NO TOKEN CHERRY-PICKING: Never add or drop individual domains/tokens from brand, TLD,
   or keyword lists just to silence specific false positives. Lists may only change
   via principled, class-wide boundary rules.
6. EXPLORATORY DISCIPLINE: Acknowledge in every proposal that producing <NEXT_VERSION>
   requires a CHANGELOG.md entry, re-freezing configs/rules.lock, and labeling all
   subsequent holdout metrics strictly as EXPLORATORY.

CURRENT FROZEN CONFIGURATION SUMMARY:
- Version: <CURRENT_VERSION> (seed=<SEED>, flag_threshold=<FLAG_THRESHOLD>, borderline=[<BD_LOW>, <BD_HIGH>))
- Measured rules & weights:
  <MEASURED_RULES_AND_WEIGHTS_TABLE>
- Prior-only rules & weights (excluded from headline score):
  <PRIOR_ONLY_RULES_AND_WEIGHTS_TABLE>

TRAIN OOF AGGREGATE DIAGNOSTICS (NO TEST DATA):
1. Overall OOF Metrics + 95% CIs (Wilson & domain cluster-bootstrap):
   <TRAIN_OOF_METRICS_SUMMARY>

2. Leave-One-Rule-Out (LORO) Ablation on Train OOF:
   <TRAIN_OOF_LORO_TABLE>

3. Rule Attribution on Flagged Malicious URLs & Benign FPs (Aggregated by Rule / Feature / Domain Count):
   - Per-rule TP share & coarse-only detection share:
     <TRAIN_TP_ATTRIBUTION_SUMMARY>
   - Feature/rule breakdown of train benign false positives & borderline benign strata:
     <TRAIN_FP_AND_BORDERLINE_FEATURE_SUMMARY>

4. Unflagged Malicious Summary (Aggregated by Source & Triggered Features Only):
   <TRAIN_FN_AGGREGATE_BY_SOURCE_AND_FEATURE>

REQUESTED OUTPUT FORMAT (JSON ONLY):
{
  "target_version": "<NEXT_VERSION>",
  "exploratory_only": true,
  "proposed_changes": [
    {
      "rule_id": "...",
      "action": "adjust_weight | add_corroborated_composite | disable | refine_feature_boundary",
      "old_weight": 0,
      "new_weight": 0,
      "attack_mechanism": "...",
      "evidence_from_train_oof": "...",
      "benign_false_positive_risk": "...",
      "passes_thin_evidence_policy": true
    }
  ],
  "changelog_draft": "...",
  "verification_plan": [
    "Re-run train grouped CV and inspect cluster-bootstrap FPR CI",
    "Verify pytest passes",
    "Increment version in rules.yaml, update CHANGELOG.md, freeze rules.lock, label holdout runs EXPLORATORY"
  ]
}
```
