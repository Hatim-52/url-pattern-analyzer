# Changelog

All frozen rule-set versions and pre-holdout policy adjustments are documented here.

## v2 (`rules-v2-frozen`) - 2026-11-30
- **Policy change (`suspicious_tld` weight `70` -> `45`):** Enforced the pre-declared policy that no rule with thin or popularity-biased benign evidence may reach `flag_threshold` (`70`) alone. On `train.jsonl`, `v1` suffered `6` benign false positives (`0.63%`, cluster-bootstrap 95% CI `[0.00%, 1.82%]`) concentrated in `2` `.xyz`/`.live` registered domains (`rollserver[.]xyz`, `urshort[.]live`) where Tranco/Common Crawl benign sampling under-represents legitimate niche gTLDs; lowering `suspicious_tld` to `45` moves single-TLD hits to the `[40, 70)` borderline band and requires a corroborating lexical signal to flag, reducing train benign FPR at `score >= 70` from `0.63%` (`6/945`) to `0.00%` (`0/945`).
- **List externalization & comprehensive integrity lock (`rules.lock` v2):** Moved brand, suspicious-TLD, and credential-lure keyword lists into `configs/lists/*.json` and extended `configs/rules.lock` to hash `configs/rules.yaml`, `src/url_analyzer/features.py`, all `configs/lists/*` files, thresholds (`flag_threshold`, `borderline_low`, `borderline_high`), `seed`, and the bound `git_commit`.

## v1 - 2026-11-30
- Initial frozen Phase 5 declarative rule set (`11` measured rules + `6` `prior_only` rules, `flag_threshold=70`, `borderline=[40, 70)`, `seed=42`) trained via 5-fold grouped CV (`StratifiedGroupKFold` over joint registered-domain + non-root template + host-shape clusters).
