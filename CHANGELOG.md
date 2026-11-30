# Changelog

All frozen rule-set versions and policy adjustments are documented here.

## v3 (`rules-v3-frozen`, exploratory post-holdout) - 2026-11-30
- **Motivated by `v2` holdout errors (`reports/holdout_result.json`):** `v3` is an exploratory post-holdout iteration per `docs/evaluation_plan.md`; any holdout evaluation is saved to `reports/exploratory_v3.json` and labeled strictly exploratory.
- **Single-rule `<= 60` cap & explicit conjunction policy:** Enforced in `RulesConfig` (`version >= 3`) that no non-conjunction rule may exceed `60` or reach `flag_threshold` (`70`) alone; only explicit conjunctions combining `>= 2` independent signals may reach `70+` (`ip_host_payload`: `ip_host` AND `payload_or_nondefault_port`, weight `75`). Reduced `base64_chunk` from `70` to `55`.
- **Split `ip_host_or_nondefault_port` (`75`):** Replaced the `any` rule with `ip_host` (`50`, public IP literal), weak `nondefault_port_on_hostname` (`15`, non-standard port on a domain hostname — eliminating `7` benign non-default-port FPs seen in `v2`), and explicit conjunction `ip_host_payload` (`75`).
- **`brand_typosquat` length floor (`>= 6`):** Required both registered-domain label/piece length `>= 6` and brand stem length `>= 6` (`weight: 45`), removing short 5-letter collisions (`dream[.]jp` vs `steam`) while keeping `15/17` train malicious typosquats (`0` train benign FPs).
- **Complete error audit saving:** Removed the `limit=10` truncation in holdout reports so ALL false positives and ALL false negatives are persisted.

## v2 (`rules-v2-frozen`, confirmatory) - 2026-11-30
- **Policy change (`suspicious_tld` weight `70` -> `45`):** Enforced the pre-declared policy that no rule with thin or popularity-biased benign evidence may reach `flag_threshold` (`70`) alone. On `train.jsonl`, `v1` suffered `6` benign false positives (`0.63%`, cluster-bootstrap 95% CI `[0.00%, 1.82%]`) concentrated in `2` `.xyz`/`.live` registered domains (`rollserver[.]xyz`, `urshort[.]live`) where Tranco/Common Crawl benign sampling under-represents legitimate niche gTLDs; lowering `suspicious_tld` to `45` moves single-TLD hits to the `[40, 70)` borderline band and requires a corroborating lexical signal to flag, reducing train benign FPR at `score >= 70` from `0.63%` (`6/945`) to `0.00%` (`0/945`).
- **List externalization & comprehensive integrity lock (`rules.lock` v2):** Moved brand, suspicious-TLD, and credential-lure keyword lists into `configs/lists/*.json` and extended `configs/rules.lock` to hash `configs/rules.yaml`, `src/url_analyzer/features.py`, all `configs/lists/*` files, thresholds (`flag_threshold`, `borderline_low`, `borderline_high`), `seed`, and the bound `git_commit`.

## v1 - 2026-11-30
- Initial frozen Phase 5 declarative rule set (`11` measured rules + `6` `prior_only` rules, `flag_threshold=70`, `borderline=[40, 70)`, `seed=42`) trained via 5-fold grouped CV (`StratifiedGroupKFold` over joint registered-domain + non-root template + host-shape clusters).
