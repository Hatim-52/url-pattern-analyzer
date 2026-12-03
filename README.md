# Malicious URL Pattern Analyzer

A lexical (string-only) malicious-URL detector built to be **explainable and honestly evaluated**.
An LLM proposes attack-pattern *hypotheses*; I turn the ones that survive validation into a
hand-built feature extractor and a weighted YAML rule engine; a second, optional LLM layer
gives a labelled second opinion on borderline URLs. Nothing in this project ever fetches or
visits a URL.

> **Read this first.** The headline numbers below are modest on purpose. They come from a
> held-out set with real benign URLs, domain-level leakage controls and frozen, hash-locked
> configurations. Rows marked *exploratory* were shaped after I saw hold-out errors and should
> not be read as confirmatory.

## Headline results

Hold-out: **405 malicious** and **2,855 benign** URLs (405 benign in the balanced test set + 2,450 in a
benign-only pool). All intervals are 95% Wilson unless noted. "Precision at 1:100" assumes one
malicious URL per 100 benign and is computed from recall and FPR (no synthetic data).

| System | Status | Recall | FPR (combined) | Precision at 1:100 |
|---|---|---|---|---|
| Tier 1 rules, `rules-v2-frozen` | **confirmatory** (single-shot) | 12.8% (52/405) [9.9, 16.5] | 0.46% (13/2,855) [0.27, 0.78] | 22.0% [11.3, 38.2] |
| Tier 1 rules, `rules-v3-frozen` | exploratory (fixes motivated by v2 errors) | 9.9% (40/405) [7.3, 13.2] | 0.21% (6/2,855) [0.10, 0.46] | 32.0% [13.8, 57.8] |
| **Tier 1 v3 + LLM analyst on borderline URLs** | exploratory (analyst protocol written before the run) | **33.3% (135/405) [28.9, 38.1]** | **0.39% (11/2,855) [0.22, 0.69]** | **46.4% [29.6, 63.9]** |
| L1 logistic regression, same features | baseline (train-fitted) | 31.6% [27.3, 36.3] | 0.74% [0.48, 1.12] | 30.1% [19.6, 43.0] |
| Depth-3 decision tree, same features | baseline (train-fitted) | 28.2% [24.0, 33.0] | 0.53% [0.32, 0.87] | 34.9% [21.7, 50.7] |

How to read it:

- The combined system matches the logistic regression's recall with a lower point-estimate FPR,
  but the FPR intervals overlap, so this is **not** a statistically significant win. The
  practical advantage is explainability: every flag carries rule reasons, and the analyst is
  optional, labelled and advisory.
- The cluster-bootstrap (by registered domain) 95% interval for the combined FPR is
  [0.11%, 0.77%]. The 11 false positives come from only **8 registered domains**.
- Tier 1 alone is a *high-precision, low-recall* filter. Most of the recall gain comes from the
  analyst, which decides only URLs whose rule score is in the borderline band [40, 70).

### Tier 2: LLM analyst on the borderline band [40, 70)

Model: `gemini-3.5-flash-lite`. The analyst returns `malicious`, `benign` or `uncertain`;
`uncertain` is never counted as a flag.

| Band | URLs | Malicious precision | Malicious recall | Uncertain |
|---|---|---|---|---|
| Train (prompt tuned here, 3 iterations) | 389 (338 mal / 51 ben) | 189/190 (99.5%) | 55.9% | 44.7% |
| **Hold-out (single run)** | 265 (155 mal / 110 ben) | **95/100 (95.0%) [88.8, 97.9]** | **61.3% (95/155) [53.4, 68.6]** | **41.1% [35.4, 47.1]** |

Hold-out band confusion table:

| true \ predicted | malicious | benign | uncertain |
|---|---|---|---|
| malicious (155) | 95 | 0 | 60 |
| benign (110) | 5 | 56 | 49 |

The analyst's false-positive rate on benign band URLs is 5/110 (4.5%, interval roughly 2% to 10%),
which is why it ships as an *advisory* layer, not an automatic block.

### Combined recall by source (hold-out)

| Source | Tier 1 v3 | Tier 1 + analyst |
|---|---|---|
| ThreatView (malware / IoT payloads) | 21.8% (27/124) | 50.0% (62/124) |
| Phishing.Database (brand phishing) | 4.5% (11/247) | 24.7% (61/247) |
| OpenPhish | 5.9% (2/34) | 35.3% (12/34) |

Combined FPR by benign stratum: HTML 0.35% (8/2,255), platform-hosted 0.74% (3/406),
file/download 0% (0/194, upper bound 1.9%).

## Architecture

```mermaid
flowchart TD
    subgraph DATA["Data (offline, defanged at rest)"]
        F1["OpenPhish / ThreatView / Phishing.Database feeds"] --> B["Dedupe, caps per domain, template and host shape"]
        F2["Tranco domains + Common Crawl CDX index (real benign URLs)"] --> B
        B --> S["Joint-cluster split, seed 42"]
        S --> TR["train 1,890"]
        S --> TE["test 810 (405 / 405)"]
        S --> PO["benign pool 2,450"]
    end

    subgraph DISC["Pattern discovery (train only)"]
        TR --> D1["LLM batches: 50 malicious + 50 legitimate, shuffled, source hidden"]
        D1 --> V["Validator: schema, verbatim examples, regex literal checks, no eval"]
        V --> H["Hypotheses (9 kept, 6 rejected in final run)"]
    end

    subgraph T1["Tier 1: deterministic rules"]
        H --> FX["Hand-built feature extractor"]
        FX --> FR["Feature report: coverage, domains, benign hit CIs by stratum"]
        FR --> RE["YAML rule engine, score 0-100, SHA-256 lock"]
    end

    RE -->|"score >= 70"| FL["flagged"]
    RE -->|"score < 40"| CL["clear"]
    RE -->|"40 to 69"| BD["borderline band"]

    subgraph T2["Tier 2: optional analyst"]
        BD --> AN["LLM analyst: untrusted-URL guardrails, schema-validated verdict"]
        AN --> OUT["malicious / benign / uncertain, labelled AI-generated, unverified"]
    end

    TE --> EV["Single-shot hold-out evaluation"]
    PO --> EV
    RE --> EV
    AN --> EV
```

## Data

| Role | Source | Notes |
|---|---|---|
| Malicious | OpenPhish feed, ThreatView high-confidence URL feed, Phishing.Database | Feeds are used as raw lists; URLs are never visited. URLhaus and PhishTank are supported as optional inputs but are not part of the reported results. |
| Benign | Tranco top-1M domains, expanded with real URLs from the Common Crawl CDX index | Strata: HTML pages, pages on free hosting platforms (`*.github.io`, `*.vercel.app`, `*.netlify.app`, `*.web.app`, ...) and file/download URLs |

Size and splits (seed 42): train 1,890 (945 malicious / 945 benign), test 810 (405 / 405),
benign-only pool 2,450.

Controls against leakage and artifacts:

- **Split by joint cluster** of registered domain, normalized path template (digits/hex replaced)
  and host shape; zero overlap on all three between train, test and pool.
- **Caps** of 5 URLs per domain, per path template and per host shape, so one phishing kit or botnet
  cannot dominate a source.
- **Real benign URLs.** My first benign set was synthetic (generated paths); a path-only classifier
  separated it from malicious URLs with AUC 0.93 on template vocabulary alone. I threw it away.
- **Defanged everywhere** (`hxxp://`, `[.]`) in storage, prompts, docs and logs; refanged only in memory.
- **Lowercase before inspecting paths/queries**, because some feeds appear to lowercase entries and
  benign URLs keep their case. Scheme, bare-root, length, letter case and popularity are never used
  as standalone features.
- Raw feeds and Common Crawl responses are not redistributed. Check each feed's terms before reusing.

## Method

1. **LLM pattern discovery (hypotheses only).** Batches of 50 malicious and 50 legitimate defanged
   URLs from the train split; source and campaign names hidden; at most 2 URLs per registered
   domain per batch. The model must return a regex, an `applies_to` slice and a potential false
   positive. A validator (never `eval`) checks schema, that every example appears verbatim in the
   correct section, that the regex matches its own examples, and that it contains no random-looking
   or campaign-specific literals. Final run: 15 proposed, 9 kept, 6 rejected. After consolidation one
   merged pattern remained, and its regex was *worse* than my hand-built rule, so the rules are
   hand-built from the recurring hypotheses.
2. **Feature extractor** (`urllib.parse` + offline `tldextract`): public-IP host, non-default port,
   IP + payload/architecture path, double extensions, percent-encoded 4-byte UTF-8, punycode, `@`/`//`
   tricks, embedded foreign domain, email address in URL, base64 chunk ending in `=`, long hex
   segment, random label on a hosting platform, brand in subdomain/path where the registered domain
   is not the brand, bounded edit-distance typosquats, low-cost TLD category.
3. **Feature report (train only).** For each feature: malicious coverage, distinct malicious domains,
   benign hit rate with Wilson intervals per stratum (HTML / platform / files), per malicious source.
   Features with fewer than 10 malicious domains are marked `prior_only` and kept out of the headline score.
4. **Rule engine.** Rules live in `configs/rules.yaml` (ID, description, weight, human-readable reason).
   Weights come from a non-negative L1 logistic regression under grouped cross-validation, then are
   reviewed by hand. No negative weights and no allowlist rules. Score = min(100, sum of triggered weights);
   a URL is flagged at 70 or above.
5. **Weakness policy (v3).** No single non-conjunction rule may reach the flag threshold alone
   (weights capped at 60); flagging needs two signals or an explicit conjunction rule.
6. **Analyst.** URL, extracted features and triggered rules go to the LLM as untrusted data (delimiters,
   escaped angle brackets, system prompt that forbids following embedded instructions, Pydantic-validated
   JSON, `uncertain` on any failure). The prompt contains no train-set domains or campaign strings
   (enforced by a gate script).

## Evaluation protocol and iteration history

| Step | What happened |
|---|---|
| Dataset audit | Synthetic benign data replaced with real URLs; template and host-shape caps added after finding one campaign making up ~46% of a source |
| Rules v1 (train OOF) | `suspicious_tld` weighted 70 flagged alone; 63% of detections came from two rules |
| Rules v2 (pre-hold-out) | Policy change: thin or popularity-biased evidence cannot flag alone; `suspicious_tld` set to 45; SHA-256 lock + git tag `rules-v2-frozen` |
| Hold-out run 1 | Single shot on the frozen v2: 12.8% recall at 0.46% FPR; found that a non-default-port rule at weight 75 flagged alone (7 of 13 false positives) |
| Rules v3 (exploratory) | Applied the single-rule cap principle, split the port rule, added typosquat length guard; tag `rules-v3-frozen`; test numbers labelled exploratory |
| Analyst prompt | Iterations 1 and 2 are marked superseded; iteration 2 contained train-derived literals, so iteration 3 was scrubbed (recall on the train band fell from 68.6% to 55.9%) and frozen with `analyst.lock` and tag `analyst-v1-frozen` |
| Hold-out run 2 | Analyst evaluated once on the 265 borderline hold-out URLs; the run was resumed from the cache after free-tier quota stops, but it produced one result file |

Pre-registration: the evaluation plan (`docs/evaluation_plan.md`) was committed before each
single-shot run. Numeric predictions were *not* pre-registered.

Lock hashes (SHA-256): rules v2 `46d60e3c…da0fe`, rules v3 `48982b97…28624`, analyst `d78687bc…075c0`.

## What went wrong and what I learned

- **Synthetic benign data silently inflates results.** Its path vocabulary was a fingerprint.
- **A domain split does not stop campaign leakage.** The same kit on 50 domains landed on both sides
  until I normalized path templates and host shapes.
- **Zero false positives on 945 benign URLs is not evidence of a low FPR.** The Wilson upper bound was
  0.4%, and the hold-out FPR was higher (0.46% for v2, from 8 distinct domains).
- **Correlated false positives.** One domain produced 5 of 6 balanced-test false positives, so intervals
  must be computed by registered-domain cluster, not by URL.
- **LLM output is a hypothesis, not a rule.** Its regexes failed their own examples, hard-coded campaign
  slugs and random strings, and altered `hxxp` to `hxxps` in examples. The validator rejected a large share.
- **Entropy and path length did not separate the classes the way intuition suggests.**
  Benign URLs had *higher* mean path entropy in my data.
- **Prompt tuning on a small band overfits.** Removing train-derived hints cost about 13 points of band recall.

## URL attack vectors I learned

All examples are illustrative and defanged.

- **Typosquatting and brand lookalikes.** Single-character edits or inserted characters in a brand
  (`hxxp://steamcommunitiy[.]com`, `hxxp://telegrrm[.]bond`). Detected with bounded edit distance,
  but short labels near short brand names cause false positives, so a length guard is needed.
- **Homograph / IDN attacks.** Visually identical Unicode characters, delivered as punycode
  (`xn--pple-43d[.]example` renders like a brand name) or percent-encoded lookalike text in paths.
  My training data had almost none, so these rules are `prior_only` (unmeasured).
- **Subdomain abuse.** The brand sits where users look, the real domain sits at the end:
  `hxxps://login[.]bank[.]example[.]verify-session[.]top/`. Brand-in-subdomain with a mismatched
  registered domain is a strong signal, but legitimate proxy and tracking domains do the same.
- **Free-hosting and user-content platform abuse.** Phishing on `pages.dev`, `vercel.app`, `netlify.app`,
  `github.io` or storage buckets, usually with a random-looking label and a lure path. Platform
  membership alone says nothing; benign sites use the same platforms.
- **Open redirects and embedded domains.** A trusted host with a redirect parameter pointing elsewhere
  (`hxxps://trusted[.]example/redirect?url=hxxps://evil[.]example/login`), or another registered domain
  placed in the path. Legitimate OAuth and redirect pages look the same lexically, which produced false positives.
- **Encoded payloads and tracking blobs.** Base64 or hex tokens, often embedding the victim's email
  (`hxxps://example[.]test/aW5mb0BleGFtcGxlLmNvbQ==`). A bare "long token" rule is useless; the signal is
  an email or a `=`-terminated base64 chunk.
- **IoT botnet payloads on raw IPs.** Public IP host, non-standard port, architecture-named files or
  `/bins/` paths (`hxxp://203[.]0[.]113[.]10:8080/bins/bot[.]arm7`). This was the single strongest lexical
  signal, and it dominates ThreatView recall. Addresses in the reserved documentation ranges
  (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24) are treated as non-public by design and do not trigger
  the IP rules, so examples with those addresses are illustrative only.
- **What lexical analysis cannot see.** Bare-root URLs (about 35% of malicious test URLs) and compromised
  legitimate sites carry almost no lexical evidence; tier-1 recall on bare roots was 2% or less.

## Limitations

- **Lexical only.** No page content, DNS, WHOIS, certificates or reputation data, by design.
- **Recall is low where it matters.** Brand phishing (Phishing.Database, OpenPhish) is caught at
  roughly 25% to 35% even with the analyst; most of tier 1's detections are ThreatView malware.
- **Small sample.** 405 malicious hold-out URLs; the benign class is dominated by a few domain clusters.
- **Benign data is Tranco/Common Crawl.** This is popularity-biased, so the measured FPR is likely
  optimistic for small or obscure legitimate sites. There are no benign executable-type URLs in the data,
  so the false-positive rate of executable-extension rules is **unmeasured**; `pages.dev` has no benign
  counterpart either.
- **Unverified benign labels in the platform stratum.** Benign means "not in a phishing feed". Three of the
  eight false-positive domains are a family of French-language free-software-download pages on free hosting
  (likely SEO spam), so some false positives may be label noise.
- **Known false-positive patterns.** Brand-like short domain labels, OAuth/redirect URLs, redirect gateways,
  proxy-style domains and long hex tokens on legitimate sites.
- **Feed bias and label noise.** The malicious side is three public feeds, with campaign structure;
  some "malicious" entries are lexically identical to legitimate pages.
- **v3 and the combined system are exploratory.** v3 was motivated by v2's hold-out errors.
- **LLM limits.** The model may have seen public feeds (memorization cannot be ruled out); the analyst abstains
  on about 41% of band URLs; its reasoning text can be wrong and is shown as AI-generated and unverified.
  Free-tier quotas (500 calls per day per model) shaped the workflow; about 15% to 27% of calls needed a retry.
- **Rate limiter and caches** in the API are in-memory and per process; there is no authentication.

## Next steps

- Verify or relabel the platform-hosted benign stratum; add benign executable-type and obscure-site URLs.
- Larger and more diverse malicious data (more sources, time-split evaluation).
- Typosquat detection that scales edit distance with label length and checks confusable characters.
- Lightweight, privacy-safe reputation or certificate signals (explicitly outside the lexical scope).
- A calibrated probability output and a decision-curve analysis at several base rates.
- Compare analyst models and a stricter abstention policy.

## Usage

```bash
pip install .            # or: pip install -e .
python -m url_analyzer.cli analyze "hxxp://176[.]65[.]134[.]5/arm"
python -m url_analyzer.cli analyze "<url>" --json
```

Example output:

```text
URL     : hxxp://176[.]65[.]134[.]5/arm
Score   : 100/100
Band    : flagged
Rules   : v3 (lock=48982b976f8f)
Triggered rules:
  - ip_host_payload (+75): Public IP address serving executable/architecture payload or non-standard service port
  - ip_host (+50): Direct public IP literal host in URL authority
```

The CLI and API accept defanged or normal URLs, never fetch them, log only defanged forms, and output
the score (0-100, an additive risk score, **not** a probability), band (`clear` / `borderline` / `flagged`)
and the triggered rules with reasons.

API:

```bash
uvicorn url_analyzer.api:app --host 127.0.0.1 --port 8000
curl -s localhost:8000/health
curl -s -X POST localhost:8000/analyze -H "content-type: application/json" \
  -d '{"url":"hxxp://176[.]65[.]134[.]5/arm"}'
```

Docker (non-root, offline, no secrets baked in):

```bash
docker build --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t url-pattern-analyzer .
docker run --rm --network none url-pattern-analyzer \
  python -m url_analyzer.cli analyze "hxxp://176[.]65[.]134[.]5/arm"
docker run -d -p 8000:8000 url-pattern-analyzer
```

The analyst is off by default. To enable it (borderline URLs only, capped per day, advisory):
`-e ENABLE_ANALYST=1 -e GEMINI_API_KEY=... -e ANALYST_DAILY_CAP=50`. Never put the key in the image,
the repository or an archive you share.

Deployment notes: local/internal use only, no authentication, in-memory per-IP rate limits, `X-Forwarded-For`
is not trusted.

## Reproducibility and safety

- Git tags: `rules-v2-frozen`, `rules-v3-frozen`, `analyst-v1-frozen`. Locks hash the rules file, feature code,
  list files, thresholds, seed and, for the analyst, prompt, model and schema.
- Single-shot evaluation scripts refuse to run if the lock does not verify, the tree is dirty, the tag is not at
  HEAD, or a result file already exists. Results are in `docs/results/`.
- `data/raw/`, `.env` and caches are git-ignored. Processed splits are defanged.
- The prompt-literal leak check (`scripts/check_prompt_literals.py` and its pytest check) requires the local `data/processed/train.jsonl` dataset (`python scripts/download_data.py`) and skips in pytest when absent.
- Never open the URLs in the data. Do not paste live malicious URLs into chats or commits.

## Project layout

```
src/url_analyzer/   features, rule_engine, discovery, analyst, llm_client, evaluation, service, api, cli
scripts/            download_data, check_dataset_artifacts, discover_patterns, feature_report, train_rules,
                    evaluate_holdout, tune_analyst, evaluate_analyst_holdout
configs/            rules.yaml, rules.lock, analyst.lock, lists/*.json
prompts/            pattern_discovery.md, pattern_consolidation.md, borderline_analyst.md
docs/               evaluation_plan.md, tuning_prompt.md, results/
tests/              unit tests (offline; LLM calls are mocked)
```