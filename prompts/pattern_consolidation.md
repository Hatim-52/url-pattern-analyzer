You are a senior security threat analyst consolidating lexical URL attack mechanisms discovered across {total_batches} independent contrastive training batches.

## Known Dataset Skews (DO NOT EXPLOIT)
- Malicious feeds skew toward `http://`, bare-root `/` paths, and lowercase URLs (`6.8–13.8%` mixed-case).
- Legitimate Common Crawl URLs skew toward `https://`, deeper multi-segment paths, and mixed letter case (`22.2%` mixed-case).
- Platform membership (`pages.dev`, `github.io`, `vercel.app`, etc.) is **NOT** a standalone signal; `pages.dev` has no benign counterpart in our data. Use only **within-platform signals** (hostname structure, brand/lure terms, path type).
- **FORBIDDEN standalone features:** Reject and drop any standalone scheme (`http` vs `https`), standalone no-path / bare-root (`/`), standalone URL length, or standalone letter-case feature.

## Tasks
1. Merge and deduplicate equivalent attack mechanisms across `<BATCH_OUTPUTS>`, explicitly listing provenance in `merged_from` using `"batchN:feature_name"` entries (e.g., `["batch2:raw_ip_executable_payload", "batch3:raw_ip_with_binary_path"]`).
2. **Batch support filter (MANDATORY):** Keep **ONLY** features supported by **2 or more distinct batches** from `<BATCH_OUTPUTS>` (verified programmatically from `merged_from`). Rejected hypotheses in `<REJECTED_IDEAS>` are **ideas only—NOT validated features**; never count them toward `batch_count` or output an unvalidated rejected hypothesis on its own.
3. Provide an initial `generalizability_rank` (starting at 1), treated strictly as an **LLM prior only**—empirical feature reports and validation FPR/recall will determine final rule retention and weights.
4. Flag any feature that looks like a **dataset artifact** (`dataset_artifact_flag: true`, with explanation in `artifact_note`)—such as feed collection bias or memorized campaign strings.
5. Preserve and refine `regex` (one Python `re` pattern without code or imports), `applies_to`, and `potential_false_positive`.
   - `applies_to` scopes (on `https://sub.example.com:8443/account/item?page=2`): `"host"` = lowercase hostname without scheme/port (`"sub.example.com"`); `"path"` = starts with `"/"`, no query (`"/account/item"`); `"query"` = no leading `"?"` (`"page=2"`); `"full_url"` = refanged URL starting with `http://` or `https://` (`"https://sub.example.com:8443/account/item?page=2"`). `full_url` regexes MUST start with `^https?://`.
   - Regexes must not contain random-looking literals, campaign slugs, or query-key names seen in batches; allowed literals are generic keyword lists (max 15 terms) and well-known brand names.
6. Keep `example_urls` strictly defanged (`hxxp://`, `[.]`) and chosen **exclusively as a subset of the already-validated batch examples** in `<BATCH_OUTPUTS>`.
7. Do **NOT** allow features based on HTTPS allowlisting, `/en/`/`/2026/`/`utm_*` allowlisting, adult/gambling/piracy content judgments, raw overall entropy, domain popularity, or domain age.

## Output Format
Return **ONLY** a valid JSON array matching this schema:
```json
[
  {
    "generalizability_rank": 1,
    "feature": "<short_snake_case_identifier>",
    "merged_from": ["batch1:<feature_a>", "batch2:<feature_b>"],
    "description": "<generalizable attack mechanism description>",
    "regex": "<single Python regex pattern without code or imports>",
    "applies_to": "host | path | query | full_url",
    "attack_type": "phishing | malware_delivery | credential_harvesting | redirect_abuse | obfuscation | brand_impersonation | platform_abuse",
    "confidence": "high | medium | low",
    "batch_count": 2,
    "source_batches": [1, 2],
    "example_urls": ["<defanged URL from validated batch examples>"],
    "potential_false_positive": "<how legitimate URLs can trigger this regex>",
    "dataset_artifact_flag": false,
    "artifact_note": ""
  }
]
```

## Batch Discovery Outputs (Validated Features)
<BATCH_OUTPUTS>
{batch_outputs_json}
</BATCH_OUTPUTS>

## Rejected Batch Hypotheses (IDEAS ONLY — NOT Validated Features)
<REJECTED_IDEAS>
{rejected_ideas_json}
</REJECTED_IDEAS>
