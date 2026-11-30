# Malicious URL Pattern Analyzer

Lexical-only URL threat analyzer combining LLM-assisted pattern discovery, a deterministic explainable YAML rule engine, honest held-out evaluation, and an optional LLM triage layer for borderline cases.

> **Security Note:** This tool performs **lexical URL analysis only**. It never fetches, resolves DNS for, or visits analyzed URLs. All stored URLs, prompts, and reports are defanged (`hxxp://`, `[.]`).

## Setup
```bash
python -m pip install -e ".[dev]"
```

## Current Pipeline Commands
- **Data acquisition & domain/template-isolated splitting:**
  ```bash
  python scripts/download_data.py
  ```
- **Train-split artifact & leakage audit (no network):**
  ```bash
  python scripts/check_dataset_artifacts.py
  ```
- **Phase 3 contrastive pattern discovery (dry run / live):**
  ```bash
  python scripts/discover_patterns.py --dry-run
  python scripts/discover_patterns.py --only-batches 1 --skip-consolidation
  ```
- **Run offline test suite:**
  ```bash
  python -m pytest -v
  ```

*(Full architecture diagram, evaluation metrics, attack vectors write-up, and API/CLI docs will be finalized in Phase 9.)*
