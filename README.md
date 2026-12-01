# Malicious URL Pattern Analyzer

Lexical-only URL threat analyzer combining deterministic `rules-v3-frozen` scoring with an optional, gated Tier-2 LLM analyst (`AI-generated, unverified`).

> **Security Note:** This tool performs **lexical URL analysis only**. It never fetches, resolves DNS for, or connects to analyzed URLs. All stored, logged, and returned URLs are defanged (`hxxp://`, `[.]`).

## Installation
```bash
python -m pip install -e ".[dev]"
```

## CLI Usage
```bash
# Deterministic rules-v3-frozen analysis only (zero network calls)
url-analyzer analyze "https://example.org/docs/guide"
url-analyzer analyze "http://198.51.100.12:8080/bins/bot.arm7" --json

# Optional Tier-2 AI analyst (requires GEMINI_API_KEY; labeled "AI-generated, unverified")
url-analyzer analyze "https://suspicious-lure.xyz/login" --analyst
```

## FastAPI Server
```bash
# Default: rules-only mode (analyst disabled)
uvicorn url_analyzer.api:app --host 127.0.0.1 --port 8000

# Enable Tier-2 AI analyst explicitly at runtime
ENABLE_ANALYST=1 GEMINI_API_KEY=your-key uvicorn url_analyzer.api:app --host 127.0.0.1 --port 8000
```
Routes:
- `GET /health`: returns service status and `rules.lock` / `analyst.lock` SHA-256 hashes.
- `POST /analyze` with `{"url": "https://..."}`: returns `{url, score, band, triggered_rules, analyst, versions}` (`band` in `clear | borderline | flagged`, per-IP rate limited).

## Docker Usage
```bash
docker build -t url-pattern-analyzer .

# Rules-only (no secrets needed)
docker run -p 8000:8000 url-pattern-analyzer

# Optional analyst enabled via runtime env vars (never baked into image)
docker run -p 8000:8000 -e ENABLE_ANALYST=1 -e GEMINI_API_KEY="$GEMINI_API_KEY" url-pattern-analyzer
```

## Offline Tests
```bash
python -m pytest -v
```

## Deployment Notes
- **Intended scope:** Local or internal-network use only; this service has **no built-in authentication** (`no auth`) and should not be exposed directly to untrusted public traffic without an authenticating gateway.
- **Per-IP rate limiting:** Both `/analyze` (`60` requests / `60s` default) and analyst-invoking borderline requests (`10` requests / `60s` default) use an in-memory sliding-window per-IP rate limiter. State is per-process, resets on container/process restart, and is not shared across multiple worker processes.
- **`X-Forwarded-For` not trusted:** Rate limiting keys strictly on the direct TCP peer IP (`request.client.host`). Proxy headers such as `X-Forwarded-For` are ignored so clients cannot spoof rate-limit buckets.
- **Advisory analyst & quota:** The Tier-2 AI analyst is advisory only (`"AI-generated, unverified"`), disabled unless `ENABLE_ANALYST=1` and `GEMINI_API_KEY` are set, restricted strictly to `borderline` (`[40, 70)`) URLs, cached in-memory by defanged URL hash, and globally capped via `ANALYST_DAILY_CAP` (default `50`/day; returns `analyst: null` with a quota note rather than failing when reached).
- **Score semantics:** The deterministic `score` (`0`–`100`) is an **additive lexical risk score**, **not** a calibrated probability.

*(Full methodology, evaluation results, and architecture write-up will be finalized in Phase 9.)*
