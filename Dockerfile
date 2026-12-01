FROM python:3.11-slim

ARG GIT_COMMIT=unknown

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TLDEXTRACT_CACHE=/opt/tldextract_cache \
    APP_GIT_COMMIT=${GIT_COMMIT} \
    ENABLE_ANALYST=0 \
    ANALYST_DAILY_CAP=50 \
    PORT=8000

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Bundle offline tldextract PSL snapshot cleanly without network calls
RUN mkdir -p /opt/tldextract_cache && \
    python -c "import tldextract; tldextract.TLDExtract(suffix_list_urls=(), cache_dir='/opt/tldextract_cache', include_psl_private_domains=True)('example.pages.dev')"

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY prompts/ ./prompts/

# Non-editable install so url-analyzer console script is installed on PATH,
# and link /usr/local/lib/python3.11/configs -> /app/configs so features.py locates configs/lists cleanly
RUN pip install --no-cache-dir --no-deps . && \
    ln -s /app/configs /usr/local/lib/python3.11/configs

# Fail the build if any required config, list file, prompt, lock, or console script is missing/invalid
RUN python -c "from pathlib import Path; import shutil; \
    required = [ \
        'configs/rules.yaml', \
        'configs/rules.lock', \
        'configs/lists/brands.json', \
        'configs/lists/credential_lure_keywords.json', \
        'configs/lists/suspicious_tlds.json', \
        'src/url_analyzer/features.py', \
        'prompts/borderline_analyst.md', \
    ]; \
    missing = [p for p in required if not Path(p).is_file()]; \
    assert not missing, f'Missing required files in image: {missing}'; \
    assert shutil.which('url-analyzer'), 'url-analyzer console script not installed'; \
    from url_analyzer.rule_engine import verify_rules_lock; \
    verify_rules_lock(Path('configs/rules.yaml'), Path('configs/rules.lock'), check_git=False); \
    print('Image config, package, and lock verification passed.')"

# Non-root user; pass GEMINI_API_KEY and ENABLE_ANALYST=1 at runtime with -e (never baked in)
RUN groupadd --system appgroup && \
    useradd --system --gid appgroup --create-home appuser && \
    chown -R appuser:appgroup /app /opt/tldextract_cache

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"]

CMD ["uvicorn", "url_analyzer.api:app", "--host", "0.0.0.0", "--port", "8000"]
