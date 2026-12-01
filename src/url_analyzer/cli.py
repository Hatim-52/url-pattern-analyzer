"""Phase 8 Typer CLI for lexical URL threat analysis (`url-analyzer analyze <url>`)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv

from url_analyzer.analyst import DEFAULT_ANALYST_CACHE_PATH, DEFAULT_ANALYST_PROMPT_PATH
from url_analyzer.service import (
    AnalystDisabledError,
    AnalystProvider,
    DEFAULT_RULES_LOCK_PATH,
    DEFAULT_RULES_PATH,
    URLAnalyzerService,
    build_default_analyst,
)

app = typer.Typer(
    name="url-analyzer",
    no_args_is_help=True,
    help="Lexical malicious URL analyzer (rules-v3-frozen + optional AI triage).",
)


def _create_cli_service(
    *,
    use_analyst: bool,
    injected_analyst: AnalystProvider | None = None,
    rules_path: Path = DEFAULT_RULES_PATH,
    rules_lock_path: Path = DEFAULT_RULES_LOCK_PATH,
) -> URLAnalyzerService:
    analyst: AnalystProvider | None = None
    if use_analyst:
        if injected_analyst is not None:
            analyst = injected_analyst
        else:
            env_file = Path(".env")
            if env_file.exists():
                load_dotenv(env_file)
            cache_p = Path(os.getenv("ANALYST_CACHE_PATH", str(DEFAULT_ANALYST_CACHE_PATH)))
            analyst = build_default_analyst(
                prompt_path=DEFAULT_ANALYST_PROMPT_PATH,
                cache_path=cache_p,
            )
    return URLAnalyzerService.from_locked_configs(
        rules_path=rules_path,
        rules_lock_path=rules_lock_path,
        analyst=analyst,
    )


# Hook point for injecting mocks cleanly in CLI tests.
_ANALYST_FACTORY = _create_cli_service


@app.callback()
def main() -> None:
    """Lexical malicious URL analyzer CLI (never fetches or resolves analyzed URLs)."""


@app.command("analyze")
def analyze_command(
    url: str = typer.Argument(..., help="Target URL (raw or defanged; never fetched over network)."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON output."),
    use_analyst: bool = typer.Option(
        False,
        "--analyst",
        help="Invoke Tier-2 AI analyst (labeled 'AI-generated, unverified').",
    ),
) -> None:
    """Analyze a single URL lexically under rules-v3-frozen."""
    try:
        service = _ANALYST_FACTORY(use_analyst=use_analyst)
        result = service.analyze(url, use_analyst=use_analyst, require_analyst=use_analyst)
    except (ValueError, FileNotFoundError, OSError, AnalystDisabledError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return

    typer.echo(f"URL     : {result.url}")
    typer.echo(f"Score   : {result.score}/100")
    typer.echo(f"Band    : {result.band}")
    typer.echo(f"Rules   : v{result.versions.rules_version} (lock={result.versions.rules_lock_sha256[:12]})")
    if result.triggered_rules:
        typer.echo("Triggered rules:")
        for hit in result.triggered_rules:
            typer.echo(f"  - {hit.id} (+{hit.weight}): {hit.reason}")
    else:
        typer.echo("Triggered rules: none")

    if use_analyst and result.analyst is not None:
        typer.echo(f"\nAnalyst ({result.analyst.label}):")
        typer.echo(f"  Verdict       : {result.analyst.verdict}")
        typer.echo(f"  Attack vector : {result.analyst.attack_vector}")
        typer.echo(f"  Reasoning     : {result.analyst.reasoning}")
    if result.analyst_note:
        typer.echo(f"Analyst note    : {result.analyst_note}")


if __name__ == "__main__":
    app()
