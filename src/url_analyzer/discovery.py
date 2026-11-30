"""Phase 3 AI pattern discovery: contrastive batch sampling, prompt rendering, post-validation, and consolidation."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal
from urllib.parse import urlsplit

import regex as safe_regex
from pydantic import BaseModel, Field, ValidationError

from url_analyzer.dataset import extract_group_key, match_hosted_platform, normalize_path_template
from url_analyzer.defang import defang_url, refang_url
from url_analyzer.llm_client import LLMClient, LLMSafetyBlockedError

DEFAULT_DISCOVERY_PROMPT_PATH = Path("prompts/pattern_discovery.md")
DEFAULT_CONSOLIDATION_PROMPT_PATH = Path("prompts/pattern_consolidation.md")

MAX_REGEX_LENGTH = 512
REGEX_TIMEOUT_SECONDS = 0.05
MIN_LITERAL_TOKEN_LEN = 8

# Approved well-known brands & generic URL/security vocabulary (>= 8 chars) permitted in regexes.
# Any >= 8-char literal token mixing letters & digits, or appearing in <= 2 batch URLs outside this set, is rejected.
APPROVED_REGEX_BRANDS: frozenset[str] = frozenset(
    {
        "accounts",
        "activision",
        "adobe",
        "airbnb",
        "alibaba",
        "aliexpress",
        "amazon",
        "americanexpress",
        "apple",
        "atlassian",
        "autodesk",
        "aws",
        "azure",
        "azurewebsites",
        "backblaze",
        "bankofamerica",
        "bankofmontreal",
        "barclays",
        "bestbuy",
        "bigcommerce",
        "binance",
        "bitbucket",
        "bitfinex",
        "blizzard",
        "blockchain",
        "blogspot",
        "bluehost",
        "bnpparibas",
        "booking",
        "braintree",
        "caixabank",
        "canadapost",
        "capitalone",
        "cashapp",
        "chase",
        "chronopost",
        "citibank",
        "citizensbank",
        "cloudflare",
        "cloudfront",
        "coinbase",
        "commerzbank",
        "costco",
        "creditagricole",
        "danske",
        "desjardins",
        "deutschebank",
        "deutschepost",
        "digitalocean",
        "discord",
        "discover",
        "docomo",
        "docusign",
        "dreamhost",
        "dropbox",
        "ebay",
        "electronicarts",
        "epicgames",
        "evernote",
        "expedia",
        "facebook",
        "fastly",
        "fedex",
        "fidelity",
        "firebaseapp",
        "github",
        "gitlab",
        "godaddy",
        "google",
        "googleusercontent",
        "hellosign",
        "herokuapp",
        "homedepot",
        "hostgator",
        "hotmail",
        "hsbc",
        "hubspot",
        "huntington",
        "icloud",
        "instagram",
        "jpmorgan",
        "kraken",
        "laposte",
        "ledger",
        "linkedin",
        "lloyds",
        "mailchimp",
        "mailgun",
        "mastercard",
        "mediafire",
        "mercadolibre",
        "mercadopago",
        "metamask",
        "microsoft",
        "minecraft",
        "moneygram",
        "morganstanley",
        "namecheap",
        "nationalbank",
        "natwest",
        "navyfederal",
        "neteller",
        "netflix",
        "netlify",
        "nintendo",
        "nordea",
        "okta",
        "onedrive",
        "opensea",
        "oracle",
        "outlook",
        "pages",
        "pandadoc",
        "paypal",
        "paysafecard",
        "pinterest",
        "playstation",
        "postmark",
        "protonmail",
        "quickbooks",
        "rabobank",
        "rackspace",
        "rakuten",
        "rbcroyalbank",
        "regionsbank",
        "revolut",
        "riotgames",
        "roblox",
        "rockstargames",
        "royalmail",
        "salesforce",
        "santander",
        "schwab",
        "scotiabank",
        "scotiaonline",
        "sendgrid",
        "servicenow",
        "sharepoint",
        "shopify",
        "snapchat",
        "societegenerale",
        "softbank",
        "spotify",
        "square",
        "squarespace",
        "starlingbank",
        "steam",
        "steampowered",
        "stripe",
        "synchrony",
        "tangerine",
        "tangerinebank",
        "tdcanada",
        "telegram",
        "telefonica",
        "tmobile",
        "transferwise",
        "trezor",
        "trustwallet",
        "tutanota",
        "twilio",
        "twitch",
        "ubisoft",
        "unicredit",
        "uniswap",
        "usbank",
        "usps",
        "vanguard",
        "venmo",
        "vercel",
        "verizon",
        "vodafone",
        "walmart",
        "webflow",
        "wellsfargo",
        "westernunion",
        "wetransfer",
        "whatsapp",
        "woocommerce",
        "wordpress",
        "workday",
        "workers",
        "worldpay",
        "yahoo",
        "youtube",
        "zendesk",
    }
)
APPROVED_REGEX_KEYWORDS: frozenset[str] = frozenset(
    {
        "account",
        "accounts",
        "activate",
        "activation",
        "admin",
        "administration",
        "archive",
        "archives",
        "auth",
        "authenticate",
        "authentication",
        "authorize",
        "authorization",
        "banking",
        "billing",
        "binaries",
        "binary",
        "callback",
        "challenge",
        "checkout",
        "client",
        "confirm",
        "confirmation",
        "connect",
        "credential",
        "credentials",
        "customer",
        "dashboard",
        "delivery",
        "directory",
        "document",
        "documents",
        "download",
        "downloads",
        "encoding",
        "enrollment",
        "enterprise",
        "exchange",
        "executable",
        "executables",
        "favicon",
        "financial",
        "firmware",
        "identity",
        "index",
        "install",
        "installer",
        "invoice",
        "invoices",
        "javascript",
        "landing",
        "location",
        "login",
        "logon",
        "mailbox",
        "malware",
        "manage",
        "management",
        "message",
        "messages",
        "oauth",
        "openid",
        "order",
        "orders",
        "package",
        "password",
        "passwords",
        "payload",
        "payloads",
        "payment",
        "payments",
        "personal",
        "phishing",
        "portal",
        "powershell",
        "private",
        "profile",
        "recovery",
        "redirect",
        "refresh",
        "register",
        "registration",
        "request",
        "reset",
        "resolve",
        "restore",
        "reward",
        "rewards",
        "routing",
        "security",
        "service",
        "services",
        "session",
        "settings",
        "signin",
        "signon",
        "signup",
        "statement",
        "storage",
        "submit",
        "support",
        "suspend",
        "suspended",
        "system",
        "ticket",
        "token",
        "tokens",
        "tracking",
        "transaction",
        "transfer",
        "unlock",
        "update",
        "upgrade",
        "upload",
        "user",
        "username",
        "validate",
        "validation",
        "vbscript",
        "verification",
        "verify",
        "wallet",
        "webmail",
        "workspace",
    }
)
APPROVED_REGEX_TOKENS: frozenset[str] = APPROVED_REGEX_BRANDS | APPROVED_REGEX_KEYWORDS

_UNDEFANGED_SCHEME_RE = re.compile(r"^(https?|ftps?)://", re.IGNORECASE)
_MERGED_FROM_BATCH_RE = re.compile(r"^batch(\d+)\s*:", re.IGNORECASE)
_ADULT_URL_FILTER_RE = re.compile(
    r"(?<![a-z0-9])(porn|porno|sex|milf|xxx|nsfw|nude|hentai|erotic|camgirl|escort|fetish|xvideos?|xnxx|brazzers?|onlyfans)(?![a-z0-9])",
    re.IGNORECASE,
)

AppliesToLiteral = Literal["host", "path", "query", "full_url"]
AttackTypeLiteral = Literal[
    "phishing",
    "malware_delivery",
    "credential_harvesting",
    "redirect_abuse",
    "obfuscation",
    "brand_impersonation",
    "platform_abuse",
]


class DiscoveredPattern(BaseModel):
    """Schema for a single pattern returned by a discovery batch."""

    feature: str = Field(min_length=2)
    description: str = Field(min_length=10)
    regex: str = Field(min_length=2, max_length=MAX_REGEX_LENGTH)
    applies_to: AppliesToLiteral
    example_urls: list[str] = Field(min_length=1)
    attack_type: AttackTypeLiteral
    confidence: str = Field(pattern="^(high|medium|low)$")
    potential_false_positive: str = Field(min_length=10)


class ConsolidatedPattern(BaseModel):
    """Schema for a consolidated pattern appearing in 2+ batches.

    Note: ``generalizability_rank`` is treated strictly as an LLM prior; empirical
    validation metrics determine final rule selection and weights.
    """

    generalizability_rank: int = Field(ge=1)
    feature: str = Field(min_length=2)
    merged_from: list[str] = Field(min_length=2)
    description: str = Field(min_length=10)
    regex: str = Field(min_length=2, max_length=MAX_REGEX_LENGTH)
    applies_to: AppliesToLiteral
    attack_type: AttackTypeLiteral
    confidence: str = Field(pattern="^(high|medium|low)$")
    batch_count: int = Field(ge=2)
    source_batches: list[int] = Field(min_length=2)
    example_urls: list[str] = Field(min_length=1)
    potential_false_positive: str = Field(min_length=10)
    dataset_artifact_flag: bool = False
    artifact_note: str = ""


@dataclass(frozen=True)
class DiscoveryBatch:
    """Disjoint, labeled-section contrastive 50/50 URL batch sampled strictly from train.jsonl."""

    batch_index: int
    malicious_urls: list[str]  # Escaped, defanged URLs; zero source metadata
    benign_urls: list[str]  # Escaped, defanged URLs; zero source metadata
    max_template_count: int
    max_domain_count: int


def escape_prompt_url(url: str) -> str:
    """Defang URL and escape < and > so untrusted URLs cannot break prompt XML delimiters."""
    defanged = defang_url(url)
    return defanged.replace("<", "%3C").replace(">", "%3E")


def is_strictly_defanged(url: str) -> bool:
    """Return True if URL has no active http/https/ftp scheme and no undefanged dots."""
    if not url or _UNDEFANGED_SCHEME_RE.match(url):
        return False
    return url == defang_url(url)


def has_adult_keyword(url: str) -> bool:
    """Detect explicit adult keywords for discovery-batch safety-block fallback only."""
    return bool(_ADULT_URL_FILTER_RE.search(url))


def load_train_only_records(train_path: Path) -> list[dict[str, object]]:
    """Load train.jsonl while explicitly blocking any test-split file."""
    if "test" in train_path.name.lower():
        raise ValueError(f"Refusing to run LLM discovery on non-train file: {train_path}")
    records: list[dict[str, object]] = []
    with train_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def _draw_batch_urls(
    records: list[dict[str, object]],
    *,
    batch_index: int,
    per_class_per_batch: int,
    max_per_template_per_batch: int,
    max_per_domain_per_batch: int,
    seed: int,
    used_urls: set[str],
    exclude_adult: bool = False,
) -> DiscoveryBatch:
    rng = random.Random(seed)
    mal_pool = [r for r in records if int(r["label"]) == 1]
    ben_pool = [r for r in records if int(r["label"]) == 0]
    rng.shuffle(mal_pool)
    rng.shuffle(ben_pool)

    batch_tpl_counts: Counter[str] = Counter()
    batch_dom_counts: Counter[str] = Counter()

    def _draw_class(pool: list[dict[str, object]], needed: int) -> list[str]:
        picked: list[str] = []
        for rec in pool:
            if len(picked) >= needed:
                break
            escaped_url = escape_prompt_url(str(rec["url"]))
            if escaped_url in used_urls:
                continue
            if exclude_adult and has_adult_keyword(escaped_url):
                continue
            tpl = str(rec.get("path_template") or normalize_path_template(escaped_url))
            if batch_tpl_counts[tpl] >= max_per_template_per_batch:
                continue
            dom = str(rec.get("registered_domain") or defang_url(extract_group_key(escaped_url)))
            if batch_dom_counts[dom] >= max_per_domain_per_batch:
                continue
            used_urls.add(escaped_url)
            batch_tpl_counts[tpl] += 1
            batch_dom_counts[dom] += 1
            picked.append(escaped_url)
        if len(picked) < needed:
            raise ValueError(
                f"Insufficient eligible records to form batch {batch_index}: needed {needed}, got {len(picked)}."
            )
        return picked

    mal_urls = _draw_class(mal_pool, per_class_per_batch)
    ben_urls = _draw_class(ben_pool, per_class_per_batch)
    random.Random(f"{seed}:mal:{batch_index}").shuffle(mal_urls)
    random.Random(f"{seed}:ben:{batch_index}").shuffle(ben_urls)
    return DiscoveryBatch(
        batch_index=batch_index,
        malicious_urls=mal_urls,
        benign_urls=ben_urls,
        max_template_count=max(batch_tpl_counts.values()) if batch_tpl_counts else 0,
        max_domain_count=max(batch_dom_counts.values()) if batch_dom_counts else 0,
    )


def build_discovery_batches(
    records: list[dict[str, object]],
    *,
    num_batches: int = 4,
    per_class_per_batch: int = 50,
    max_per_template_per_batch: int = 5,
    max_per_domain_per_batch: int = 2,
    seed: int = 42,
) -> list[DiscoveryBatch]:
    """Sample disjoint contrastive 50/50 batches capped at <=5/template and <=2/domain."""
    used_urls: set[str] = set()
    batches: list[DiscoveryBatch] = []

    for b_idx in range(1, num_batches + 1):
        batches.append(
            _draw_batch_urls(
                records,
                batch_index=b_idx,
                per_class_per_batch=per_class_per_batch,
                max_per_template_per_batch=max_per_template_per_batch,
                max_per_domain_per_batch=max_per_domain_per_batch,
                seed=seed,
                used_urls=used_urls,
                exclude_adult=False,
            )
        )

    all_seen: list[str] = [u for b in batches for u in (*b.malicious_urls, *b.benign_urls)]
    assert len(all_seen) == len(set(all_seen)), "Discovery batches are not disjoint!"
    return batches


def rebuild_batch_without_adult_urls(
    records: list[dict[str, object]],
    *,
    failed_batch: DiscoveryBatch,
    all_other_batches: list[DiscoveryBatch],
    max_per_template_per_batch: int = 5,
    max_per_domain_per_batch: int = 2,
    seed: int = 42,
) -> DiscoveryBatch:
    """Rebuild a single safety-blocked batch without adult-keyword URLs, staying disjoint."""
    used_urls: set[str] = {
        u
        for b in all_other_batches
        if b.batch_index != failed_batch.batch_index
        for u in (*b.malicious_urls, *b.benign_urls)
    }
    return _draw_batch_urls(
        records,
        batch_index=failed_batch.batch_index,
        per_class_per_batch=len(failed_batch.malicious_urls),
        max_per_template_per_batch=max_per_template_per_batch,
        max_per_domain_per_batch=max_per_domain_per_batch,
        seed=seed + 1000 * failed_batch.batch_index,
        used_urls=used_urls,
        exclude_adult=True,
    )


def render_discovery_prompt(
    batch: DiscoveryBatch,
    *,
    total_batches: int = 4,
    template_path: Path = DEFAULT_DISCOVERY_PROMPT_PATH,
) -> str:
    """Render the contrastive discovery prompt for one batch (no source metadata)."""
    template = template_path.read_text(encoding="utf-8")
    mal_lines = "\n".join(f"{idx:03d}. {u}" for idx, u in enumerate(batch.malicious_urls, start=1))
    ben_lines = "\n".join(f"{idx:03d}. {u}" for idx, u in enumerate(batch.benign_urls, start=1))
    return (
        template.replace("{batch_index}", str(batch.batch_index))
        .replace("{total_batches}", str(total_batches))
        .replace("{malicious_count}", str(len(batch.malicious_urls)))
        .replace("{benign_count}", str(len(batch.benign_urls)))
        .replace("{malicious_lines}", mal_lines)
        .replace("{benign_lines}", ben_lines)
    )


def load_rejected_hypotheses_as_ideas(out_dir: Path) -> list[dict[str, object]]:
    """Load rejected_hypotheses.json as slim ideas-only context (excluding unvalidated example URLs)."""
    rej_path = out_dir / "rejected_hypotheses.json"
    if not rej_path.exists():
        return []
    payload = json.loads(rej_path.read_text(encoding="utf-8"))
    ideas: list[dict[str, object]] = []
    for entry in payload.get("hypotheses", []):
        ideas.append(
            {
                "batch_index": entry.get("batch_index"),
                "feature": entry.get("feature", ""),
                "description": entry.get("description", ""),
                "applies_to": entry.get("applies_to", ""),
                "attack_type": entry.get("attack_type", ""),
                "rejection_reason": entry.get("rejection_reason", ""),
                "note": "IDEA ONLY (rejected during batch validation; not a validated feature)",
            }
        )
    return ideas


def render_consolidation_prompt(
    batch_results: list[dict[str, object]],
    *,
    rejected_ideas: list[dict[str, object]] | None = None,
    total_batches: int = 4,
    template_path: Path = DEFAULT_CONSOLIDATION_PROMPT_PATH,
) -> str:
    """Render consolidation prompt passing {batch_index, patterns} plus optional rejected ideas."""
    slim_batches = [
        {
            "batch_index": item["batch_index"],
            "patterns": item["patterns"],
        }
        for item in batch_results
    ]
    template = template_path.read_text(encoding="utf-8")
    return (
        template.replace("{total_batches}", str(total_batches))
        .replace("{batch_outputs_json}", json.dumps(slim_batches, indent=2))
        .replace("{rejected_ideas_json}", json.dumps(rejected_ideas or [], indent=2))
    )


def load_batch_files_for_consolidation(out_dir: Path) -> tuple[list[dict[str, object]], set[str]]:
    """Load saved batch_N.json files from out_dir and collect validated batch example URLs."""
    batch_files = sorted(
        (p for p in out_dir.glob("batch_*.json") if re.fullmatch(r"batch_\d+\.json", p.name)),
        key=lambda p: int(p.stem.split("_", maxsplit=1)[1]),
    )
    if len(batch_files) < 2:
        raise ValueError(f"Need at least 2 saved batch_N.json files in {out_dir} to consolidate.")

    batch_outputs: list[dict[str, object]] = []
    valid_examples: set[str] = set()
    for path in batch_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        patterns = data.get("patterns", [])
        for pat in patterns:
            for u in pat.get("example_urls", []):
                valid_examples.add(str(u))
        batch_outputs.append(
            {
                "batch_index": int(data["batch_index"]),
                "patterns": patterns,
            }
        )
    return batch_outputs, valid_examples


def _execute_consolidation(
    *,
    batch_outputs: list[dict[str, object]],
    validated_example_pool: set[str],
    rejected_ideas: list[dict[str, object]] | None = None,
    total_batches: int,
    out_dir: Path,
    llm_client: LLMClient,
    consolidation_prompt_path: Path,
) -> tuple[list[dict[str, object]], dict[str, object], str]:
    """Run LLM consolidation, save raw & validated JSON, and return summaries."""
    system_msg = "You are a senior security threat analyst. Return strictly valid JSON only."
    consolidation_prompt = render_consolidation_prompt(
        batch_outputs,
        rejected_ideas=rejected_ideas,
        total_batches=total_batches,
        template_path=consolidation_prompt_path,
    )
    cons_res = llm_client.generate(
        system_prompt=system_msg,
        user_prompt=consolidation_prompt,
        response_mime_type="application/json",
        response_schema=list[ConsolidatedPattern],
        temperature=0.2,
    )
    (out_dir / "consolidated_raw.json").write_text(
        json.dumps(
            {
                "model": cons_res.model,
                "prompt_hash": cons_res.prompt_hash,
                "finish_reason": cons_res.finish_reason,
                "raw_text": cons_res.text,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    valid_batch_features = {
        f"batch{int(b['batch_index'])}:{str(p.get('feature', '')).strip().lower()}"
        for b in batch_outputs
        for p in b.get("patterns", [])
        if p.get("feature")
    }
    consolidated, cons_audit = parse_consolidation_response(
        cons_res.text,
        valid_batch_example_urls=validated_example_pool,
        valid_batch_features=valid_batch_features,
    )
    consolidated_dicts = [c.model_dump() for c in consolidated]
    (out_dir / "consolidated_patterns.json").write_text(
        json.dumps(
            {
                "model": cons_res.model,
                "prompt_hash": cons_res.prompt_hash,
                "validation_audit": cons_audit,
                "patterns": consolidated_dicts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return consolidated_dicts, cons_audit, cons_res.model


def run_consolidation_only(
    *,
    out_dir: Path,
    llm_client: LLMClient,
    consolidation_prompt_path: Path = DEFAULT_CONSOLIDATION_PROMPT_PATH,
) -> dict[str, object]:
    """Load batch_N.json files (plus rejected_hypotheses.json as ideas only) and run consolidation."""
    batch_outputs, validated_example_pool = load_batch_files_for_consolidation(out_dir)
    rejected_ideas = load_rejected_hypotheses_as_ideas(out_dir)
    consolidated_dicts, cons_audit, model = _execute_consolidation(
        batch_outputs=batch_outputs,
        validated_example_pool=validated_example_pool,
        rejected_ideas=rejected_ideas,
        total_batches=len(batch_outputs),
        out_dir=out_dir,
        llm_client=llm_client,
        consolidation_prompt_path=consolidation_prompt_path,
    )
    return {
        "dry_run": False,
        "consolidate_only": True,
        "batches_loaded": [b["batch_index"] for b in batch_outputs],
        "rejected_ideas_count": len(rejected_ideas),
        "model": model,
        "consolidated_count": len(consolidated_dicts),
        "consolidation_audit": cons_audit,
        "out_dir": str(out_dir),
    }


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def extract_url_slice(url: str, applies_to: AppliesToLiteral) -> str:
    """Extract the target component from a refanged URL for regex evaluation.

    - ``host``: lowercase hostname only (no scheme, userinfo, or port)
    - ``path``: URL path always starting with ``/`` (no query string)
    - ``query``: query string with no leading ``?``
    - ``full_url``: full refanged URL starting with ``http://`` or ``https://``
    """
    refanged = refang_url(url)
    if applies_to == "full_url":
        return refanged
    parsed = urlsplit(refanged)
    if applies_to == "host":
        return (parsed.hostname or "").lower()
    if applies_to == "path":
        raw_path = parsed.path or "/"
        return raw_path if raw_path.startswith("/") else "/" + raw_path
    if applies_to == "query":
        return parsed.query
    raise ValueError(f"Unsupported applies_to scope: {applies_to}")


def _strip_regex_metasyntax(pattern: str) -> str:
    """Strip regex character classes, escapes, quantifiers, and group headers to isolate literals."""
    out: list[str] = []
    i = 0
    n = len(pattern)
    in_class = False
    class_start = -1
    while i < n:
        ch = pattern[i]
        if ch == "\\" and i + 1 < n:
            nxt = pattern[i + 1]
            if in_class:
                i += 2
                continue
            if nxt in ("p", "P") and i + 2 < n and pattern[i + 2] == "{":
                end = pattern.find("}", i + 3)
                i = (end + 1) if end != -1 else (i + 2)
                out.append(" ")
                continue
            if nxt == "x" and i + 3 < n:
                i += 4
                out.append(" ")
                continue
            if nxt == "u" and i + 5 < n:
                i += 6
                out.append(" ")
                continue
            if nxt == "U" and i + 9 < n:
                i += 10
                out.append(" ")
                continue
            out.append(" ")
            i += 2
            continue
        if not in_class:
            if ch == "[":
                in_class = True
                class_start = i
                out.append(" ")
            else:
                out.append(ch)
        else:
            # Immediate ']' right after '[' or '[^' inside character class is literal, not closing.
            is_leading_close = i == class_start + 1 or (
                i == class_start + 2 and pattern[class_start + 1] == "^"
            )
            if ch == "]" and not is_leading_close:
                in_class = False
                out.append(" ")
        i += 1

    cleaned = "".join(out)
    cleaned = re.sub(r"\(\?P<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\(\?(?:[imsx-]+:|<=|<!|=|!|:|[imsx-]+\))", " ", cleaned)
    cleaned = re.sub(r"\{\s*\d+(?:\s*,\s*\d*)?\s*\}", " ", cleaned)
    return cleaned


def extract_regex_literal_tokens(pattern: str) -> list[str]:
    """Return deduplicated alphanumeric literal tokens (case-preserved) outside regex syntax."""
    cleaned = _strip_regex_metasyntax(pattern)
    seen: set[str] = set()
    tokens: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9]+", cleaned):
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            tokens.append(tok)
    return tokens


def find_disallowed_regex_tokens(
    pattern: str,
    batch_urls: Iterable[str] | None = None,
) -> list[dict[str, object]]:
    """Flag regex literal tokens (>=8 chars) mixing letters+digits or appearing in <=2 batch URLs without approval."""
    refanged_batch = [refang_url(u).lower() for u in batch_urls if u] if batch_urls is not None else None
    rejections: list[dict[str, object]] = []
    for tok in extract_regex_literal_tokens(pattern):
        if len(tok) < MIN_LITERAL_TOKEN_LEN:
            continue
        tok_lower = tok.lower()
        mixes_alnum = any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok)
        if mixes_alnum:
            rejections.append(
                {
                    "token": tok,
                    "reason": "mixes_letters_and_digits",
                }
            )
            continue
        if refanged_batch is not None and tok_lower not in APPROVED_REGEX_TOKENS:
            hit_count = sum(1 for u in refanged_batch if tok_lower in u)
            if hit_count <= 2:
                rejections.append(
                    {
                        "token": tok,
                        "reason": "rare_unapproved_literal",
                        "batch_url_count": hit_count,
                    }
                )
    return rejections


def compile_safe_regex(pattern: str) -> safe_regex.Pattern:
    """Safely compile a regex pattern with length cap and code-injection rejection (never exec/eval)."""
    if len(pattern) > MAX_REGEX_LENGTH:
        raise ValueError(f"regex_exceeds_max_length ({len(pattern)} > {MAX_REGEX_LENGTH})")
    lowered = pattern.lower()
    if "import " in lowered or "re.compile(" in lowered or "eval(" in lowered or "exec(" in lowered:
        raise ValueError("python_code_not_allowed_in_regex")
    return safe_regex.compile(pattern, safe_regex.IGNORECASE)


def safe_regex_matches(
    compiled: safe_regex.Pattern,
    url: str,
    applies_to: AppliesToLiteral,
    *,
    timeout: float = REGEX_TIMEOUT_SECONDS,
) -> bool:
    """Evaluate a compiled regex against a refanged URL slice with C-level timeout protection."""
    target = extract_url_slice(url, applies_to)
    return bool(compiled.search(target, timeout=timeout))


def find_batch_domains_in_regex(pattern: str, batch_urls: Iterable[str]) -> list[str]:
    """Return any registered domains present in the batch that appear literally in the regex."""
    normalized_regex = pattern.replace(r"\.", ".").lower()
    batch_domains = {
        extract_group_key(u)
        for u in batch_urls
        if u
    }
    matched = [
        dom
        for dom in sorted(batch_domains)
        if dom and len(dom) >= 4 and "." in dom and dom in normalized_regex
    ]
    return matched


def validate_discovery_patterns(
    patterns: list[DiscoveredPattern],
    valid_malicious_urls: set[str],
    valid_benign_urls: set[str] | None = None,
) -> tuple[list[DiscoveredPattern], dict[str, object]]:
    """Safely compile & test each pattern's regex, normalize/validate examples, and audit rejections."""
    kept: list[DiscoveredPattern] = []
    dropped_example_details: list[dict[str, str]] = []
    dropped_pattern_details: list[dict[str, str]] = []
    rejected_hypotheses: list[dict[str, object]] = []
    rejected_regex_tokens: list[dict[str, object]] = []
    normalized_by_defang: list[dict[str, str]] = []
    feature_audits: list[dict[str, object]] = []
    benign_set = valid_benign_urls or set()
    all_batch_urls = [*valid_malicious_urls, *benign_set]

    def _record_rejected(
        pat: DiscoveredPattern,
        reason: str,
        *,
        pat_dropped_examples: list[dict[str, str]] | None = None,
        rejected_tokens: list[dict[str, object]] | None = None,
    ) -> None:
        dropped_pattern_details.append({"feature": pat.feature, "reason": reason})
        rejected_hypotheses.append(
            {
                "feature": pat.feature,
                "description": pat.description,
                "regex": pat.regex,
                "applies_to": pat.applies_to,
                "attack_type": pat.attack_type,
                "confidence": pat.confidence,
                "example_urls": [defang_url(u) for u in pat.example_urls],
                "potential_false_positive": pat.potential_false_positive,
                "rejection_reason": reason,
                "dropped_example_urls": pat_dropped_examples or [],
                "rejected_tokens": rejected_tokens or [],
            }
        )

    for pat in patterns:
        try:
            compiled = compile_safe_regex(pat.regex)
        except (safe_regex.error, ValueError) as exc:
            _record_rejected(pat, f"invalid_regex: {exc}")
            continue

        disallowed_tokens = find_disallowed_regex_tokens(pat.regex, batch_urls=all_batch_urls)
        if disallowed_tokens:
            token_summary = ", ".join(f"{d['token']} ({d['reason']})" for d in disallowed_tokens)
            rejected_regex_tokens.append(
                {
                    "feature": pat.feature,
                    "regex": pat.regex,
                    "tokens": disallowed_tokens,
                }
            )
            _record_rejected(
                pat,
                f"disallowed_regex_literal_tokens: {token_summary}",
                rejected_tokens=disallowed_tokens,
            )
            continue

        valid_examples: list[str] = []
        pat_dropped_examples: list[dict[str, str]] = []
        timed_out = False
        for raw_u in pat.example_urls:
            norm_u = defang_url(raw_u)
            if norm_u != raw_u:
                normalized_by_defang.append({"feature": pat.feature, "normalized_url": norm_u})
            if norm_u not in valid_malicious_urls:
                reason = "from_legitimate_section" if norm_u in benign_set else "not_verbatim_in_malicious_section"
                detail = {"feature": pat.feature, "url": norm_u, "reason": reason}
                dropped_example_details.append(detail)
                pat_dropped_examples.append(detail)
                continue
            try:
                matched = safe_regex_matches(compiled, norm_u, pat.applies_to)
            except TimeoutError:
                timed_out = True
                break
            if not matched:
                detail = {"feature": pat.feature, "url": norm_u, "reason": "regex_did_not_match_example"}
                dropped_example_details.append(detail)
                pat_dropped_examples.append(detail)
                continue
            if norm_u not in valid_examples:
                valid_examples.append(norm_u)

        if timed_out:
            _record_rejected(pat, "regex_timeout_on_example", pat_dropped_examples=pat_dropped_examples)
            continue
        if not valid_examples:
            _record_rejected(pat, "no_valid_matching_example_urls", pat_dropped_examples=pat_dropped_examples)
            continue

        early_fp_count = 0
        try:
            for ben_u in benign_set:
                if safe_regex_matches(compiled, ben_u, pat.applies_to):
                    early_fp_count += 1
        except TimeoutError:
            _record_rejected(pat, "regex_timeout_on_benign", pat_dropped_examples=pat_dropped_examples)
            continue

        matched_batch_domains = find_batch_domains_in_regex(pat.regex, all_batch_urls)
        feature_audits.append(
            {
                "feature": pat.feature,
                "applies_to": pat.applies_to,
                "valid_example_count": len(valid_examples),
                "early_fp_count": early_fp_count,
                "early_fp_total_benign": len(benign_set),
                "early_fp_rate": round(early_fp_count / max(1, len(benign_set)), 4),
                "contains_batch_registered_domain": bool(matched_batch_domains),
                "matched_batch_domains": matched_batch_domains,
            }
        )
        kept.append(pat.model_copy(update={"example_urls": valid_examples}))

    not_verbatim_count = sum(
        1 for d in dropped_example_details if d["reason"] == "not_verbatim_in_malicious_section"
    )
    audit: dict[str, object] = {
        "normalized_by_defang_count": len(normalized_by_defang),
        "normalized_by_defang": normalized_by_defang,
        "not_verbatim_count": not_verbatim_count,
        "dropped_example_urls_count": len(dropped_example_details),
        "dropped_example_urls": dropped_example_details,
        "dropped_patterns_count": len(dropped_pattern_details),
        "dropped_patterns": dropped_pattern_details,
        "rejected_hypotheses": rejected_hypotheses,
        "rejected_regex_tokens_count": len(rejected_regex_tokens),
        "rejected_regex_tokens": rejected_regex_tokens,
        "feature_audits": feature_audits,
    }
    return kept, audit


def parse_discovery_response(
    raw_text: str,
    *,
    valid_malicious_urls: set[str] | None = None,
    valid_benign_urls: set[str] | None = None,
) -> tuple[list[DiscoveredPattern], dict[str, object]]:
    """Parse, schema-validate, and post-validate batch discovery JSON."""
    payload = json.loads(_strip_json_fences(raw_text))
    if not isinstance(payload, list):
        raise ValueError("Discovery response must be a JSON array.")
    validated = [DiscoveredPattern.model_validate(item) for item in payload]
    if valid_malicious_urls is not None:
        return validate_discovery_patterns(validated, valid_malicious_urls, valid_benign_urls)
    return validated, {
        "normalized_by_defang_count": 0,
        "normalized_by_defang": [],
        "not_verbatim_count": 0,
        "dropped_example_urls_count": 0,
        "dropped_example_urls": [],
        "dropped_patterns_count": 0,
        "dropped_patterns": [],
        "rejected_hypotheses": [],
        "rejected_regex_tokens_count": 0,
        "rejected_regex_tokens": [],
        "feature_audits": [],
    }


def _batches_from_merged_from(merged_from: list[str]) -> list[int]:
    batches: set[int] = set()
    for ref in merged_from:
        m = _MERGED_FROM_BATCH_RE.match(ref.strip())
        if m:
            batches.add(int(m.group(1)))
    return sorted(batches)


def parse_consolidation_response(
    raw_text: str,
    *,
    valid_batch_example_urls: set[str] | None = None,
    valid_batch_features: set[str] | None = None,
) -> tuple[list[ConsolidatedPattern], dict[str, object]]:
    """Parse consolidation JSON, recomputing batch_count from validated merged_from and checking example_urls."""
    payload = json.loads(_strip_json_fences(raw_text))
    if not isinstance(payload, list):
        raise ValueError("Consolidation response must be a JSON array.")

    validated: list[ConsolidatedPattern] = []
    dropped_urls: list[dict[str, str]] = []
    dropped_patterns: list[dict[str, str]] = []
    dropped_unvalidated_refs: list[dict[str, str]] = []

    for item in payload:
        if not isinstance(item, dict):
            continue
        raw_merged_from = [str(x).strip() for x in item.get("merged_from", [])]
        if valid_batch_features is not None:
            merged_from: list[str] = []
            for ref in raw_merged_from:
                if ref.lower() in valid_batch_features:
                    merged_from.append(ref)
                else:
                    dropped_unvalidated_refs.append(
                        {"feature": str(item.get("feature", "<unknown>")), "ref": ref}
                    )
        else:
            merged_from = raw_merged_from

        recomputed_batches = _batches_from_merged_from(merged_from)
        if len(recomputed_batches) < 2:
            dropped_patterns.append(
                {
                    "feature": str(item.get("feature", "<unknown>")),
                    "reason": f"merged_from_distinct_batches={len(recomputed_batches)} (<2)",
                }
            )
            continue

        # Overwrite model-reported batch_count/source_batches with code-computed values from merged_from.
        patched = dict(item)
        patched["merged_from"] = merged_from
        patched["source_batches"] = recomputed_batches
        patched["batch_count"] = len(recomputed_batches)
        try:
            pat = ConsolidatedPattern.model_validate(patched)
        except ValidationError as exc:
            dropped_patterns.append({"feature": str(item.get("feature", "<unknown>")), "reason": str(exc)})
            continue

        if valid_batch_example_urls is not None:
            kept_examples: list[str] = []
            for u in pat.example_urls:
                norm_u = defang_url(u)
                if norm_u in valid_batch_example_urls:
                    if norm_u not in kept_examples:
                        kept_examples.append(norm_u)
                else:
                    dropped_urls.append(
                        {"feature": pat.feature, "url": norm_u, "reason": "not_in_validated_batch_examples"}
                    )
            if not kept_examples:
                dropped_patterns.append({"feature": pat.feature, "reason": "no_valid_batch_example_urls"})
                continue
            pat = pat.model_copy(update={"example_urls": kept_examples})

        try:
            compile_safe_regex(pat.regex)
        except (safe_regex.error, ValueError) as exc:
            dropped_patterns.append({"feature": pat.feature, "reason": f"invalid_regex: {exc}"})
            continue

        disallowed_tokens = find_disallowed_regex_tokens(pat.regex, batch_urls=None)
        if disallowed_tokens:
            token_summary = ", ".join(f"{d['token']} ({d['reason']})" for d in disallowed_tokens)
            dropped_patterns.append(
                {"feature": pat.feature, "reason": f"disallowed_regex_literal_tokens: {token_summary}"}
            )
            continue

        validated.append(pat)

    validated.sort(key=lambda p: p.generalizability_rank)
    audit: dict[str, object] = {
        "dropped_example_urls_count": len(dropped_urls),
        "dropped_example_urls": dropped_urls,
        "dropped_patterns_count": len(dropped_patterns),
        "dropped_patterns": dropped_patterns,
        "dropped_unvalidated_merged_refs": dropped_unvalidated_refs,
        "generalizability_rank_policy": "llm_prior_only",
    }
    return validated, audit


def write_rejected_hypotheses_report(out_dir: Path) -> dict[str, object]:
    """Collect rejected pattern hypotheses across active batch_N.json files into rejected_hypotheses.json."""
    batch_files: list[tuple[int, Path]] = []
    for path in out_dir.glob("batch_*.json"):
        match = re.fullmatch(r"batch_(\d+)\.json", path.name)
        if match:
            batch_files.append((int(match.group(1)), path))
    batch_files.sort(key=lambda pair: pair[0])

    hypotheses: list[dict[str, object]] = []
    rejected_by_batch: dict[str, int] = {}
    for batch_idx, path in batch_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        audit = payload.get("validation_audit", {})
        batch_rejected = audit.get("rejected_hypotheses", [])
        rejected_by_batch[str(batch_idx)] = len(batch_rejected)
        for entry in batch_rejected:
            hypotheses.append(
                {
                    "batch_index": batch_idx,
                    "model": payload.get("model", ""),
                    "prompt_hash": payload.get("prompt_hash", ""),
                    **entry,
                }
            )

    report: dict[str, object] = {
        "total_rejected": len(hypotheses),
        "batches_scanned": [idx for idx, _ in batch_files],
        "rejected_by_batch": rejected_by_batch,
        "hypotheses": hypotheses,
    }
    (out_dir / "rejected_hypotheses.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def run_discovery_pipeline(
    *,
    train_path: Path,
    out_dir: Path,
    llm_client: LLMClient | None = None,
    num_batches: int = 4,
    per_class_per_batch: int = 50,
    max_per_template_per_batch: int = 5,
    max_per_domain_per_batch: int = 2,
    seed: int = 42,
    dry_run: bool = True,
    only_batches: list[int] | None = None,
    skip_consolidation: bool = False,
    discovery_prompt_path: Path = DEFAULT_DISCOVERY_PROMPT_PATH,
    consolidation_prompt_path: Path = DEFAULT_CONSOLIDATION_PROMPT_PATH,
) -> dict[str, object]:
    """Build contrastive batches and either return dry-run prompt (zero API calls) or run Gemini."""
    records = load_train_only_records(train_path)
    batches = build_discovery_batches(
        records,
        num_batches=num_batches,
        per_class_per_batch=per_class_per_batch,
        max_per_template_per_batch=max_per_template_per_batch,
        max_per_domain_per_batch=max_per_domain_per_batch,
        seed=seed,
    )
    target_set = set(only_batches) if only_batches else {b.batch_index for b in batches}

    if dry_run:
        selected = [b for b in batches if b.batch_index in target_set]
        first_prompt = render_discovery_prompt(
            selected[0],
            total_batches=num_batches,
            template_path=discovery_prompt_path,
        )
        return {
            "dry_run": True,
            "num_batches": len(batches),
            "selected_batches": [b.batch_index for b in selected],
            "batch_summaries": [
                {
                    "batch_index": b.batch_index,
                    "total_urls": len(b.malicious_urls) + len(b.benign_urls),
                    "malicious_sampled": len(b.malicious_urls),
                    "benign_sampled": len(b.benign_urls),
                    "max_urls_per_template": b.max_template_count,
                    "max_urls_per_domain": b.max_domain_count,
                }
                for b in selected
            ],
            "batch_1_prompt": first_prompt,
        }

    if llm_client is None:
        raise ValueError("llm_client must be provided when dry_run=False.")

    out_dir.mkdir(parents=True, exist_ok=True)
    batch_outputs: list[dict[str, object]] = []
    validated_example_pool: set[str] = set()
    system_msg = "You are a senior security threat analyst. Return strictly valid JSON only."

    for idx, batch in enumerate(batches):
        if batch.batch_index not in target_set:
            continue

        safety_filtered = False
        prompt = render_discovery_prompt(batch, total_batches=num_batches, template_path=discovery_prompt_path)
        try:
            call_res = llm_client.generate(
                system_prompt=system_msg,
                user_prompt=prompt,
                response_mime_type="application/json",
                response_schema=list[DiscoveredPattern],
                temperature=0.2,
            )
        except LLMSafetyBlockedError:
            safety_filtered = True
            batch = rebuild_batch_without_adult_urls(
                records,
                failed_batch=batch,
                all_other_batches=batches,
                max_per_template_per_batch=max_per_template_per_batch,
                max_per_domain_per_batch=max_per_domain_per_batch,
                seed=seed,
            )
            batches[idx] = batch
            prompt = render_discovery_prompt(batch, total_batches=num_batches, template_path=discovery_prompt_path)
            call_res = llm_client.generate(
                system_prompt=system_msg,
                user_prompt=prompt,
                response_mime_type="application/json",
                response_schema=list[DiscoveredPattern],
                temperature=0.2,
            )

        raw_record = {
            "batch_index": batch.batch_index,
            "model": call_res.model,
            "prompt_hash": call_res.prompt_hash,
            "finish_reason": call_res.finish_reason,
            "safety_filtered": safety_filtered,
            "raw_text": call_res.text,
        }
        (out_dir / f"batch_{batch.batch_index}_raw.json").write_text(
            json.dumps(raw_record, indent=2),
            encoding="utf-8",
        )

        patterns, audit = parse_discovery_response(
            call_res.text,
            valid_malicious_urls=set(batch.malicious_urls),
            valid_benign_urls=set(batch.benign_urls),
        )
        for p in patterns:
            validated_example_pool.update(p.example_urls)

        batch_payload = {
            "batch_index": batch.batch_index,
            "model": call_res.model,
            "prompt_hash": call_res.prompt_hash,
            "safety_filtered": safety_filtered,
            "platform_hosted_counts": {
                "malicious": sum(1 for u in batch.malicious_urls if match_hosted_platform(u) is not None),
                "benign": sum(1 for u in batch.benign_urls if match_hosted_platform(u) is not None),
            },
            "validation_audit": audit,
            "patterns": [p.model_dump() for p in patterns],
        }
        (out_dir / f"batch_{batch.batch_index}.json").write_text(
            json.dumps(batch_payload, indent=2),
            encoding="utf-8",
        )
        batch_outputs.append(batch_payload)

    rejected_report = write_rejected_hypotheses_report(out_dir)

    if skip_consolidation or len(batch_outputs) < 2:
        return {
            "dry_run": False,
            "batches_run": [b["batch_index"] for b in batch_outputs],
            "consolidated_count": 0,
            "rejected_hypotheses_count": rejected_report["total_rejected"],
            "rejected_hypotheses_path": str(out_dir / "rejected_hypotheses.json"),
            "batch_outputs": batch_outputs,
            "out_dir": str(out_dir),
        }

    rejected_ideas = load_rejected_hypotheses_as_ideas(out_dir)
    consolidated_dicts, cons_audit, model = _execute_consolidation(
        batch_outputs=batch_outputs,
        validated_example_pool=validated_example_pool,
        rejected_ideas=rejected_ideas,
        total_batches=num_batches,
        out_dir=out_dir,
        llm_client=llm_client,
        consolidation_prompt_path=consolidation_prompt_path,
    )
    return {
        "dry_run": False,
        "batches_run": [b["batch_index"] for b in batch_outputs],
        "model": model,
        "consolidated_count": len(consolidated_dicts),
        "consolidation_audit": cons_audit,
        "out_dir": str(out_dir),
    }
