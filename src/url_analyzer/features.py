"""Phase 4 deterministic lexical feature extractor (no LLM, no network).

Security & normalization invariants:
1. Never fetch or resolve any URL; offline PSL extraction via ``tldextract(suffix_list_urls=())``.
2. Lowercase path and query before evaluating any path/query feature (feeds lowercase some URLs
   while benign crawls preserve mixed case; continuous entropy also uses lowercased components).
3. Continuous metrics (length, subdomain depth, ratios, entropy, Levenshtein distance) are
   recorded for inspection/combination and must never be used alone as standalone detection rules.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import Mapping
from urllib.parse import unquote, urlsplit

import tldextract

from url_analyzer.cdx import (
    EXECUTABLE_FILE_EXTENSIONS,
    PLATFORM_HOSTED_DOMAINS,
    extract_file_extension,
)
from url_analyzer.defang import refang_url

# Offline-only PSL extractor (zero runtime network calls).
_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)

_DEFAULT_SCHEME_PORTS: dict[str, int] = {
    "http": 80,
    "https": 443,
    "ftp": 21,
}

# Category 1: Abused free hosting / serverless / object-storage user-content platforms.
HOSTING_PLATFORM_DOMAINS: tuple[str, ...] = (
    *PLATFORM_HOSTED_DOMAINS,
    "r2.dev",
    "workers.dev",
    "glitch.me",
    "firebaseapp.com",
    "herokuapp.com",
    "blogspot.com",
    "weebly.com",
    "wixsite.com",
    "cloudfront.net",
    "s3.amazonaws.com",
    "storage.googleapis.com",
    "duckdns.org",
    "ddns.net",
    "ydns.eu",
)

# Category 2: Binary / architecture extensions and IoT payload naming patterns.
_ARCH_EXTENSIONS: frozenset[str] = frozenset(
    {
        "x86",
        "x86_64",
        "x64",
        "i386",
        "i486",
        "i586",
        "i686",
        "arm",
        "arm4",
        "arm5",
        "arm6",
        "arm7",
        "arm64",
        "armv4l",
        "armv5l",
        "armv6l",
        "armv7l",
        "aarch64",
        "mips",
        "mipsel",
        "mips64",
        "mpsl",
        "ppc",
        "powerpc",
        "sh4",
        "sparc",
        "m68k",
        "arc",
    }
)
_ARCH_PATH_SEG_RE = re.compile(
    r"(?:^|/)(?:mozi\.[am]|mirai[_a-z0-9-]*|sora\.[a-z0-9]+|"
    r"(?:x86_64|x86|arm|armv\d+l|aarch64|mips|mipsel|mpsl))$",
    re.IGNORECASE,
)

# Category 3: Double-extension decoy vs delivery pairs.
_DECOY_EXTENSIONS: frozenset[str] = frozenset(
    {
        "doc",
        "docx",
        "xls",
        "xlsx",
        "ppt",
        "pptx",
        "pdf",
        "rtf",
        "txt",
        "csv",
        "jpg",
        "jpeg",
        "png",
        "gif",
        "bmp",
    }
)
_OUTER_DELIVERY_EXTENSIONS: frozenset[str] = EXECUTABLE_FILE_EXTENSIONS | frozenset(
    {"pdf", "html", "htm", "php", "zip", "iso", "img", "hta", "jse", "lnk", "pif"}
)

# Category 4: Percent-encoded 4-byte UTF-8, email, base64, hex, and embedded domain helpers.
_UTF8_4BYTE_PERCENT_RE = re.compile(r"%f[0-7](?:%[0-9a-f]{2}){3}")
_EMAIL_RE = re.compile(r"(?:^|[/?&=,;:])[a-z0-9._%+-]{1,64}@(?:[a-z0-9-]+\.)+[a-z]{2,15}(?=$|[/?&#,;])")
_BASE64_PATH_SEG_RE = re.compile(r"^[a-z0-9+_-]{14,}={1,2}$")
_BASE64_QUERY_VAL_RE = re.compile(r"^[a-z0-9+/_-]{14,}={1,2}$")
_LONG_HEX_SEG_RE = re.compile(r"^[a-f0-9]{32,}$")
_PATH_DOMAIN_CANDIDATE_RE = re.compile(r"(?<![@a-z0-9_.-])([a-z0-9-]+(?:\.[a-z]{2,15})+)(?![a-z0-9.])")
# PSL ccTLDs that frequently collide with benign filenames (e.g., setup.sh, readme.md, demo.io).
_FILENAME_COLLIDING_TLDS: frozenset[str] = frozenset(
    {
        "sh",
        "py",
        "pl",
        "rb",
        "md",
        "ms",
        "so",
        "rs",
        "go",
        "js",
        "ts",
        "as",
        "am",
        "fm",
        "cd",
        "dj",
        "ps",
        "pt",
        "cc",
        "io",
        "id",
        "me",
        "tv",
        "ai",
        "zip",
        "mov",
    }
)

# Category 5: Suspicious / high-abuse TLDs grouped by abuse mechanism.
FREE_ABUSED_CCTLDS: frozenset[str] = frozenset({"tk", "ml", "ga", "cf", "gq"})
LOW_COST_BULK_ABUSED_GTLDS: frozenset[str] = frozenset(
    {
        "top",
        "xyz",
        "cfd",
        "cyou",
        "icu",
        "sbs",
        "buzz",
        "click",
        "work",
        "rest",
        "bar",
        "fit",
        "cam",
        "lol",
        "monster",
        "quest",
        "pw",
        "su",
        "shop",
        "online",
        "site",
        "website",
        "space",
        "club",
        "live",
    }
)
SUSPICIOUS_TLDS: frozenset[str] = FREE_ABUSED_CCTLDS | LOW_COST_BULK_ABUSED_GTLDS

# Category 6: High-target impersonated brands (stem -> canonical domains; registered domain compared via stem).
TARGET_BRAND_STEMS: tuple[str, ...] = (
    "amazon",
    "apple",
    "att",
    "bankofamerica",
    "barclays",
    "binance",
    "blockchain",
    "bmo",
    "chase",
    "cibc",
    "citibank",
    "coinbase",
    "desjardins",
    "dhl",
    "discord",
    "docusign",
    "dropbox",
    "ebay",
    "facebook",
    "fedex",
    "google",
    "hsbc",
    "icloud",
    "instagram",
    "linkedin",
    "lloyds",
    "metamask",
    "microsoft",
    "netflix",
    "office365",
    "onedrive",
    "outlook",
    "paypal",
    "roblox",
    "royalmail",
    "santander",
    "scotiabank",
    "scotiaonline",
    "sharepoint",
    "steam",
    "steamcommunity",
    "steampowered",
    "tangerine",
    "telegram",
    "ups",
    "usps",
    "verizon",
    "walmart",
    "wellsfargo",
    "whatsapp",
    "yahoo",
)
# Map sub-brands or aliases back to the parent registered domain stem to prevent self-match FPs.
_BRAND_OFFICIAL_DOMAINS: dict[str, frozenset[str]] = {
    "office365": frozenset({"microsoft", "office", "office365", "microsoftonline"}),
    "onedrive": frozenset({"microsoft", "onedrive", "live"}),
    "outlook": frozenset({"microsoft", "outlook", "live", "hotmail"}),
    "sharepoint": frozenset({"microsoft", "sharepoint"}),
    "icloud": frozenset({"apple", "icloud"}),
    "steamcommunity": frozenset({"steamcommunity", "steampowered", "valvesoftware"}),
    "steampowered": frozenset({"steampowered", "steamcommunity", "valvesoftware"}),
    "steam": frozenset({"steam", "steampowered", "steamcommunity"}),
    "scotiaonline": frozenset({"scotiabank", "scotiaonline"}),
    "bankofamerica": frozenset({"bankofamerica", "bofa"}),
}

# Category 7: Credential / account lure keywords (max 15 terms; used to corroborate hosting platform abuse).
CREDENTIAL_LURE_KEYWORDS: tuple[str, ...] = (
    "login",
    "signin",
    "verify",
    "verification",
    "account",
    "secure",
    "update",
    "confirm",
    "auth",
    "wallet",
    "recovery",
    "billing",
    "unlock",
    "support",
)
assert len(CREDENTIAL_LURE_KEYWORDS) <= 15
_LURE_KEYWORD_RE = re.compile(
    r"(?<![a-z0-9])(?:" + "|".join(re.escape(k) for k in CREDENTIAL_LURE_KEYWORDS) + r")(?![a-z0-9])"
)

DIAGNOSTIC_CONTINUOUS_FEATURES: tuple[str, ...] = (
    "url_length",
    "host_length",
    "subdomain_depth",
    "digit_ratio",
    "hyphen_ratio",
    "shannon_entropy",
    "hosting_platform_label_len",
    "hosting_platform_label_vowel_ratio",
    "hosting_platform_label_entropy",
    "min_brand_levenshtein",
)

BINARY_RULE_FEATURES: tuple[str, ...] = (
    "ip_host",
    "non_default_port",
    "ip_host_payload",
    "double_extension",
    "executable_extension",
    "percent_encoded_utf8_4byte",
    "percent_in_host",
    "punycode_or_homoglyph",
    "at_or_double_slash_trick",
    "embedded_domain_in_path",
    "email_in_path_or_query",
    "base64_chunk_ending_equals",
    "long_hex_segment",
    "random_label_on_hosting_platform",
    "brand_in_subdomain_or_path",
    "brand_typosquat_levenshtein",
    "suspicious_tld",
)


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits/character) of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((cnt / n) * math.log2(cnt / n) for cnt in counts.values())


def levenshtein_distance(a: str, b: str) -> int:
    """Compute classic Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _extract_safe_port(parsed_netloc: str, scheme: str) -> tuple[int | None, bool]:
    """Safely parse port without crashing on malformed high/non-numeric port literals."""
    host_part = parsed_netloc.rsplit("@", maxsplit=1)[-1]
    if host_part.startswith("["):
        # IPv6 bracketed literal e.g. [::1]:8080
        close_idx = host_part.find("]")
        if close_idx == -1 or close_idx + 1 >= len(host_part) or host_part[close_idx + 1] != ":":
            return None, False
        raw_port = host_part[close_idx + 2 :]
    elif ":" in host_part:
        raw_port = host_part.rsplit(":", maxsplit=1)[-1]
    else:
        return None, False

    if not raw_port:
        return None, False
    if not raw_port.isdigit():
        return None, True
    port_val = int(raw_port)
    if port_val < 1 or port_val > 65535:
        return port_val, True
    default_port = _DEFAULT_SCHEME_PORTS.get(scheme.lower())
    return port_val, (default_port is None or port_val != default_port)


def _match_hosting_platform(host: str) -> str | None:
    for plat in HOSTING_PLATFORM_DOMAINS:
        if host == plat or host.endswith("." + plat):
            return plat
    return None


def _is_ip_literal(host: str) -> bool:
    if not host:
        return False
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _is_public_ip_literal(host: str) -> bool:
    """Return True if host is a routable public IP literal (excluding private/loopback/link-local)."""
    if not host:
        return False
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_unspecified:
        return False
    return True


def _has_double_extension(path_lower: str) -> bool:
    last_seg = path_lower.rsplit("/", maxsplit=1)[-1]
    if not last_seg or "." not in last_seg:
        return False
    parts = [p for p in last_seg.split(".") if p]
    if len(parts) < 3:
        return False
    outer_ext = parts[-1]
    if outer_ext not in _OUTER_DELIVERY_EXTENSIONS:
        return False
    # Check any internal dot-separated label (excluding final extension) for a decoy doc/media/archive ext.
    return any(tok in _DECOY_EXTENSIONS for tok in parts[1:-1])


def _has_base64_chunk_equals(path_lower: str, query_lower: str) -> bool:
    for seg in path_lower.split("/"):
        if seg and len(seg) >= 16 and len(seg) % 4 == 0 and _BASE64_PATH_SEG_RE.fullmatch(seg):
            return True
    if query_lower:
        for param in query_lower.split("&"):
            val = param.split("=", maxsplit=1)[1] if "=" in param else param
            if val and len(val) >= 16 and len(val) % 4 == 0 and _BASE64_QUERY_VAL_RE.fullmatch(val):
                return True
    return False


def _has_long_hex_segment(path_lower: str, query_lower: str) -> bool:
    for raw in (*path_lower.split("/"), *re.split(r"[&=]", query_lower)):
        seg = raw.split(".", maxsplit=1)[0]
        if _LONG_HEX_SEG_RE.fullmatch(seg):
            return True
    return False


def _has_embedded_foreign_domain(path_lower: str, host_registered_domain: str) -> bool:
    if not path_lower:
        return False
    for match in _PATH_DOMAIN_CANDIDATE_RE.finditer(path_lower):
        cand = match.group(1)
        cand_ext = _EXTRACTOR(cand)
        if not cand_ext.suffix or not cand_ext.domain:
            continue
        tld = cand_ext.suffix.lower().rsplit(".", maxsplit=1)[-1]
        if tld in _FILENAME_COLLIDING_TLDS:
            continue
        cand_reg = (cand_ext.top_domain_under_public_suffix or "").lower()
        if cand_reg and cand_reg != host_registered_domain:
            return True
    return False


def _hosting_label_metrics(host: str) -> tuple[bool, int, float, float]:
    """Inspect tenant labels on free/cloud hosting platforms for random-string properties."""
    plat = _match_hosting_platform(host)
    if not plat or host == plat:
        return False, 0, 0.0, 0.0
    tenant_part = host[: -(len(plat) + 1)]
    labels = [lbl for lbl in tenant_part.split(".") if lbl and lbl != "www"]
    if not labels:
        return False, 0, 0.0, 0.0

    flagged = False
    best_len = 0
    best_entropy = 0.0
    worst_vowel_ratio = 1.0
    for lbl in labels:
        alpha = [c for c in lbl if c.isalpha()]
        digits = sum(c.isdigit() for c in lbl)
        v_ratio = sum(c in "aeiou" for c in alpha) / max(1, len(alpha))
        ent = shannon_entropy(lbl)
        if len(lbl) > best_len:
            best_len = len(lbl)
            best_entropy = ent
            worst_vowel_ratio = v_ratio

        long_single_chunk = any(len(chunk) >= 24 and shannon_entropy(chunk) >= 3.4 for chunk in lbl.split("-"))
        low_vowel_gibberish = len(lbl) >= 10 and len(alpha) >= 4 and v_ratio < 0.20 and ent >= 2.8
        dense_alnum_salt = len(lbl) >= 12 and digits >= 4 and len(alpha) >= 3 and ent >= 3.2
        if long_single_chunk or low_vowel_gibberish or dense_alnum_salt:
            flagged = True

    return flagged, best_len, round(worst_vowel_ratio, 4), round(best_entropy, 4)


def _brand_matches_text(brand: str, text: str) -> bool:
    """Match a brand keyword strictly on alphanumeric token boundaries (no substring false hits)."""
    if not text:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(brand)}(?![a-z0-9])", text))


def _brand_signals(ext_subdomain: str, ext_domain: str, path_lower: str) -> tuple[bool, int, bool]:
    """Detect brand impersonation in subdomain/path and Levenshtein typosquats on registered domain."""
    dom_lower = (ext_domain or "").lower()
    sub_lower = (ext_subdomain or "").lower()

    in_sub_or_path = False
    for brand in TARGET_BRAND_STEMS:
        allowed_roots = _BRAND_OFFICIAL_DOMAINS.get(brand, frozenset({brand}))
        if dom_lower in allowed_roots:
            continue
        if _brand_matches_text(brand, sub_lower) or _brand_matches_text(brand, path_lower):
            in_sub_or_path = True
            break

    if not dom_lower:
        return in_sub_or_path, 99, False

    min_dist = min(levenshtein_distance(dom_lower, brand) for brand in TARGET_BRAND_STEMS)
    # Also test individual hyphen-delimited domain pieces >= 5 chars (e.g. "pancokeswap-flnance").
    for piece in dom_lower.split("-"):
        if len(piece) >= 5:
            min_dist = min(min_dist, *(levenshtein_distance(piece, brand) for brand in TARGET_BRAND_STEMS))

    is_typosquat = False
    if len(dom_lower) >= 5:
        for brand in TARGET_BRAND_STEMS:
            allowed_roots = _BRAND_OFFICIAL_DOMAINS.get(brand, frozenset({brand}))
            if dom_lower in allowed_roots or len(brand) < 5:
                continue
            d = levenshtein_distance(dom_lower, brand)
            if 1 <= d <= 2:
                is_typosquat = True
                break
            for piece in dom_lower.split("-"):
                if len(piece) >= 5 and piece not in allowed_roots:
                    if 1 <= levenshtein_distance(piece, brand) <= 2:
                        is_typosquat = True
                        break
            if is_typosquat:
                break

    return in_sub_or_path, int(min_dist), is_typosquat


def extract_features(url: str) -> dict[str, int | float | bool]:
    """Extract deterministic lexical features from a URL (defanged or refanged, never fetched)."""
    refanged = refang_url(url)
    parsed = urlsplit(refanged)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc
    raw_host = (parsed.hostname or "").strip().rstrip(".")
    host = raw_host.lower()
    path_lower = (parsed.path or "").lower()
    query_lower = (parsed.query or "").lower()

    is_any_ip = _is_ip_literal(host)
    is_ip = _is_public_ip_literal(host)
    ext = _EXTRACTOR(host) if (host and not is_any_ip) else None
    subdomain_str = ext.subdomain.lower() if ext else ""
    dom_str = ext.domain.lower() if ext else ""
    suffix_str = ext.suffix.lower() if ext else ""
    reg_domain = (ext.top_domain_under_public_suffix or "").lower() if ext else host

    sub_labels = [lbl for lbl in subdomain_str.split(".") if lbl] if subdomain_str else []
    subdomain_depth = len(sub_labels)

    _, has_non_default_port = _extract_safe_port(netloc, scheme)

    norm_lower_lexical = f"{host}{path_lower}{'?' + query_lower if query_lower else ''}"
    digit_ratio = round(sum(ch.isdigit() for ch in refanged) / max(1, len(refanged)), 4)
    hyphen_ratio = round(refanged.count("-") / max(1, len(refanged)), 4)
    entropy = round(shannon_entropy(norm_lower_lexical), 4)

    file_ext = extract_file_extension(f"https://x{path_lower}") if path_lower else "<none>"
    has_exec_ext = file_ext in EXECUTABLE_FILE_EXTENSIONS
    has_arch_payload = (
        file_ext in _ARCH_EXTENSIONS
        or bool(_ARCH_PATH_SEG_RE.search(path_lower))
        or "/bins/" in path_lower
    )
    ip_host_payload = bool(is_ip and (has_exec_ext or has_arch_payload or has_non_default_port))

    has_double_ext = _has_double_extension(path_lower)
    has_utf8_4byte = bool(_UTF8_4BYTE_PERCENT_RE.search(host) or _UTF8_4BYTE_PERCENT_RE.search(path_lower) or _UTF8_4BYTE_PERCENT_RE.search(query_lower))
    has_percent_in_host = "%" in netloc.rsplit("@", maxsplit=1)[-1]
    has_punycode_or_homoglyph = (
        any(lbl.startswith("xn--") for lbl in host.split(".") if lbl)
        or any(ord(ch) > 127 for ch in host + path_lower)
    )
    has_at_or_dbl_slash = ("@" in netloc) or ("//" in path_lower) or ("//" in query_lower)
    has_foreign_domain_in_path = _has_embedded_foreign_domain(path_lower, reg_domain)

    decoded_pq = unquote(f"{path_lower}?{query_lower}" if query_lower else path_lower)
    has_email = bool(_EMAIL_RE.search(path_lower) or _EMAIL_RE.search(query_lower) or _EMAIL_RE.search(decoded_pq))
    has_b64_eq = _has_base64_chunk_equals(path_lower, query_lower)
    has_long_hex = _has_long_hex_segment(path_lower, query_lower)

    rand_plat, plat_len, plat_v_ratio, plat_ent = _hosting_label_metrics(host)
    brand_sub_path, min_brand_dist, brand_typo = _brand_signals(subdomain_str, dom_str, path_lower)

    top_tld = suffix_str.rsplit(".", maxsplit=1)[-1] if suffix_str else ""
    has_suspicious_tld = bool(top_tld in SUSPICIOUS_TLDS)
    lure_surface = f"{subdomain_str} {dom_str} {path_lower} {query_lower}"
    has_credential_lure = bool(_LURE_KEYWORD_RE.search(lure_surface))

    return {
        # Diagnostic continuous features (record; never use standalone)
        "url_length": len(refanged),
        "host_length": len(host),
        "subdomain_depth": subdomain_depth,
        "digit_ratio": digit_ratio,
        "hyphen_ratio": hyphen_ratio,
        "shannon_entropy": entropy,
        "hosting_platform_label_len": plat_len,
        "hosting_platform_label_vowel_ratio": plat_v_ratio,
        "hosting_platform_label_entropy": plat_ent,
        "min_brand_levenshtein": min_brand_dist,
        # Deterministic lexical rule signals
        "ip_host": is_ip,
        "non_default_port": has_non_default_port,
        "ip_host_payload": ip_host_payload,
        "double_extension": has_double_ext,
        "executable_extension": has_exec_ext,
        "percent_encoded_utf8_4byte": has_utf8_4byte,
        "percent_in_host": has_percent_in_host,
        "punycode_or_homoglyph": has_punycode_or_homoglyph,
        "at_or_double_slash_trick": has_at_or_dbl_slash,
        "embedded_domain_in_path": has_foreign_domain_in_path,
        "email_in_path_or_query": has_email,
        "base64_chunk_ending_equals": has_b64_eq,
        "long_hex_segment": has_long_hex,
        "random_label_on_hosting_platform": rand_plat,
        "brand_in_subdomain_or_path": brand_sub_path,
        "brand_typosquat_levenshtein": brand_typo,
        "suspicious_tld": has_suspicious_tld,
        "credential_lure_keyword": has_credential_lure,
    }


def extract_features_batch(records: list[Mapping[str, object]]) -> list[dict[str, int | float | bool]]:
    """Extract feature dicts for a list of JSONL dataset records."""
    return [extract_features(str(rec["url"])) for rec in records]
