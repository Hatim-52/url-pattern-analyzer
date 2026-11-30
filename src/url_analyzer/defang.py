"""Utilities for safely defanging, refanging, and sanitizing untrusted URLs.

All stored, logged, prompted, and displayed URLs must remain defanged
(e.g., ``hxxp://``, ``[.]``). Refanging is permitted strictly in memory
for deterministic lexical parsing—never for network requests.
"""

from __future__ import annotations

import re

# Match ASCII control chars (0x00-0x1F, 0x7F) and Unicode bidi/invisible formatting controls.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2066-\u2069]")
_SCHEME_DEFANG_RE = re.compile(r"^(https?|ftps?)://", re.IGNORECASE)
_SCHEME_REFANG_RE = re.compile(r"^(hxxps?|fxps?)(?:\[:\]|:)//", re.IGNORECASE)
_UNDEFANGED_DOT_RE = re.compile(r"(?<!\[)\.(?!\])")
_DEFANGED_DOT_RE = re.compile(r"\[\.\]|\(\.\)")
_DEFANGED_COLON_RE = re.compile(r"\[:\]")


def sanitize_url_text(raw_url: str) -> str:
    """Strip surrounding whitespace and control/bidi characters from an untrusted URL."""
    cleaned = _CONTROL_CHARS_RE.sub("", raw_url)
    return cleaned.strip()


def defang_url(url: str) -> str:
    """Idempotently defang a URL for safe storage, prompts, logs, and documentation.

    Examples:
        >>> defang_url("https://login.paypal.com/auth")
        'hxxps://login[.]paypal[.]com/auth'
        >>> defang_url("hxxp://192.168.1.1/bin.sh")
        'hxxp://192[.]168[.]1[.]1/bin[.]sh'
    """
    cleaned = sanitize_url_text(url)
    if not cleaned:
        return ""

    # Normalize any partially defanged colons in scheme before defanging scheme/dots.
    def _replace_scheme(match: re.Match[str]) -> str:
        scheme = match.group(1).lower()
        if scheme.startswith("http"):
            return "hxxp" + scheme[4:] + "://"
        if scheme.startswith("ftp"):
            return "fxp" + scheme[3:] + "://"
        return match.group(0)

    defanged = _SCHEME_DEFANG_RE.sub(_replace_scheme, cleaned)
    defanged = _UNDEFANGED_DOT_RE.sub("[.]", defanged)
    return defanged


def refang_url(defanged_url: str) -> str:
    """Restore a defanged URL in memory strictly for deterministic lexical parsing.

    NEVER pass the output of this function to any HTTP client, DNS resolver, or browser.
    """
    cleaned = sanitize_url_text(defanged_url)
    if not cleaned:
        return ""

    def _restore_scheme(match: re.Match[str]) -> str:
        scheme = match.group(1).lower()
        if scheme.startswith("hxxp"):
            return "http" + scheme[4:] + "://"
        if scheme.startswith("fxp"):
            return "ftp" + scheme[3:] + "://"
        return match.group(0)

    refanged = _SCHEME_REFANG_RE.sub(_restore_scheme, cleaned)
    refanged = _DEFANGED_DOT_RE.sub(".", refanged)
    refanged = _DEFANGED_COLON_RE.sub(":", refanged)
    return refanged
