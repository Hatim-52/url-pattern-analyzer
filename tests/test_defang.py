"""Unit tests for URL defanging, refanging, and sanitization."""

from url_analyzer.defang import defang_url, refang_url, sanitize_url_text


def test_defang_http_and_https() -> None:
    assert defang_url("http://evil.com/login.php") == "hxxp://evil[.]com/login[.]php"
    assert defang_url("https://sub.example.org/a/b?x=1.2") == "hxxps://sub[.]example[.]org/a/b?x=1[.]2"


def test_defang_is_idempotent() -> None:
    original = "https://secure-login.example.com/verify.html"
    once = defang_url(original)
    twice = defang_url(once)
    assert once == "hxxps://secure-login[.]example[.]com/verify[.]html"
    assert twice == once


def test_defang_preserves_uppercase_scheme_safely() -> None:
    assert defang_url("HTTP://EXAMPLE.COM/test") == "hxxp://EXAMPLE[.]COM/test"
    assert defang_url("HTTPS://Example.Com") == "hxxps://Example[.]Com"


def test_refang_roundtrip_and_variants() -> None:
    url = "https://accounts.google.com/signin?next=https://mail.google.com"
    assert refang_url(defang_url(url)) == url
    assert refang_url("hxxp[:]//evil(.)com/pay") == "http://evil.com/pay"


def test_sanitize_strips_control_and_bidi_chars() -> None:
    dirty = "  https://evil.com/\n\r\t\x00test\u202ephp  "
    assert sanitize_url_text(dirty) == "https://evil.com/testphp"
    assert defang_url(dirty) == "hxxps://evil[.]com/testphp"
