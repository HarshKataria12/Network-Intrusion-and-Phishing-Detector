import math
import re
from collections import Counter
from urllib.parse import urlparse

RISKY_WORDS = ("login", "verify", "secure", "account")
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def entropy(s: str) -> float:
    """Shannon entropy of the characters in s."""
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def tld_length(host: str) -> int:
    """Length of the last part of the host, e.g. 'com' -> 3."""
    return len(host.rsplit(".", 1)[-1]) if "." in host else 0


def url_features(url: str) -> dict:
    """Turn one URL string into a dict of numeric features."""
    url = str(url).strip()
    parsed = urlparse(url if "://" in url else "http://" + url)
    host = parsed.hostname or ""
    has_ip = bool(IP_RE.match(host))
    parts = host.split(".")
    low = url.lower()

    return {
        "url_length": len(url),
        "domain_length": len(host),
        "tld_length": tld_length(host),
        "num_dots": url.count("."),
        "subdomain_count": 0 if has_ip else max(len(parts) - 2, 0),
        "digit_ratio": sum(ch.isdigit() for ch in url) / max(len(url), 1),
        "letter_ratio": sum(ch.isalpha() for ch in url) / max(len(url), 1),
        "num_special": sum(not ch.isalnum() for ch in url),
        "num_equals": url.count("="),
        "num_qmark": url.count("?"),
        "num_ampersand": url.count("&"),
        "has_ip": int(has_ip),
        "is_https": int(parsed.scheme == "https"),
        "entropy": entropy(url),
        "risky_words": sum(w in low for w in RISKY_WORDS),
    }