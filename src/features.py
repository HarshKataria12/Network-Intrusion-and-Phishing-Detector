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


# ================= Part A: host / path split =================
VOWELS = set("aeiou")


def url_features_v2(url: str) -> dict:
    """All the old features (so old models keep working) plus host-only features and path length.

    host  = the part after :// and before the first /   (e.g. www.github.com)
    core  = the host without a leading "www."           (e.g. github.com)
    path  = everything after the host                    (e.g. /pallets/flask/blob/main/app.py?x=1)

    The host features use `core`, because in the training data almost every legitimate site starts
    with www., so "has www" would only teach the model a data-collection habit.
    """
    feats = url_features(url)                      # old features, unchanged
    url = str(url).strip()
    parsed = urlparse(url if "://" in url else "http://" + url)
    host = (parsed.hostname or "").lower()
    core = host[4:] if host.startswith("www.") else host
    letters = [ch for ch in core if ch.isalpha()]
    has_ip = bool(IP_RE.match(host))

    feats["host_entropy"] = entropy(core)
    feats["host_digit_ratio"] = sum(ch.isdigit() for ch in core) / max(len(core), 1)
    feats["host_vowel_ratio"] = sum(ch in VOWELS for ch in letters) / max(len(letters), 1)
    feats["host_letter_ratio"] = len(letters) / max(len(core), 1)
    feats["host_length"] = len(core)
    feats["host_num_dots"] = core.count(".")
    feats["host_hyphens"] = core.count("-")
    feats["extra_subdomains"] = 0 if has_ip else max(len(core.split(".")) - 2, 0)   # subdomains beyond www
    feats["path_length"] = len(parsed.path) + len(parsed.params) + len(parsed.query) + len(parsed.fragment)
    return feats