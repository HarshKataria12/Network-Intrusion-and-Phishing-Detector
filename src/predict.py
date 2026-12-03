"""Load a saved model and score one URL. Used by the notebook, the scripts and the Streamlit app."""
from pathlib import Path

import numpy as np

from src.features import url_features_v2          # superset of the old features, so v1 and v2 models both work

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.npz"

# plain-English names for the reasons list
FRIENDLY = {
    "url_length": "URL length",
    "domain_length": "Domain length",
    "tld_length": "Length of the ending (.com, .top ...)",
    "num_dots": "Number of dots",
    "subdomain_count": "Number of subdomains",
    "digit_ratio": "Share of digits",
    "letter_ratio": "Share of letters",
    "num_special": "Number of special characters",
    "num_equals": "Number of '=' signs",
    "num_qmark": "Number of '?' signs",
    "num_ampersand": "Number of '&' signs",
    "has_ip": "Address is an IP number",
    "is_https": "Uses https",
    "entropy": "Randomness of the characters",
    "risky_words": "Words like login / verify / secure / account",
    "host_entropy": "Randomness of the domain name",
    "host_digit_ratio": "Share of digits in the domain name",
    "host_vowel_ratio": "Share of vowels in the domain name",
    "path_length": "Length of the part after the domain",
    "host_letter_ratio": "Share of letters in the domain name",
    "host_length": "Length of the domain name",
    "host_num_dots": "Number of dots in the domain name",
    "host_hyphens": "Number of hyphens in the domain name",
    "extra_subdomains": "Subdomains in front of the main name (besides www)",
}

# well-known link shorteners: they hide where the link really goes
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "v.gd", "buff.ly",
    "rebrand.ly", "cutt.ly", "shorturl.at", "t.ly", "rb.gy", "tiny.cc", "bl.ink",
    "lnkd.in", "s.id", "shorte.st", "adf.ly", "soo.gd", "clck.ru", "qr.ae",
}


def load_model(path=MODEL_PATH):
    d = np.load(path, allow_pickle=False)
    return {
        "w": d["w"].astype(float),
        "b": float(d["b"]),
        "mean": d["mean"].astype(float),
        "std": d["std"].astype(float),
        "columns": [str(c) for c in d["columns"]],
        "threshold": float(d["threshold"]),
    }


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def score_url(url, model):
    """f(x) = g(w . x + b), plus each feature's contribution w_j * x_scaled_j."""
    feats = url_features_v2(url)
    x = np.array([feats[c] for c in model["columns"]], dtype=float)
    x_scaled = (x - model["mean"]) / model["std"]          # same scaling as training
    contrib = model["w"] * x_scaled                         # reason score of feature j
    z = float(contrib.sum() + model["b"])
    p = float(sigmoid(z))
    return {
        "prob": p,
        "z": z,
        "alert": p >= model["threshold"],                   # predict 1 when f(x) >= threshold
        "contrib": dict(zip(model["columns"], contrib)),
        "values": feats,
    }


def is_short_link(url):
    """True when the host is a known link shortener (a simple rule, no learning)."""
    from urllib.parse import urlparse
    u = str(url).strip()
    host = (urlparse(u if "://" in u else "http://" + u).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host in SHORTENERS


LEVELS = ["Low risk", "Medium risk", "High risk"]


def risk_label(p, threshold, short_link=False):
    """High at or above the alert threshold, Medium from half of it, otherwise Low.
    A short link moves the label up one level, because its destination is hidden."""
    if p >= threshold:
        i = 2
    elif p >= threshold / 2:
        i = 1
    else:
        i = 0
    if short_link:
        i = min(i + 1, 2)
    return LEVELS[i]


def top_reasons(result, n=3):
    """The n features with the biggest push (up or down), biggest first."""
    items = sorted(result["contrib"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:n]
    return [(name, value, result["values"][name]) for name, value in items]