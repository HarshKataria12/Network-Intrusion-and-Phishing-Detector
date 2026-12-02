"""Load the saved model and score one URL. Used by the notebook and by the Streamlit app."""
from pathlib import Path

import numpy as np

from src.features import url_features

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
    feats = url_features(url)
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


def risk_label(p, threshold):
    if p >= threshold:
        return "High risk"
    if p >= threshold / 2:
        return "Medium risk"
    return "Low risk"


def top_reasons(result, n=3):
    """The n features with the biggest push (up or down), biggest first."""
    items = sorted(result["contrib"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:n]
    return [(name, value, result["values"][name]) for name, value in items]