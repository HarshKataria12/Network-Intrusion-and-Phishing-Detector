
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import url_features_v2

V1 = ["url_length", "domain_length", "tld_length", "num_dots", "subdomain_count", "digit_ratio",
      "letter_ratio", "num_special", "num_equals", "num_qmark", "num_ampersand", "has_ip",
      "is_https", "entropy", "risky_words"]
V2 = [c for c in V1 if c not in ("entropy", "digit_ratio")] + \
     ["host_entropy", "host_digit_ratio", "host_vowel_ratio", "path_length"]
V3 = ["host_length", "tld_length", "extra_subdomains", "host_num_dots", "host_hyphens", "host_digit_ratio",
      "host_letter_ratio", "host_entropy", "host_vowel_ratio", "has_ip", "is_https", "risky_words"]
CONFIGS = {
    "v1_baseline": V1,
    "v2_host_path": V2,
    "v2_no_https": [c for c in V2 if c != "is_https"],
    "v3_host_only": V3,
}
C_FN, C_FP = 5, 1


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def train_l2(X, y, alpha=1.0, n_iter=30000, lam=100.0, tol=1e-10):
    """Batch gradient descent with L2 regularisation, simultaneous update of w and b."""
    m, n = X.shape
    w, b, prev = np.zeros(n), 0.0, None
    for _ in range(n_iter):
        f = sigmoid(X @ w + b)
        err = f - y
        dw = X.T @ err / m + (lam / m) * w
        db = err.mean()
        eps = 1e-12
        J = -np.mean(y * np.log(f + eps) + (1 - y) * np.log(1 - f + eps)) + lam / (2 * m) * np.sum(w ** 2)
        if prev is not None and prev - J < tol:
            break
        prev = J
        w = w - alpha * dw
        b = b - alpha * db
    return w, b


def counts(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return tp, fp, fn, tn


def pick_threshold(y, p):
    """Lowest total cost C_FN*FN + C_FP*FP; middle one of the ties."""
    ts = np.round(np.arange(0.05, 0.951, 0.05), 2)
    costs = []
    for t in ts:
        _, fp, fn, _ = counts(y, p, t)
        costs.append(C_FN * fn + C_FP * fp)
    best = [t for t, c in zip(ts, costs) if c == min(costs)]
    return float(best[len(best) // 2])


def ratio(a, b):
    return a / b if b else 0.0


def main():
    csv = Path(sys.argv[1])
    n_iter = int(sys.argv[2]) if len(sys.argv) > 2 else 30000

    # ---- data: same steps as Day 1 (flip label, drop duplicates, stratified 80/20 split, seed 42)
    df = pd.read_csv(csv, usecols=["URL", "label"]).drop_duplicates(subset="URL")
    df["is_phishing"] = 1 - df["label"]                     # original: 1 = legit, so flip
    lim_path = ROOT / "data" / "limitations_test.csv"
    lim = pd.read_csv(lim_path) if lim_path.exists() else None
    if lim is not None:
        df = df[~df["URL"].isin(set(lim["url"]))]           # keep the limitations URLs out of training AND test
    print(f"{len(df)} URLs after dropping duplicates" + (" and the limitations set" if lim is not None else ""))

    t0 = time.time()
    feats = pd.DataFrame([url_features_v2(u) for u in df["URL"]], index=df.index)
    print(f"features computed in {time.time() - t0:.0f}s")
    y_all = df["is_phishing"].to_numpy(dtype=float)
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y_all, random_state=42)
    y_tr, y_te = y_all[idx_tr], y_all[idx_te]

    lim_feats = pd.DataFrame([url_features_v2(u) for u in lim["url"]]) if lim is not None else None
    y_lim = lim["label"].to_numpy(dtype=float) if lim is not None else None

    rows = []
    for name, cols in CONFIGS.items():
        X = feats[cols].to_numpy(dtype=float)
        X_tr, X_te = X[idx_tr], X[idx_te]
        mean = X_tr.mean(axis=0)
        std = X_tr.std(axis=0); std = np.where(std == 0, 1.0, std)      # training statistics only
        s_tr, s_te = (X_tr - mean) / std, (X_te - mean) / std

        t0 = time.time()
        w, b = train_l2(s_tr, y_tr, n_iter=n_iter)
        p_tr, p_te = sigmoid(s_tr @ w + b), sigmoid(s_te @ w + b)
        thr = pick_threshold(y_tr, p_tr)

        tp, fp, fn, tn = counts(y_te, p_te, thr)
        row = {"model": name, "features": len(cols), "threshold": thr,
               "precision": round(ratio(tp, tp + fp), 4), "recall": round(ratio(tp, tp + fn), 4),
               "FP": fp, "FN": fn, "FPR": round(ratio(fp, fp + tn), 4)}
        if lim is not None:
            s_lim = (lim_feats[cols].to_numpy(dtype=float) - mean) / std
            p_lim = sigmoid(s_lim @ w + b)
            ltp, lfp, lfn, ltn = counts(y_lim, p_lim, thr)
            row.update({"lim_FP": lfp, "lim_FPR": round(ratio(lfp, lfp + ltn), 3),
                        "lim_recall": round(ratio(ltp, ltp + lfn), 3)})
        rows.append(row)

        np.savez(ROOT / "models" / f"model_{name}.npz", w=w, b=b, mean=mean, std=std,
                 columns=np.array(cols), threshold=thr)
        print(f"  trained {name:13} in {time.time() - t0:.0f}s, threshold {thr:.2f}")

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n" + res.to_string(index=False))
    (ROOT / "reports").mkdir(exist_ok=True)
    res.to_csv(ROOT / "reports" / "compare_models.csv", index=False)
    print("\nsaved reports/compare_models.csv and models/model_<name>.npz")

    a = res[res["model"] == "v2_host_path"].iloc[0]
    c = res[res["model"] == "v2_no_https"].iloc[0]
    dp, dr = a["precision"] - c["precision"], a["recall"] - c["recall"]
    print(f"\nis_https check: precision changes by {dp:+.4f}, recall by {dr:+.4f} when it is kept.")
    if abs(dp) < 0.005 and abs(dr) < 0.005:
        print("-> it adds almost nothing: drop it (use v2_no_https).")
    else:
        print("-> it changes the numbers: look at the table before deciding.")


if __name__ == "__main__":
    main()