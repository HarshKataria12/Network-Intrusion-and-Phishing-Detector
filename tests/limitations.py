
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.predict import load_model, score_url

tag = sys.argv[1] if len(sys.argv) > 1 else "before"
model = load_model(sys.argv[2]) if len(sys.argv) > 2 else load_model()
data = pd.read_csv(ROOT / "data" / "limitations_test.csv")

probs = [score_url(u, model)["prob"] for u in data["url"]]
data["prob"] = probs
data["flagged"] = (data["prob"] >= model["threshold"]).astype(int)

legit = data[data["label"] == 0]
phish = data[data["label"] == 1]
FP = int(legit["flagged"].sum());  TN = len(legit) - FP
TP = int(phish["flagged"].sum());  FN = len(phish) - TP

print(f"model tag: {tag}   threshold: {model['threshold']:.2f}")
print(f"legit : {len(legit)} URLs  ->  flagged (FP) = {FP},  passed (TN) = {TN}")
print(f"phish : {len(phish)} URLs  ->  caught (TP) = {TP},  missed (FN) = {FN}")
print(f"false positive rate = FP / (FP + TN) = {FP / (FP + TN):.3f}")
print(f"recall              = TP / (TP + FN) = {TP / (TP + FN):.3f}")
print("\nLegit URLs that were flagged (the false positives):")
print(legit[legit["flagged"] == 1][["group", "prob", "url"]].to_string(index=False))

out = ROOT / "reports" / f"limitations_{tag}.csv"
data.to_csv(out, index=False)
print("\nsaved:", out)