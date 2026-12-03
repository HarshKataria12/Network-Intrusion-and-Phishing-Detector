
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.predict import load_model, score_url

url = sys.argv[1] if len(sys.argv) > 1 else "https://claude.ai/chat/3f2a9b8c-7d6e-4f5a-8b9c-0d1e2f3a4b5c"
model = load_model(sys.argv[2]) if len(sys.argv) > 2 else load_model()
r = score_url(url, model)

print(url)
print(f"\nz = sum of pushes + bias = {r['z']:+.2f}   ->   probability {r['prob']:.3f}   "
      f"(alert line {model['threshold']:.2f})")
print(f"bias b = {model['b']:+.2f}\n")
print(f"{'feature':18} {'raw value':>10} {'scaled':>8} {'weight':>8} {'push w*x':>9}")
idx = {c: i for i, c in enumerate(model["columns"])}
for name, push in sorted(r["contrib"].items(), key=lambda kv: -abs(kv[1])):
    i = idx[name]
    scaled = (r["values"][name] - model["mean"][i]) / model["std"][i]
    print(f"{name:18} {r['values'][name]:10.3f} {scaled:+8.2f} {model['w'][i]:+8.2f} {push:+9.2f}")
print("\nPositive push = raises the phishing score, negative = lowers it.")