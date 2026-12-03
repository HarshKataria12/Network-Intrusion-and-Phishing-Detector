import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.predict import load_model, score_url, risk_label, is_short_link

model = load_model(ROOT / "models" / "model.npz")
thr = float(model["threshold"])

# (url, what it really is)
URLS = [
    # legit
    ("https://www.google.com", "legit"),
    ("https://www.wikipedia.org", "legit"),
    ("https://github.com/pallets/flask", "legit"),
    ("https://docs.python.org/3/library/urllib.parse.html", "legit"),
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "legit"),
    ("https://stackoverflow.com/questions/11227809", "legit"),
    ("https://www.amazon.com", "legit"),
    ("https://www.bbc.com/news", "legit"),
    ("https://www.skills.google/paths/118/course_templates/539/video/686127", "legit"),
    ("https://learn.deeplearning.ai/specializations/machine-learning/lesson/uyfti/welcome", "legit"),
    # phishing-style (made-up, not real sites)
    ("http://secure-paypal-login.verify-account.top/signin?id=83921", "phishing"),
    ("http://192.168.44.12/bank/login.php?user=1", "phishing"),
    ("http://amaz0n-account-update.xyz/confirm/password", "phishing"),
    ("http://login.microsoftonline.verify-user.info/update", "phishing"),
    ("http://apple-id-locked.support-center.click/unlock", "phishing"),
    ("http://xk39dj2mq8.top/a1b2c3", "phishing"),
    ("http://secure.bankofamerica.com.account-check.ru/login", "phishing"),
    ("http://netflix-billing-update.co/payment?session=9f8a7", "phishing"),
    # short links
    ("https://bit.ly/3xYzAbC", "short link"),
    ("https://tinyurl.com/y8abcd12", "short link"),
]

print(f"alert line: {thr:.2f}\n")
print(f"{'risk':<12}{'score':>7}  {'truth':<11}url")
wrong = 0
for url, truth in URLS:
    r = score_url(url, model)
    p = r["prob"] if isinstance(r, dict) else r[0]
    short = is_short_link(url)
    label = risk_label(p, thr, short)
    flagged = label.lower().startswith(("high", "medium"))
    bad = (truth == "legit" and flagged) or (truth == "phishing" and not flagged)
    wrong += bad
    print(f"{label:<12}{p:>7.1%}  {truth:<11}{url[:70]}{'   <-- check' if bad else ''}")

print(f"\n{wrong} of {len(URLS)} look wrong (short links are not counted as right or wrong).")