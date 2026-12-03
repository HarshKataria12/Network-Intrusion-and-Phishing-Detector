
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent

LEGIT = {
    "github": [
        "https://github.com/pallets/flask/blob/main/src/flask/app.py",
        "https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/linear_model/_logistic.py",
        "https://github.com/streamlit/streamlit/blob/develop/lib/streamlit/web/bootstrap.py",
        "https://github.com/pandas-dev/pandas/issues/12345",
        "https://github.com/psf/requests/pull/6789/files",
        "https://raw.githubusercontent.com/python/cpython/main/Lib/pathlib.py",
        "https://github.com/torvalds/linux/blob/master/kernel/sched/core.c",
        "https://github.com/numpy/numpy/blob/main/numpy/linalg/linalg.py",
    ],
    "docs": [
        "https://docs.python.org/3/library/urllib.parse.html#urllib.parse.urlparse",
        "https://numpy.org/doc/stable/reference/generated/numpy.dot.html",
        "https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.merge.html",
        "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html",
        "https://docs.streamlit.io/develop/api-reference/widgets/st.text_input",
        "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Array/map",
        "https://spring.io/guides/gs/spring-boot",
        "https://docs.oracle.com/en/java/javase/21/docs/api/java.base/java/util/List.html",
    ],
    "video": [
        "https://www.youtube.com/watch?v=Zx81hGt0pQa&list=PLa1B2c3D4e5F6g7H8",
        "https://youtu.be/Zx81hGt0pQa?si=Kd92LmQ0pXr1",
        "https://www.youtube.com/playlist?list=PLa1B2c3D4e5F6g7H8i9J0",
        "https://vimeo.com/123456789",
        "https://www.twitch.tv/videos/1234567890?t=1h2m3s",
        "https://www.ted.com/talks/some_speaker_the_title_of_a_talk",
        "https://www.loom.com/share/3f2a9b8c7d6e4f5a8b9c0d1e2f3a4b5c",
    ],
    "chat": [
        "https://claude.ai/chat/3f2a9b8c-7d6e-4f5a-8b9c-0d1e2f3a4b5c",
        "https://chatgpt.com/c/67a1b2c3-d4e5-6f70-8192-a3b4c5d6e7f8",
        "https://discord.com/channels/123456789012345678/234567890123456789/345678901234567890",
        "https://app.slack.com/client/T0123ABCD/C0456EFGH",
        "https://teams.microsoft.com/l/message/19:abc123@thread.tacv2/1700000000000?context=%7B%22contextType%22%3A%22chat%22%7D",
        "https://chat.whatsapp.com/Kd92LmQ0pXr1aB3cD4eF5g",
        "https://t.me/some_group/12345",
    ],
}

csv = Path(sys.argv[1])
df = pd.read_csv(csv, usecols=["URL", "label"]).drop_duplicates(subset="URL").reset_index(drop=True)
df["is_phishing"] = 1 - df["label"]                       # original: 1 = legit, so flip
idx = np.arange(len(df))
_, test_idx = train_test_split(idx, test_size=0.2, stratify=df["is_phishing"], random_state=42)
test = df.iloc[test_idx]
phish_30 = test[test["is_phishing"] == 1]["URL"].sample(30, random_state=42).tolist()

rows = [(u, 0, g) for g, urls in LEGIT.items() for u in urls]
rows += [(u, 1, "phishing_test_split") for u in phish_30]
out = ROOT / "data" / "limitations_test.csv"
out.parent.mkdir(exist_ok=True)
pd.DataFrame(rows, columns=["url", "label", "group"]).to_csv(out, index=False)
print(f"saved {out}  ({sum(1 for r in rows if r[1] == 0)} legit, {sum(1 for r in rows if r[1] == 1)} phishing)")