import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.predict import FRIENDLY, is_short_link, load_model, risk_label, score_url, top_reasons

st.set_page_config(page_title="Phishing URL checker", layout="centered")


@st.cache_resource
def get_model():
    return load_model()


model = get_model()

EXAMPLES = {
    "Real site": "https://www.wikipedia.org",
    "Random-looking URL": "http://xk3q9z7vb.top/a8f2/x9",
    "Lookalike with login words": "http://secure-login.paypa1-verify.com/account/verify",
}

if "url" not in st.session_state:
    st.session_state["url"] = ""


def set_url(value):
    st.session_state["url"] = value


st.title("Phishing URL checker")
st.write("Paste a web address and see how much it looks like a phishing link. "
         "Nothing is opened or visited: only the text of the address is analysed.")

cols = st.columns(len(EXAMPLES))
for col, (label, example) in zip(cols, EXAMPLES.items()):
    col.button(label, on_click=set_url, args=(example,), use_container_width=True)

url = st.text_input("URL to check", key="url", placeholder="https://example.com/page")

if url.strip():
    clean = url.strip()
    result = score_url(clean, model)
    p = result["prob"]
    short = is_short_link(clean)
    label = risk_label(p, model["threshold"], short_link=short)

    st.metric("Phishing risk score", f"{p * 100:.1f}%")
    st.progress(min(max(p, 0.0), 1.0))

    if short:
        st.warning("Short link, destination hidden. The real address behind it is unknown, "
                   "so the caution level is raised by one step. Do not trust the score alone.")

    if label == "High risk":
        st.error(f"{label}: this address looks like phishing.")
    elif label == "Medium risk":
        st.warning(f"{label}: some features look suspicious. Be careful.")
    else:
        st.success(f"{label}: nothing unusual in the address itself (this is not a guarantee).")

    st.subheader("Top three reasons")
    for name, contribution, value in top_reasons(result, 3):
        direction = "raises the risk" if contribution > 0 else "lowers the risk"
        st.write(f"- **{FRIENDLY.get(name, name)}** (value: {value:g}) {direction} "
                 f"(push {contribution:+.2f})")

    t = model["threshold"]
    st.caption(f"Alert line: {t * 100:.0f}%. High risk is at or above it, "
               f"medium is {t * 50:.1f}% to {t * 100:.0f}%, low is below {t * 50:.1f}%. "
               "The score is a ranking from the model, not a literal chance of phishing. "
               "Each push is the feature's weight times its scaled value.")
else:
    st.info("Enter a URL above, or click one of the examples.")

st.info(
    "**What this cannot detect**\n\n"
    "- It only reads the text of the URL. It never looks at the page, so a fake page on a clean-looking address is missed.\n"
    "- Short links (bit.ly and similar) hide the real destination. The app warns about known ones but cannot see behind them.\n"
    "- It does not know how old a domain is, who owns it, or whether it is on a blocklist.\n"
    "- A lookalike of a brand (for example a swapped letter) is only noticed through general features, not by comparing with real brand names.\n"
    "- **HTTPS does not mean safe.** The padlock only means the connection is encrypted, and many phishing sites use it.\n"
    "- Long links to legitimate pages (files, videos, chats) can look suspicious to a model that only reads characters, so false alarms happen.\n"
    "- It was trained on one public dataset, so its patterns may not match new or unusual attacks.\n\n"
    "Use it as a hint, not as a security tool."
)