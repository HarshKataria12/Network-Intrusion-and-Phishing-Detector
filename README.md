# Phishing URL checker

**Live app:** _not deployed yet. Add the link here after deploying to Streamlit Community Cloud._

Paste a web address and the app says how much it looks like a phishing link, and gives the top three reasons.
It only reads the **text of the URL**. It never opens the page.

## Run it locally

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python -m streamlit run app/app.py

## How it works

1. **Features** (`src/features.py`): numbers computed from the URL text, such as length of the domain name, share of letters and digits in it, randomness (entropy), subdomains besides `www`, hyphens, risky words (login, verify, secure, account), whether it uses https, and an IP address instead of a name.
2. **Model**: logistic regression written from scratch with NumPy (gradient descent, L2 regularisation), checked against scikit-learn. Features are scaled with training-set statistics only.
3. **Alert line**: chosen with a cost rule, not left at 50%. A missed phishing URL counts 5 times as bad as a false alarm, and each model picks the line with the lowest total cost on the training data.
4. **Reasons**: for each feature, weight times scaled value. The three biggest pushes are shown.
5. **Short links** (bit.ly and similar) get a warning and a higher caution level, because the destination is hidden.

## Results

Data: PhiUSIIL phishing URL dataset (134,850 legitimate and 100,945 phishing URLs), de-duplicated, stratified 80/20 split, seed 42.

**Model written from scratch vs scikit-learn** (test split, alert line 0.5):

| | precision | recall | FP | FN |
|---|---|---|---|---|
| from scratch | 0.9788 | 0.9233 | 403 | 1542 |
| scikit-learn | 0.9789 | 0.9233 | 401 | 1542 |

**Limitations test** (`data/limitations_test.csv`): 30 legitimate deep links (GitHub files, docs pages, videos, chat links, written by hand) and 30 phishing URLs from the test split.

| model | test precision | test recall | test misses | test false alarms | safe deep links flagged | phishing caught |
|---|---|---|---|---|---|---|
| v1: 15 URL features | 0.896 | 0.987 | 264 | 2,299 | 30 of 30 | 30 of 30 |
| v2: host and path split | 0.901 | 0.986 | 278 | 2,173 | 30 of 30 | 30 of 30 |
| v2 without `is_https` | 0.672 | 0.901 | 1,997 | 8,821 | 30 of 30 | 24 of 30 |
| **v3: host only (used by the app)** | 0.906 | 0.888 | 2,244 | 1,860 | 8 of 30 | 27 of 30 |

Full table: `reports/compare_models.csv`.

## What I found, and what this cannot detect

- **The first model flagged every legitimate deep link.** In this dataset almost all legitimate URLs are plain `https://www.` homepages. A long path, digits or a missing `www.` therefore looked like phishing.
- **Scoring only the host helped** (30 of 30 false alarms down to 8 of 30), but it costs recall on the test split (0.99 down to 0.89), so the app misses more phishing than the first model did.
- **The 8 remaining false alarms** are links with a subdomain such as `docs.` or `app.`, which the training data hardly shows for legitimate sites.
- **`is_https` is kept** because dropping it cost a lot of precision. That is also a dataset habit: nearly all legitimate sites in the data use https. **HTTPS does not mean safe**, and the app says so.
- The limitations set is small (30 safe links) and was used to choose the model, so its numbers are optimistic.
- The app reads URL text only. It cannot see the page, the age or owner of a domain, or blocklists. It cannot see behind short links. A brand lookalike is noticed only through general features.
- The score is a ranking from the model, not a literal chance of phishing: the training data is 43% phishing, which real traffic is not.
- It was trained on one public dataset, so new or unusual attacks may not look like its examples. Use it as a hint, not as a security tool.

## Project layout

    app/app.py                   Streamlit page
    src/features.py              URL text -> numbers
    src/predict.py               load model, score a URL, reasons, short-link rule
    models/model.npz             the model the app loads (weights, scaling numbers, alert line)
    models/model_*.npz           the other models from the comparison
    scripts/compare_models.py    trains and compares the four models
    scripts/build_limitations.py builds data/limitations_test.csv
    tests/diagnose.py            shows each feature's push for one URL
    tests/limitations.py         scores the limitations set with a saved model
    notebooks/                   exploration, Day 2 model from scratch, limitations notebook
    reports/                     metrics tables

To rerun the comparison, put `PhiUSIIL_Phishing_URL_Dataset.csv` in `data/` and run `python scripts/compare_models.py data/PhiUSIIL_Phishing_URL_Dataset.csv`.

## Data and credit

PhiUSIIL Phishing URL Dataset, Arvind Prasad and Shalini Chandra. "PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning", Computers & Security, 2023, https://doi.org/10.1016/j.cose.2023.103545. Available from the UCI Machine Learning Repository (dataset 967). Check the dataset page for its terms of use.
The phishing URLs in `data/limitations_test.csv` are real entries from that dataset. Do not open them.