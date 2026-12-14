# PhishGuard AI

A Streamlit app that applies local machine-learning models to pasted email and URL text. Predictions are warnings for review, not guarantees. Submitted URLs are never opened.

## Run locally

Use Python 3.12 and PowerShell from this project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m streamlit run .\app.py
```

The trained models are saved in `models/`. The source datasets in `data/` are used for training but are excluded from GitHub by `.gitignore`.

## Model inputs

- **Email model:** the combined text of the email subject and body.
- **URL model:** a one-row DataFrame containing the original URL string and all four indicators used by `train.py`: `url_length`, `uses_https`, `has_ip_address`, and `has_subdomain`. `url_features.py` is shared by the app and training pipeline to keep extraction consistent. The app does not fetch URLs or perform DNS/reputation lookups.

The URL domain-grouped holdout split uses `tldextract` with its bundled suffix list and no network refresh.

## Streamlit Community Cloud

Deploy `app.py` from the repository root and use Python 3.12. Keep `models/email_model.joblib` and `models/url_model.joblib` in the repository so the hosted app can load them. Do not upload `.venv`, `.env`, Streamlit secrets, or the training CSVs.

No external API keys or secrets are required. The app does not provide live IP/hosting enrichment, reputation lookups, brand matching, page inspection, logo recognition, or domain monitoring.
