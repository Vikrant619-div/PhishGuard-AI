# PhishGuard AI

PhishGuard AI is a local Streamlit app for reviewing email and URL text with the models in `models/`, and generating typo-style domain variants for manual review.

## Run the app

From the project directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\app.py
```

## What the app does

- **Email scanner:** combines the entered subject and body and passes the text to the existing email model. Email content is not included in session history.
- **URL scanner:** accepts one HTTP(S) URL per line and passes each original URL string to the trained URL model. It does not open submitted links. Scheme, hostname type, subdomain count, HTTPS use, and text length are derived locally from the URL string.
- **Domain lookalike generator:** creates common typo-style variants from the entered domain. Base-domain selection recognizes a limited list of common multi-label suffixes. The generated list is local and is not checked against domain registration, DNS, a reputation feed, or live monitoring service.
- **History and CSV export:** scan verdicts are kept in the current Streamlit session and can be exported or cleared. Email history contains no subject or body.

The URL training script uses the raw `url` column as its only model feature. Dataset columns such as `url_length`, `uses_https`, `has_ip_address`, and `has_subdomain` are not model inputs. The app preserves that inference contract.

No external reputation or metadata API is configured. IP and hosting details, category, brand matching, scan location, page timeout, first/last-seen data outside the current session, and logo detection are reported as unavailable or not checked when they cannot be determined locally. No API keys or secrets are required.

Model verdicts and confidence scores are review signals, not guarantees of safety or maliciousness.

## Deploy on Streamlit Community Cloud

The hosted app uses `app.py` from the `main` branch and loads the two committed model artifacts in `models/`. The matching dependencies are pinned in `requirements.txt`. The training CSVs, local virtual environment, and Streamlit secrets are excluded from Git.

The public app is available at [https://phishguard-ai-vikrant619.streamlit.app/](https://phishguard-ai-vikrant619.streamlit.app/). The shorter `phishguard-ai.streamlit.app` subdomain was already taken when the app was deployed.

To run this version locally on port 8504:

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\app.py --server.port 8504
```
