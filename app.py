from pathlib import Path

import joblib
import streamlit as st

from url_features import build_url_features

st.set_page_config(page_title="PhishGuard AI", page_icon="🛡️", layout="centered")

APP_DIR = Path(__file__).resolve().parent
EMAIL_MODEL_PATH = APP_DIR / "models" / "email_model.joblib"
URL_MODEL_PATH = APP_DIR / "models" / "url_model.joblib"


@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


def show_prediction(model_path: Path, user_input: str, item_name: str, is_url: bool = False) -> None:
    if not user_input.strip():
        st.warning(f"Paste {item_name} text first.")
        return

    if not model_path.is_file():
        st.error(
            f"The {item_name} model file is missing. Run `python train.py` from the project "
            "or restore the trained model from the deployment repository."
        )
        return

    try:
        model = load_model(str(model_path))
        model_input = build_url_features(user_input) if is_url else [user_input]
        prediction = model.predict(model_input)[0]
        confidence = float(max(model.predict_proba(model_input)[0]))
    except Exception as exc:
        st.error(f"Could not load or run the {item_name} model: {exc}")
        return

    if str(prediction).strip().lower() == "phishing":
        st.error("Likely phishing")
    else:
        st.success("Likely legitimate")

    st.metric("Predicted-class confidence", f"{confidence:.1%}")
    st.caption("This is an automated warning for review, not a guarantee.")


st.title("🛡️ PhishGuard AI")
st.write("Check pasted email text or a URL for phishing indicators.")

email_tab, url_tab = st.tabs(["Check an email", "Check a URL"])

with email_tab:
    st.subheader("Email checker")
    email_subject = st.text_input("Email subject", key="email_subject")
    email_body = st.text_area(
        "Email body",
        height=220,
        placeholder="Paste the email body...",
        key="email_body",
    )
    if st.button("Check email", type="primary", key="email_button"):
        email_text = "\n".join(part.strip() for part in (email_subject, email_body) if part.strip())
        show_prediction(EMAIL_MODEL_PATH, email_text, "email")

with url_tab:
    st.subheader("URL checker")
    url_text = st.text_input(
        "Paste a URL",
        placeholder="https://example.com",
        key="url_input",
    )
    if st.button("Check URL", type="primary", key="url_button"):
        show_prediction(URL_MODEL_PATH, url_text, "URL", is_url=True)
