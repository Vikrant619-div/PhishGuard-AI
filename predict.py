from pathlib import Path

import joblib

PROJECT_DIR = Path(__file__).resolve().parent
EMAIL_MODEL = joblib.load(PROJECT_DIR / "models" / "email_model.joblib")
URL_MODEL = joblib.load(PROJECT_DIR / "models" / "url_model.joblib")


def predict_email(email_text):
    prediction = EMAIL_MODEL.predict([email_text])[0]
    confidence = max(EMAIL_MODEL.predict_proba([email_text])[0])
    return prediction, confidence


def predict_url(url):
    prediction = URL_MODEL.predict([url])[0]
    confidence = max(URL_MODEL.predict_proba([url])[0])
    return prediction, confidence


def predict_both(email_text=None, url=None):
    result = {}

    if email_text:
        prediction, confidence = predict_email(email_text)
        result["email"] = {
            "prediction": prediction,
            "confidence": round(float(confidence), 4),
        }

    if url:
        prediction, confidence = predict_url(url)
        result["url"] = {
            "prediction": prediction,
            "confidence": round(float(confidence), 4),
        }

    return result


if __name__ == "__main__":
    email = "Your account was suspended. Verify your password immediately: http://example-login.com"
    url = "https://www.facebook.com/people/example"

    combined = predict_both(email, url)
    print(combined)
