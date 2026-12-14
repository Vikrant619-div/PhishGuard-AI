from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)


def train(csv_path, text_column, analyzer, model_path):
    df = pd.read_csv(csv_path).dropna(subset=[text_column, "label"])

    x_train, x_test, y_train, y_test = train_test_split(
        df[text_column].astype(str),
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    ngrams = (1, 2) if analyzer == "word" else (3, 5)
    model = make_pipeline(
        TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )

    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    print(f"\nResults for {text_column}:")
    print(classification_report(y_test, predictions))

    joblib.dump(model, model_path)

if __name__ == "__main__":
    train(
        PROJECT_DIR / "phishguard_ai_emails_500.csv",
        "email_text",
        "word",
        MODELS_DIR / "email_model.joblib",
    )

    train(
        PROJECT_DIR / "URL_Dataset1.csv",
        "url",
        "char",
        MODELS_DIR / "url_model.joblib",
    )