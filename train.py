from pathlib import Path
from urllib.parse import urlsplit

import joblib
import pandas as pd
import tldextract
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from url_features import URL_INDICATOR_COLUMNS, build_url_features

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Use tldextract's bundled Public Suffix List snapshot; no network fetch is needed.
DOMAIN_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True,
)


def print_report(name, model, x_test, y_test):
    predictions = model.predict(x_test)
    print(f"\n{name} evaluation:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=["legitimate", "phishing"],
            zero_division=0,
        )
    )


def train_email_model():
    csv_path = DATA_DIR / "phishguard_ai_emails_500.csv"
    df = pd.read_csv(csv_path).dropna(subset=["email_text", "label"])
    x_train, x_test, y_train, y_test = train_test_split(
        df["email_text"].astype(str),
        df["label"].astype(str),
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    model = make_pipeline(
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2)),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(x_train, y_train)
    print_report("Email", model, x_test, y_test)
    joblib.dump(model, MODEL_DIR / "email_model.joblib")


def domain_group(url):
    """Return the registrable domain for grouping URLs in the holdout split."""
    value = str(url).strip()
    parsed = urlsplit(value if "://" in value else f"//{value}")
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return value.lower()

    extracted = DOMAIN_EXTRACTOR(host)
    return extracted.top_domain_under_public_suffix or host


def train_url_model():
    csv_path = DATA_DIR / "URL_Dataset1.csv"
    df = pd.read_csv(csv_path).dropna(subset=["url", "label"]).copy()
    numeric_columns = list(URL_INDICATOR_COLUMNS)
    required_columns = ["url", "label"]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"URL dataset is missing columns: {', '.join(missing)}")

    df["url"] = df["url"].astype(str)
    df["label"] = df["label"].astype(str)
    derived_features = pd.DataFrame(
        [
            build_url_features(url).iloc[0].to_dict()
            for url in df["url"]
        ],
        index=df.index,
    )
    df[numeric_columns] = derived_features[numeric_columns]

    # Keep every URL under a registrable domain in just one side of the split.
    groups = df["url"].map(domain_group)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_indices, test_indices = next(splitter.split(df, df["label"], groups))
    train_df = df.iloc[train_indices]
    test_df = df.iloc[test_indices]

    features = ColumnTransformer(
        transformers=[
            (
                "url_char_ngrams",
                TfidfVectorizer(analyzer="char", ngram_range=(3, 5)),
                "url",
            ),
            ("url_indicators", StandardScaler(), numeric_columns),
        ]
    )
    model = make_pipeline(
        features,
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(train_df, train_df["label"])
    print("URL split label counts:")
    print("Train:", train_df["label"].value_counts().to_dict())
    print("Test: ", test_df["label"].value_counts().to_dict())
    print_report("URL (domain-grouped holdout)", model, test_df, test_df["label"])
    joblib.dump(model, MODEL_DIR / "url_model.joblib")


if __name__ == "__main__":
    train_email_model()
    train_url_model()
    print(f"\nSaved models in: {MODEL_DIR.resolve()}")
