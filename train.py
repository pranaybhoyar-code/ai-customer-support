import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocess import preprocess_df


def build():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def train_target(df, target, out_file):
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["clean_text"], df[target], test_size=0.2, random_state=42, stratify=df[target]
    )
    model = build().fit(X_tr, y_tr)
    print(f"\n=== {target.upper()} ===")
    print(classification_report(y_te, model.predict(X_te)))
    joblib.dump(model, out_file)


if __name__ == "__main__":
    df = preprocess_df(pd.read_csv("complaints.csv"))
    print("Rows after preprocessing:", len(df))
    train_target(df, "category", "category_model.pkl")
    train_target(df, "priority", "priority_model.pkl")
    print("\nModels saved.")