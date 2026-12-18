import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# keep negations and urgency words; they matter for complaints
KEEP = {"not", "no", "never", "cannot", "nor"}
STOP = set(ENGLISH_STOP_WORDS) - KEEP


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)      # remove urls
    text = re.sub(r"\S+@\S+", " ", text)             # remove emails
    text = re.sub(r"[^a-z\s]", " ", text)            # remove punctuation/digits
    tokens = [t for t in text.split() if t not in STOP and len(t) > 1]
    return " ".join(tokens)


def preprocess_df(df):
    df = df.dropna(subset=["text", "category", "priority"]).drop_duplicates(subset=["text"])
    df = df.copy()
    df["clean_text"] = df["text"].apply(clean_text)
    return df[df["clean_text"].str.len() > 0]