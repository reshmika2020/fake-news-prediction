"""Shared NLP code: sentiment features + TF-IDF + Logistic Regression.
Label convention: 0 = Fake, 1 = Real
"""
import re
import json
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _vader = SentimentIntensityAnalyzer()
except ImportError:  # tiny fallback so the project still runs without VADER
    _vader = None
    _POS = {"good", "great", "win", "success", "improve", "growth", "safe", "positive", "agree", "support", "benefit"}
    _NEG = {"bad", "shock", "shocking", "fraud", "lie", "lies", "hoax", "scandal", "danger", "dangerous", "crisis",
            "attack", "fake", "secret", "exposed", "terrible", "corrupt", "destroy", "outrage", "banned"}

FAKE_WORDS = {"0": "Fake", "1": "Real"}


def sentiment_scores(text):
    text = str(text)
    if _vader is not None:
        s = _vader.polarity_scores(text)
        return {"neg": s["neg"], "neu": s["neu"], "pos": s["pos"], "compound": s["compound"]}
    words = re.findall(r"[a-z']+", text.lower())
    n = max(len(words), 1)
    pos = sum(w in _POS for w in words) / n
    neg = sum(w in _NEG for w in words) / n
    comp = max(-1.0, min(1.0, (pos - neg) * 5))
    return {"neg": neg, "neu": max(0.0, 1 - pos - neg), "pos": pos, "compound": comp}


def sentiment_label(compound):
    if compound >= 0.05:
        return "Positive"
    if compound <= -0.05:
        return "Negative"
    return "Neutral"


def style_features(text):
    text = str(text)
    letters = [c for c in text if c.isalpha()]
    caps_ratio = sum(c.isupper() for c in letters) / max(len(letters), 1)
    return [text.count("!"), caps_ratio, np.log1p(len(text))]


def dense_features(texts):
    rows = []
    for t in texts:
        s = sentiment_scores(t)
        rows.append([s["neg"], s["neu"], s["pos"], s["compound"]] + style_features(t))
    return np.array(rows, dtype=float)


def normalize_label(v):
    """Convert many label styles (fake/real, true/false, LIAR 6-class, 0/1) to 0=Fake, 1=Real."""
    s = str(v).strip().lower()
    fake = {"fake", "false", "0", "barely-true", "pants-fire", "pants on fire", "unreliable", "f"}
    real = {"real", "true", "1", "mostly-true", "half-true", "reliable", "t"}
    if s in fake:
        return 0
    if s in real:
        return 1
    raise ValueError(f"Unknown label value: {v!r}")


def train_model(df, text_col="text", label_col="label", test_size=0.2, seed=42):
    df = df[[text_col, label_col]].dropna().copy()
    df["y"] = df[label_col].map(normalize_label)
    df[text_col] = df[text_col].astype(str)
    X_tr, X_te, y_tr, y_te = train_test_split(df[text_col], df["y"], test_size=test_size,
                                              random_state=seed, stratify=df["y"])
    vec = TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    scaler = MinMaxScaler()
    Xt = hstack([vec.fit_transform(X_tr), csr_matrix(scaler.fit_transform(dense_features(X_tr)))]).tocsr()
    clf = LogisticRegression(max_iter=1000, C=2.0)
    clf.fit(Xt, y_tr)
    Xe = hstack([vec.transform(X_te), csr_matrix(scaler.transform(dense_features(X_te)))]).tocsr()
    pred = clf.predict(Xe)
    p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="binary", zero_division=0)
    metrics = {
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f), 4),
        "confusion_matrix": confusion_matrix(y_te, pred, labels=[0, 1]).tolist(),
        "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
    }
    bundle = {"vectorizer": vec, "scaler": scaler, "clf": clf}
    return bundle, metrics


def save_bundle(bundle, metrics, model_path="model/model.pkl", metrics_path="model/metrics.json"):
    joblib.dump(bundle, model_path)
    with open(metrics_path, "w") as fh:
        json.dump(metrics, fh, indent=2)


def load_bundle(model_path="model/model.pkl"):
    return joblib.load(model_path)


def predict(bundle, texts):
    texts = [str(t) for t in texts]
    X = hstack([bundle["vectorizer"].transform(texts),
                csr_matrix(bundle["scaler"].transform(dense_features(texts)))]).tocsr()
    proba = bundle["clf"].predict_proba(X)
    out = []
    for t, pr in zip(texts, proba):
        y = int(np.argmax(pr))
        s = sentiment_scores(t)
        out.append({"label": "Real" if y == 1 else "Fake", "confidence": round(float(pr[y]) * 100, 1),
                    "compound": round(s["compound"], 3), "sentiment": sentiment_label(s["compound"])})
    return out
