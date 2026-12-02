"""Train the fake news model. Needs data/Fake.csv and data/True.csv."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from features import FEATURE_NAMES, clean_text, sentiment_features

DATA, MODELS = Path("data"), Path("models")
MODELS.mkdir(exist_ok=True)

print("Loading data...")
fake = pd.read_csv(DATA / "Fake.csv")
real = pd.read_csv(DATA / "True.csv")
fake["label"], real["label"] = 1, 0          # 1 = fake, 0 = real
df = pd.concat([fake, real], ignore_index=True)
df["content"] = df["title"].fillna("") + ". " + df["text"].fillna("").map(clean_text)
df = df[df["content"].str.len() > 30].drop_duplicates(subset="content").reset_index(drop=True)
print("Articles:", len(df), "| fake:", int(df.label.sum()), "| real:", int((df.label == 0).sum()))

X_train, X_test, y_train, y_test = train_test_split(
    df["content"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)

print("TF-IDF...")
vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2),
                      stop_words="english", min_df=5, sublinear_tf=True)
Xtr_t = vec.fit_transform(X_train)
Xte_t = vec.transform(X_test)

print("Sentiment features (takes a minute or two)...")
scaler = MinMaxScaler(clip=True)
Xtr_s = scaler.fit_transform(sentiment_features(X_train.tolist()))
Xte_s = scaler.transform(sentiment_features(X_test.tolist()))


def evaluate(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary")
    return {"accuracy": accuracy_score(y, p), "precision": pr, "recall": rc, "f1": f1}


combos = {
    "Sentiment only": (csr_matrix(Xtr_s), csr_matrix(Xte_s)),
    "TF-IDF only": (Xtr_t, Xte_t),
    "TF-IDF + Sentiment": (hstack([Xtr_t, csr_matrix(Xtr_s)]).tocsr(),
                           hstack([Xte_t, csr_matrix(Xte_s)]).tocsr()),
}

ablation, final_clf, final_pred = {}, None, None
for name, (Xtr, Xte) in combos.items():
    clf = LogisticRegression(max_iter=2000, C=5)
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xte)
    ablation[name] = evaluate(y_test, pred)
    print(f"{name:20s}", {k: round(v, 4) for k, v in ablation[name].items()})
    if name == "TF-IDF + Sentiment":
        final_clf, final_pred = clf, pred

# Top words driving each class
vocab = vec.get_feature_names_out()
coef = final_clf.coef_[0][:len(vocab)]
top_fake = [vocab[i] for i in np.argsort(coef)[-15:][::-1]]
top_real = [vocab[i] for i in np.argsort(coef)[:15]]

metrics = {
    "ablation": ablation,
    "confusion_matrix": confusion_matrix(y_test, final_pred).tolist(),  # rows: true Real, Fake
    "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    "top_fake_words": top_fake, "top_real_words": top_real,
    "feature_names": FEATURE_NAMES,
}
json.dump(metrics, open(MODELS / "metrics.json", "w"), indent=2)
joblib.dump({"vec": vec, "scaler": scaler, "clf": final_clf}, MODELS / "model.joblib")
print("Saved models/model.joblib and models/metrics.json")
