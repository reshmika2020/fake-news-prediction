import re
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_vader = SentimentIntensityAnalyzer()

FEATURE_NAMES = ["compound", "positive", "neutral", "negative",
                 "exclamations", "caps_ratio", "questions", "log_length"]


def clean_text(t):
    t = str(t)
    # The Kaggle dataset leaks the label: real articles start with "CITY (Reuters) -".
    t = re.sub(r"^[^()]{0,80}\(Reuters\)\s*-?\s*", "", t)
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    return t.strip()


def sentiment_features(texts):
    """VADER sentiment + simple style features for a list of texts."""
    rows = []
    for t in texts:
        s = _vader.polarity_scores(t[:3000])
        words = t.split()
        n = max(len(words), 1)
        caps = sum(1 for w in words if len(w) > 2 and w.isupper()) / n
        rows.append([s["compound"], s["pos"], s["neu"], s["neg"],
                     t.count("!"), caps, t.count("?"), np.log1p(n)])
    return np.array(rows, dtype=float)
