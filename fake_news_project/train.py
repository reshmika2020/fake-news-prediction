"""Train locally:  python train.py data/sample_news.csv text label
CSV needs a text column and a label column (fake/real, true/false, 0/1, or LIAR labels)."""
import sys
import pandas as pd
from model_utils import train_model, save_bundle

path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_news.csv"
text_col = sys.argv[2] if len(sys.argv) > 2 else "text"
label_col = sys.argv[3] if len(sys.argv) > 3 else "label"
df = pd.read_csv(path)
bundle, metrics = train_model(df, text_col, label_col)
save_bundle(bundle, metrics)
print(metrics)
