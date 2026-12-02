# Fake News Detection using Sentiment Analysis

Web app (Flask) + Colab training notebook. Classifies news text as **Fake** or **Real** using
TF-IDF text features combined with sentiment (VADER) and writing-style features (exclamation marks, CAPS ratio, length),
fed into Logistic Regression.

## Features
- Register / login, roles: **user** and **admin**
- Check a single article (label, confidence %, sentiment)
- **CSV upload** for batch checking, with downloadable results
- **Dashboard** (Chart.js): Fake vs Real, sentiment by class, checks per day, average sentiment
- Admin panel: model metrics, user management, all predictions, **retrain** from an uploaded CSV or LIAR `train.tsv`
- History of your own checks

## Run locally
```
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000 - default admin: **admin / admin123** (change it in `app.py`/DB before real use).

## Train on a real dataset (Colab)
1. Open `colab/fake_news_training.ipynb` in Google Colab.
2. Set `DATASET` to `LIAR` (auto-downloads, no Kaggle), `ISOT` (upload Fake.csv + True.csv) or `CSV`.
3. Run all cells, then download `model.pkl` and `metrics.json`.
4. Put them into the `model/` folder and restart the app.

If you get a scikit-learn version warning when loading `model.pkl`, either install the same version used in Colab
(`pip install scikit-learn==<colab version>`) or simply retrain from the **Admin > Retrain** page by uploading the dataset.

## CSV formats
- Batch check: any CSV with a text column (default name `text`).
- Retrain: CSV with `text` and `label` (fake/real, true/false, 0/1). LIAR labels are mapped as
  true / mostly-true / half-true -> Real, barely-true / false / pants-fire -> Fake.

## Notes
- `data/sample_news.csv` is a small **synthetic demo** set so the app works out of the box; its accuracy is not meaningful. Use LIAR or ISOT for real results.
- LIAR is short political statements, so expect ~60-65% accuracy with TF-IDF. ISOT news articles give 95%+ but partly because of source/style leakage, so mention this in your report.
- Set a strong `SECRET_KEY` environment variable for deployment.
