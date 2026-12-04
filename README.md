# 📰 Fake News Detection using Sentiment Analysis

A machine learning web app that classifies news articles as **Fake** or **Real** using **TF-IDF text features combined with sentiment analysis**. It includes user login, an admin dashboard and saved prediction history.

## ✨ Features
- Fake / Real news prediction with a confidence score
- Sentiment analysis of every article (compound, positive, negative scores)
- Style features: exclamation marks, ALL-CAPS ratio, question marks, text length
- **User role**: register, log in, check news, view personal history
- **Admin role**: dashboard with charts, all predictions, user management, model performance
- Ablation study showing the effect of sentiment: *sentiment only*, *TF-IDF only* and *TF-IDF + sentiment*
- Custom raspberry and plum theme

## 🛠️ Tech Stack
| Area | Tools |
|---|---|
| Language | Python |
| Machine learning | scikit-learn (TF-IDF, Logistic Regression) |
| Sentiment | VADER (vaderSentiment) |
| Web app | Streamlit |
| Database | SQLite |
| Data | pandas, numpy, scipy |

## 🧠 How It Works
1. The title and text of each article are cleaned.
2. **TF-IDF** (unigrams and bigrams) turns the text into numbers.
3. **VADER** adds sentiment and writing-style features.
4. Both feature sets are combined and a **Logistic Regression** model is trained.
5. The Streamlit app loads the saved model and predicts new articles.

## 📂 Project Structure
```
fake-news-prediction/
├── app.py              # Streamlit app (login, user and admin pages)
├── train.py            # Trains the model and saves metrics
├── features.py         # Text cleaning and sentiment features
├── db.py               # SQLite database (users and predictions)
├── requirements.txt    # Python libraries
├── .streamlit/
│   └── config.toml     # Colour theme
├── data/               # Fake.csv and True.csv (not included)
├── models/             # Saved model (created by train.py)
└── *.png               # Screenshots shown in this README
```

## 📥 Dataset
This project uses the Kaggle dataset **"Fake and Real News Dataset"**. Download it from Kaggle and place `Fake.csv` and `True.csv` inside the `data/` folder. The dataset is not included in this repository.

## 🚀 Installation and Usage
```bash
# 1. Clone the repository
git clone https://github.com/reshmika2020/fake-news-prediction.git
cd fake-news-prediction

# 2. Create and activate a virtual environment (Windows)
py -m venv venv
venv\Scripts\activate

# 3. Install libraries
pip install -r requirements.txt

# 4. Train the model (run once, after adding the dataset to data/)
python train.py

# 5. Start the app
streamlit run app.py
```
The app opens at `http://localhost:8501`.

**Default admin login (demo only):** username `admin`, password `admin123`. Change this password before real use. New users can register from the **Register** tab.

## 📸 Screenshots

### Login
![Login](login.png)

### Register
![Register](register.png)

### Fake News Prediction
![Fake news prediction](Fake%20news.png)

### Real / Positive News Prediction
![Positive news prediction](Positive%20news.png)

### User History
![History](history.png)

## ⚠️ Limitations
- The model learns from US political news from 2016 to 2017, so it may be less accurate on other topics or languages.
- The prediction is a statistical estimate, not a fact-check.
- The dataset leaks the label through the "(Reuters)" prefix, so it is removed during cleaning.

## 🔮 Future Work
- Try deep learning models such as BERT or LSTM
- Add explanations with LIME or SHAP
- Support Tamil and Hindi news
- Add a fact-checking API

## 👩‍💻 Author
GitHub: [@reshmika2020](https://github.com/reshmika2020)
