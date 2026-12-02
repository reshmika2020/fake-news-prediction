import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import hstack, csr_matrix

import db
from features import clean_text, sentiment_features

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("models/model.joblib")


@st.cache_resource
def setup_db():
    db.init_db()
    return True


try:
    setup_db()
except Exception as e:
    st.error(f"Database error: {e}")
    st.stop()


def predict(text):
    m = load_model()
    t = clean_text(text)
    sent = sentiment_features([t])
    X = hstack([m["vec"].transform([t]), csr_matrix(m["scaler"].transform(sent))]).tocsr()
    fake_prob = float(m["clf"].predict_proba(X)[0][1])
    return fake_prob, sent[0]


# ---------------- Login / Register ----------------
if "user" not in st.session_state:
    st.title("📰 Fake News Detection using Sentiment Analysis")
    tab_login, tab_reg = st.tabs(["Login", "Register"])
    with tab_login:
        u = st.text_input("Username", key="lu")
        p = st.text_input("Password", type="password", key="lp")
        if st.button("Login"):
            user = db.login(u, p)
            if user:
                st.session_state["user"] = user
                st.rerun()
            else:
                st.error("Invalid username or password")
    with tab_reg:
        u2 = st.text_input("Choose a username", key="ru")
        p2 = st.text_input("Choose a password (min 6 chars)", type="password", key="rp")
        if st.button("Create account"):
            if len(u2) < 3 or len(p2) < 6:
                st.warning("Username min 3 chars, password min 6 chars.")
            elif db.get_user(u2):
                st.error("Username already taken")
            else:
                db.create_user(u2, p2, "user")
                st.success("Account created. Please log in.")
    st.stop()

user = st.session_state["user"]
is_admin = user["role"] == "admin"

pages = ["Check News", "My History"]
if is_admin:
    pages = ["Dashboard", "Check News", "All Predictions", "Manage Users", "Model Performance"]

st.sidebar.markdown(f"**{user['username']}** ({user['role']})")
page = st.sidebar.radio("Navigate", pages)
if st.sidebar.button("Logout"):
    del st.session_state["user"]
    st.rerun()

# ---------------- Check News ----------------
if page == "Check News":
    st.header("Check a news article")
    text = st.text_area("Paste the headline and article text", height=250)
    if st.button("Analyze"):
        if len(text.strip()) < 30:
            st.warning("Please paste a longer text.")
        else:
            fake_prob, s = predict(text)
            label = "Fake" if fake_prob >= 0.5 else "Real"
            conf = fake_prob if label == "Fake" else 1 - fake_prob
            (st.error if label == "Fake" else st.success)(f"Prediction: {label} news")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Confidence", f"{conf:.1%}")
            c2.metric("Sentiment (compound)", f"{s[0]:+.2f}")
            c3.metric("Positive / Negative", f"{s[1]:.2f} / {s[3]:.2f}")
            c4.metric("Exclamations / CAPS", f"{int(s[4])} / {s[5]:.1%}")
            db.add_prediction(user["id"], text, label, conf, float(s[0]))
            st.caption("Result saved to your history. This is a model estimate, not a fact-check.")

# ---------------- My History ----------------
elif page == "My History":
    st.header("My history")
    rows = db.user_predictions(user["id"])
    if rows:
        df = pd.DataFrame(rows)
        df["content"] = df["content"].str[:120] + "..."
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No predictions yet.")

# ---------------- Admin: Dashboard ----------------
elif page == "Dashboard":
    st.header("Admin dashboard")
    preds = pd.DataFrame(db.all_predictions())
    users = db.list_users()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Users", len(users))
    c2.metric("Predictions", len(preds))
    c3.metric("Fake", int((preds["label"] == "Fake").sum()) if len(preds) else 0)
    c4.metric("Real", int((preds["label"] == "Real").sum()) if len(preds) else 0)
    if len(preds):
        preds["created_at"] = pd.to_datetime(preds["created_at"])
        a, b = st.columns(2)
        with a:
            st.subheader("Fake vs Real")
            st.bar_chart(preds["label"].value_counts())
        with b:
            st.subheader("Average sentiment by label")
            st.bar_chart(preds.groupby("label")["sentiment"].mean())
        st.subheader("Predictions per day")
        st.line_chart(preds.groupby(preds["created_at"].dt.date).size())
        st.subheader("Most active users")
        st.bar_chart(preds["username"].value_counts().head(10))
    else:
        st.info("No predictions yet. Charts appear once users start checking news.")

# ---------------- Admin: All predictions ----------------
elif page == "All Predictions":
    st.header("All predictions")
    df = pd.DataFrame(db.all_predictions())
    if len(df):
        f = st.selectbox("Filter", ["All", "Fake", "Real"])
        if f != "All":
            df = df[df["label"] == f]
        st.dataframe(df, use_container_width=True)
        st.download_button("Download CSV", df.to_csv(index=False), "predictions.csv", "text/csv")
    else:
        st.info("No predictions yet.")

# ---------------- Admin: Manage users ----------------
elif page == "Manage Users":
    st.header("Manage users")
    users = db.list_users()
    st.dataframe(pd.DataFrame(users), use_container_width=True)
    options = {f"{u['username']} (id {u['id']})": u for u in users if u["id"] != user["id"]}
    if options:
        choice = st.selectbox("Select user", list(options))
        target = options[choice]
        c1, c2, c3 = st.columns(3)
        if c1.button("Make admin"):
            db.set_role(target["id"], "admin"); st.rerun()
        if c2.button("Make user"):
            db.set_role(target["id"], "user"); st.rerun()
        if c3.button("Delete user"):
            db.delete_user(target["id"]); st.rerun()
    else:
        st.info("No other users yet.")

# ---------------- Admin: Model performance ----------------
elif page == "Model Performance":
    st.header("Model performance")
    mp = Path("models/metrics.json")
    if not mp.exists():
        st.warning("Run train.py first.")
    else:
        m = json.load(open(mp))
        st.subheader("Ablation: does sentiment help?")
        st.dataframe(pd.DataFrame(m["ablation"]).T.round(4), use_container_width=True)
        st.subheader("Confusion matrix (test set)")
        st.dataframe(pd.DataFrame(m["confusion_matrix"],
                                  index=["True Real", "True Fake"],
                                  columns=["Pred Real", "Pred Fake"]))
        a, b = st.columns(2)
        a.subheader("Top words → Fake"); a.write(", ".join(m["top_fake_words"]))
        b.subheader("Top words → Real"); b.write(", ".join(m["top_real_words"]))
        st.caption(f"Train: {m['n_train']} articles, Test: {m['n_test']} articles")
