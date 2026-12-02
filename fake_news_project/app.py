import os, io, uuid, json, sqlite3
from datetime import datetime
from functools import wraps
import pandas as pd
from flask import (Flask, render_template, request, redirect, url_for, session, flash, g, send_from_directory)
from werkzeug.security import generate_password_hash, check_password_hash
from model_utils import load_bundle, predict, train_model, save_bundle

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-key")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
DB = os.path.join(BASE, "app.db")
OUT = os.path.join(BASE, "outputs")
MODEL_PATH = os.path.join(BASE, "model", "model.pkl")
METRICS_PATH = os.path.join(BASE, "model", "metrics.json")
os.makedirs(OUT, exist_ok=True)
BUNDLE = {"m": load_bundle(MODEL_PATH) if os.path.exists(MODEL_PATH) else None}


# ---------- database ----------
def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_):
    d = g.pop("db", None)
    if d is not None:
        d.close()


def init_db():
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'user', created TEXT);
    CREATE TABLE IF NOT EXISTS predictions(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, text TEXT,
        label TEXT, confidence REAL, sentiment TEXT, compound REAL, source TEXT, created TEXT);
    """)
    if not con.execute("SELECT 1 FROM users WHERE role='admin'").fetchone():
        con.execute("INSERT INTO users(username,password_hash,role,created) VALUES(?,?,?,?)",
                    ("admin", generate_password_hash("admin123"), "admin", datetime.now().isoformat(timespec="seconds")))
    con.commit(); con.close()


# ---------- auth helpers ----------
def login_required(role=None):
    def deco(f):
        @wraps(f)
        def wrapper(*a, **kw):
            if "uid" not in session:
                return redirect(url_for("login"))
            if role and session.get("role") != role:
                flash("Admin access only.", "error")
                return redirect(url_for("dashboard"))
            return f(*a, **kw)
        return wrapper
    return deco


def save_predictions(rows, source):
    now = datetime.now().isoformat(timespec="seconds")
    db().executemany(
        "INSERT INTO predictions(user_id,text,label,confidence,sentiment,compound,source,created) VALUES(?,?,?,?,?,?,?,?)",
        [(session["uid"], t[:2000], r["label"], r["confidence"], r["sentiment"], r["compound"], source, now)
         for t, r in rows])
    db().commit()


# ---------- routes ----------
@app.route("/")
def home():
    return redirect(url_for("dashboard" if "uid" in session else "login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        u, p = request.form["username"].strip(), request.form["password"]
        if len(u) < 3 or len(p) < 6:
            flash("Username min 3 chars, password min 6 chars.", "error")
        else:
            try:
                db().execute("INSERT INTO users(username,password_hash,role,created) VALUES(?,?,?,?)",
                             (u, generate_password_hash(p), "user", datetime.now().isoformat(timespec="seconds")))
                db().commit()
                flash("Account created. Please log in.", "ok")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("Username already taken.", "error")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        row = db().execute("SELECT * FROM users WHERE username=?", (request.form["username"].strip(),)).fetchone()
        if row and check_password_hash(row["password_hash"], request.form["password"]):
            session.update(uid=row["id"], username=row["username"], role=row["role"])
            return redirect(url_for("dashboard"))
        flash("Invalid username or password.", "error")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/predict", methods=["GET", "POST"])
@login_required()
def predict_page():
    result = text = None
    if request.method == "POST":
        text = request.form.get("text", "").strip()
        if not text:
            flash("Please paste some news text.", "error")
        elif BUNDLE["m"] is None:
            flash("No trained model found. Train one first.", "error")
        else:
            result = predict(BUNDLE["m"], [text])[0]
            save_predictions([(text, result)], "single")
    return render_template("predict.html", result=result, text=text)


@app.route("/upload", methods=["GET", "POST"])
@login_required()
def upload():
    table = None; download = None
    if request.method == "POST":
        f = request.files.get("file")
        col = request.form.get("column", "text").strip() or "text"
        if not f or not f.filename.lower().endswith(".csv"):
            flash("Please choose a .csv file.", "error")
        elif BUNDLE["m"] is None:
            flash("No trained model found.", "error")
        else:
            try:
                df = pd.read_csv(f)
                if col not in df.columns:
                    flash(f"Column '{col}' not found. Columns: {', '.join(df.columns)}", "error")
                else:
                    df = df.dropna(subset=[col]).head(5000)
                    res = predict(BUNDLE["m"], df[col].tolist())
                    save_predictions(list(zip(df[col].astype(str), res)), "csv")
                    df["prediction"] = [r["label"] for r in res]
                    df["confidence_%"] = [r["confidence"] for r in res]
                    df["sentiment"] = [r["sentiment"] for r in res]
                    name = f"results_{uuid.uuid4().hex[:8]}.csv"
                    df.to_csv(os.path.join(OUT, name), index=False)
                    download = name
                    table = df.head(50).to_dict("records")
                    flash(f"Classified {len(df)} rows.", "ok")
            except Exception as e:
                flash(f"Could not read CSV: {e}", "error")
    return render_template("upload.html", table=table, download=download)


@app.route("/download/<name>")
@login_required()
def download(name):
    return send_from_directory(OUT, os.path.basename(name), as_attachment=True)


@app.route("/history")
@login_required()
def history():
    rows = db().execute("SELECT * FROM predictions WHERE user_id=? ORDER BY id DESC LIMIT 200", (session["uid"],)).fetchall()
    return render_template("history.html", rows=rows)


@app.route("/dashboard")
@login_required()
def dashboard():
    admin = session["role"] == "admin"
    where, args = ("", ()) if admin else ("WHERE user_id=?", (session["uid"],))
    q = lambda sql, a=args: db().execute(sql.format(w=where), a).fetchall()
    labels = {r["label"]: r["n"] for r in q("SELECT label, COUNT(*) n FROM predictions {w} GROUP BY label")}
    sent = {}
    for r in q("SELECT label, sentiment, COUNT(*) n FROM predictions {w} GROUP BY label, sentiment"):
        sent.setdefault(r["label"], {})[r["sentiment"]] = r["n"]
    daily = q("SELECT substr(created,1,10) d, label, COUNT(*) n FROM predictions {w} GROUP BY d, label ORDER BY d")
    days = sorted({r["d"] for r in daily})
    series = {lab: [next((r["n"] for r in daily if r["d"] == d and r["label"] == lab), 0) for d in days] for lab in ("Fake", "Real")}
    avg = q("SELECT label, ROUND(AVG(compound),3) a FROM predictions {w} GROUP BY label")
    data = {"labels": labels, "sent": sent, "days": days, "series": series, "avg": {r["label"]: r["a"] for r in avg}}
    total = sum(labels.values())
    return render_template("dashboard.html", data=json.dumps(data), total=total, labels=labels, admin=admin)


@app.route("/admin")
@login_required("admin")
def admin():
    users = db().execute("SELECT u.*, (SELECT COUNT(*) FROM predictions p WHERE p.user_id=u.id) n FROM users u").fetchall()
    preds = db().execute("SELECT p.*, u.username FROM predictions p LEFT JOIN users u ON u.id=p.user_id ORDER BY p.id DESC LIMIT 100").fetchall()
    metrics = json.load(open(METRICS_PATH)) if os.path.exists(METRICS_PATH) else None
    return render_template("admin.html", users=users, preds=preds, metrics=metrics)


@app.route("/admin/delete_user/<int:uid>", methods=["POST"])
@login_required("admin")
def delete_user(uid):
    if uid == session["uid"]:
        flash("You cannot delete yourself.", "error")
    else:
        db().execute("DELETE FROM predictions WHERE user_id=?", (uid,))
        db().execute("DELETE FROM users WHERE id=?", (uid,))
        db().commit(); flash("User deleted.", "ok")
    return redirect(url_for("admin"))


@app.route("/admin/retrain", methods=["POST"])
@login_required("admin")
def retrain():
    f = request.files.get("file")
    tcol = request.form.get("text_col", "text").strip() or "text"
    lcol = request.form.get("label_col", "label").strip() or "label"
    if not f or not f.filename.lower().endswith((".csv", ".tsv")):
        flash("Upload a labeled .csv (or LIAR .tsv).", "error")
        return redirect(url_for("admin"))
    try:
        if f.filename.lower().endswith(".tsv"):   # LIAR: id, label, statement, ...
            df = pd.read_csv(f, sep="\t", header=None, quoting=3, on_bad_lines="skip")
            df = df.rename(columns={1: "label", 2: "text"}); tcol, lcol = "text", "label"
        else:
            df = pd.read_csv(f)
        bundle, metrics = train_model(df, tcol, lcol)
        save_bundle(bundle, metrics, MODEL_PATH, METRICS_PATH)
        BUNDLE["m"] = bundle
        flash(f"Model retrained. Accuracy {metrics['accuracy']*100:.1f}%, F1 {metrics['f1']*100:.1f}%.", "ok")
    except Exception as e:
        flash(f"Retrain failed: {e}", "error")
    return redirect(url_for("admin"))


init_db()
if __name__ == "__main__":
    app.run(debug=True)
