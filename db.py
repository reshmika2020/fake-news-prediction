"""SQLite layer: users (admin/user roles) and saved predictions.
SQLite is built into Python, so there is nothing to install and no password to set.
The database is created automatically as the file fake_news.db in this folder."""
import hashlib
import hmac
import os
import sqlite3
from pathlib import Path

DB_FILE = str(Path(__file__).with_name("fake_news.db"))


def run(sql, params=(), fetch=False):
    c = sqlite3.connect(DB_FILE)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    cur = c.execute(sql, params)
    if fetch:
        out = [dict(r) for r in cur.fetchall()]
    else:
        c.commit()
        out = cur.lastrowid
    c.close()
    return out


def hash_pw(pw, salt=None):
    salt = salt or os.urandom(16)
    h = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 200_000)
    return salt.hex() + "$" + h.hex()


def check_pw(pw, stored):
    salt_hex, _ = stored.split("$")
    return hmac.compare_digest(hash_pw(pw, bytes.fromhex(salt_hex)), stored)


def init_db():
    run("""CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'user' CHECK(role IN ('admin','user')),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    run("""CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        content TEXT NOT NULL,
        label TEXT NOT NULL,
        confidence REAL,
        sentiment REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE)""")
    if not get_user("admin"):
        create_user("admin", "admin123", "admin")   # change this password after first login


def get_user(username):
    rows = run("SELECT * FROM users WHERE username=?", (username,), fetch=True)
    return rows[0] if rows else None


def create_user(username, password, role="user"):
    return run("INSERT INTO users(username,password_hash,role) VALUES(?,?,?)",
               (username, hash_pw(password), role))


def login(username, password):
    u = get_user(username)
    return u if u and check_pw(password, u["password_hash"]) else None


def add_prediction(user_id, content, label, confidence, sentiment):
    run("INSERT INTO predictions(user_id,content,label,confidence,sentiment) VALUES(?,?,?,?,?)",
        (user_id, content, label, confidence, sentiment))


def user_predictions(user_id):
    return run("SELECT id,content,label,confidence,sentiment,created_at FROM predictions "
               "WHERE user_id=? ORDER BY created_at DESC", (user_id,), fetch=True)


def all_predictions():
    return run("SELECT p.id,u.username,p.content,p.label,p.confidence,p.sentiment,p.created_at "
               "FROM predictions p JOIN users u ON u.id=p.user_id ORDER BY p.created_at DESC",
               fetch=True)


def list_users():
    return run("SELECT id,username,role,created_at FROM users ORDER BY id", fetch=True)


def delete_user(user_id):
    run("DELETE FROM users WHERE id=?", (user_id,))


def set_role(user_id, role):
    run("UPDATE users SET role=? WHERE id=?", (role, user_id))
