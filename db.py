"""
db.py
-----
Lightweight SQLite layer for farmer accounts + prediction history.

No ORM needed for this scope - plain sqlite3 with small helper functions.
The database file is created automatically on first run at data/app.db.
"""

import json
import os
import sqlite3
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "app.db")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            phone TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            type TEXT NOT NULL,          -- 'disease' or 'yield'
            summary TEXT NOT NULL,       -- short human-readable line
            details TEXT NOT NULL,       -- full JSON result
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)
    conn.commit()
    conn.close()


# ---------------- Users ----------------

def create_user(name, phone, password_hash):
    conn = get_db()
    try:
        cur = conn.execute(
            "INSERT INTO users (name, phone, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (name.strip(), phone.strip(), password_hash, datetime.utcnow().isoformat()),
        )
        conn.commit()
        return cur.lastrowid
    except sqlite3.IntegrityError:
        return None  # phone already registered
    finally:
        conn.close()


def get_user_by_phone(phone):
    conn = get_db()
    row = conn.execute("SELECT * FROM users WHERE phone = ?", (phone.strip(),)).fetchone()
    conn.close()
    return row


def get_user_by_id(user_id):
    conn = get_db()
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return row


# ---------------- History ----------------

def add_history(user_id, entry_type, summary, details_dict):
    conn = get_db()
    conn.execute(
        "INSERT INTO history (user_id, type, summary, details, created_at) VALUES (?, ?, ?, ?, ?)",
        (user_id, entry_type, summary, json.dumps(details_dict), datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()


def get_history_for_user(user_id, limit=50):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM history WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
        (user_id, limit),
    ).fetchall()
    conn.close()
    result = []
    for r in rows:
        result.append({
            "id": r["id"],
            "type": r["type"],
            "summary": r["summary"],
            "details": json.loads(r["details"]),
            "created_at": r["created_at"],
        })
    return result
