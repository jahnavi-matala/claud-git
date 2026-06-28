"""
db.py
-----
Lightweight SQLite database layer for the project.

Uses plain sqlite3 (no ORM) so the project has minimal dependencies.
The schema matches the spec:

    users(id, name, email, password, created_at)
    analysis(id, user_id, message, prediction, toxicity_score,
              confidence, risk_level, recommendation, created_at)

To switch to MySQL later: replace `get_connection()` with a
PyMySQL/mysql-connector connection and adjust the few SQLite-specific
bits (AUTOINCREMENT, `?` placeholders -> `%s`).
"""

import os
import sqlite3
from contextlib import contextmanager

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "database.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS analysis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    message TEXT NOT NULL,
    prediction TEXT NOT NULL,
    toxicity_score REAL NOT NULL,
    confidence REAL NOT NULL,
    risk_level TEXT NOT NULL,
    recommendation TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id)
);
"""


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def db_cursor():
    conn = get_connection()
    try:
        cur = conn.cursor()
        yield cur
        conn.commit()
    finally:
        conn.close()


def init_db():
    with db_cursor() as cur:
        cur.executescript(SCHEMA)


def seed_admin(email: str, password_hash: str, name: str = "Administrator"):
    """Create a default admin account if one doesn't already exist."""
    with db_cursor() as cur:
        cur.execute("SELECT id FROM users WHERE email = ?", (email,))
        if cur.fetchone() is None:
            cur.execute(
                "INSERT INTO users (name, email, password, role) VALUES (?, ?, ?, 'admin')",
                (name, email, password_hash),
            )
