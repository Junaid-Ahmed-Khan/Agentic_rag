"""
SQLite storage for Megabot
==========================

Holds two things:
1. Refresh tokens (so they can be rotated and revoked).
2. Chat history, stored per user.
"""
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv("AUTH_DB", "megabot.db")


def now_ts() -> int:
    """Current time as a unix timestamp (seconds)."""
    return int(datetime.now(timezone.utc).timestamp())


@contextmanager
def db():
    """
    Open a connection, commit if everything worked, roll back if an
    error was raised, and always close it.
    """
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Create the tables the first time the server starts."""
    with db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id            TEXT PRIMARY KEY,
                name          TEXT NOT NULL,
                email         TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at    INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS refresh_tokens (
                jti        TEXT PRIMARY KEY,
                user_id    TEXT NOT NULL,
                family_id  TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                used       INTEGER NOT NULL DEFAULT 0,
                revoked    INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_rt_family
                ON refresh_tokens(family_id);

            CREATE TABLE IF NOT EXISTS chats (
                id         TEXT PRIMARY KEY,
                user_id    TEXT NOT NULL,
                title      TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chats_user
                ON chats(user_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS messages (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id    TEXT NOT NULL
                           REFERENCES chats(id) ON DELETE CASCADE,
                role       TEXT NOT NULL,
                content    TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_chat
                ON messages(chat_id, id);
            """
        )


# ------------------------------------------------------------
# Users
# ------------------------------------------------------------

def create_user(name: str, email: str, password_hash: str) -> Optional[dict]:
    """Save a new user. Returns None if the email is already registered."""
    user_id = str(uuid.uuid4())

    try:
        with db() as conn:
            conn.execute(
                "INSERT INTO users (id, name, email, password_hash, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (user_id, name, email, password_hash, now_ts()),
            )
    except sqlite3.IntegrityError:
        # The UNIQUE rule on email rejected it.
        return None

    return {"id": user_id, "name": name, "email": email}


def get_user_by_email(email: str) -> Optional[dict]:
    """Look a user up for login. Includes the password hash."""
    with db() as conn:
        row = conn.execute(
            "SELECT id, name, email, password_hash FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: str) -> Optional[dict]:
    """Look a user up from a token. Never returns the password hash."""
    with db() as conn:
        row = conn.execute(
            "SELECT id, name, email FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    return dict(row) if row else None


# ------------------------------------------------------------
# Chat history (every function is scoped to one user)
# ------------------------------------------------------------

def get_chat_owner(chat_id: str) -> Optional[str]:
    """Return the user id that owns this chat, or None if it doesn't exist."""
    with db() as conn:
        row = conn.execute(
            "SELECT user_id FROM chats WHERE id = ?", (chat_id,)
        ).fetchone()
    return row["user_id"] if row else None


def list_chats(user_id: str):
    """All chats of one user, newest first."""
    with db() as conn:
        rows = conn.execute(
            "SELECT id, title, updated_at FROM chats "
            "WHERE user_id = ? ORDER BY updated_at DESC, rowid DESC",
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_chat_messages(chat_id: str, user_id: str):
    """One chat with its messages, or None if it isn't this user's chat."""
    with db() as conn:
        chat = conn.execute(
            "SELECT id, title FROM chats WHERE id = ? AND user_id = ?",
            (chat_id, user_id),
        ).fetchone()

        if chat is None:
            return None

        rows = conn.execute(
            "SELECT role, content FROM messages WHERE chat_id = ? ORDER BY id",
            (chat_id,),
        ).fetchall()

    return {
        "id": chat["id"],
        "title": chat["title"],
        "messages": [dict(row) for row in rows],
    }


def save_exchange(chat_id: str, user_id: str, question: str, answer: str) -> bool:
    """Save one question + answer. Creates the chat on the first message."""
    title = " ".join(question.split())[:30] or "New chat"
    now = now_ts()

    with db() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO chats (id, user_id, title, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (chat_id, user_id, title, now),
        )

        # Only touches the chat if it belongs to this user.
        cursor = conn.execute(
            "UPDATE chats SET updated_at = ? WHERE id = ? AND user_id = ?",
            (now, chat_id, user_id),
        )
        if cursor.rowcount == 0:
            return False

        conn.executemany(
            "INSERT INTO messages (chat_id, role, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            [
                (chat_id, "user", question, now),
                (chat_id, "bot", answer, now),
            ],
        )

    return True


def delete_chat(chat_id: str, user_id: str) -> bool:
    """Delete a chat (and its messages). False if it isn't this user's."""
    with db() as conn:
        cursor = conn.execute(
            "DELETE FROM chats WHERE id = ? AND user_id = ?",
            (chat_id, user_id),
        )
    return cursor.rowcount > 0