import sqlite3
from pathlib import Path
from src.config import DB_PATH
from src.models import Turn


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS turns (
                session_id TEXT NOT NULL,
                turn_index INTEGER NOT NULL,
                user_text TEXT NOT NULL,
                assistant_text TEXT NOT NULL,
                tool_output TEXT DEFAULT '',
                PRIMARY KEY (session_id, turn_index)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS summary_state (
                session_id TEXT PRIMARY KEY,
                summary_text TEXT NOT NULL,
                last_summarized_turn INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                turn_index INTEGER NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                cached_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL
            )
            """
        )


def replace_session_turns(session_id: str, turns: list[Turn], summary_text: str = "") -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
        conn.executemany(
            "INSERT INTO turns (session_id, turn_index, user_text, assistant_text, tool_output) VALUES (?, ?, ?, ?, ?)",
            [(session_id, t.index, t.user, t.assistant, t.tool_output) for t in turns],
        )
        last_idx = max((t.index - 5 for t in turns), default=0)
        conn.execute(
            """
            INSERT INTO summary_state (session_id, summary_text, last_summarized_turn)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                summary_text = excluded.summary_text,
                last_summarized_turn = excluded.last_summarized_turn
            """,
            (session_id, summary_text, max(last_idx, 0)),
        )


def load_session_turns(session_id: str) -> list[Turn]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT turn_index, user_text, assistant_text, tool_output FROM turns WHERE session_id = ? ORDER BY turn_index ASC",
            (session_id,),
        ).fetchall()
    return [
        Turn(
            index=r["turn_index"],
            user=r["user_text"],
            assistant=r["assistant_text"],
            tool_output=r["tool_output"],
        )
        for r in rows
    ]


def append_turn(session_id: str, turn: Turn) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO turns (session_id, turn_index, user_text, assistant_text, tool_output) VALUES (?, ?, ?, ?, ?)",
            (session_id, turn.index, turn.user, turn.assistant, turn.tool_output),
        )


def get_summary_state(session_id: str) -> tuple[str, int]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT summary_text, last_summarized_turn FROM summary_state WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    if not row:
        return "", 0
    return row["summary_text"], row["last_summarized_turn"]


def save_summary_state(session_id: str, summary_text: str, last_summarized_turn: int) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO summary_state (session_id, summary_text, last_summarized_turn)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                summary_text = excluded.summary_text,
                last_summarized_turn = excluded.last_summarized_turn
            """,
            (session_id, summary_text, last_summarized_turn),
        )


def log_telemetry(session_id: str, turn_index: int, prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO telemetry (session_id, turn_index, prompt_tokens, cached_tokens, completion_tokens) VALUES (?, ?, ?, ?, ?)",
            (session_id, turn_index, prompt_tokens, cached_tokens, completion_tokens),
        )