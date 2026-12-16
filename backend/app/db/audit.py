"""Журнал вызовов LLM: кто ответил, сколько токенов, успех или ошибка."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    task TEXT NOT NULL,
    category TEXT,
    provider TEXT NOT NULL,
    model TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms INTEGER,
    ok INTEGER NOT NULL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_ts ON llm_calls(ts);
"""


@dataclass(slots=True)
class AuditEntry:
    task: str
    provider: str
    model: str
    ok: bool
    category: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int | None = None
    error: str | None = None
    ts: str = ""

    def __post_init__(self) -> None:
        if not self.ts:
            self.ts = datetime.now(UTC).isoformat(timespec="seconds")


class AuditLog(Protocol):
    def record(self, entry: AuditEntry) -> None: ...


class NullAuditLog:
    def record(self, entry: AuditEntry) -> None:
        return None


class SqliteAuditLog:
    """Простой потокобезопасный журнал в SQLite (один файл, WAL)."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def record(self, entry: AuditEntry) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO llm_calls
                    (ts, task, category, provider, model,
                     prompt_tokens, completion_tokens, latency_ms, ok, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.ts,
                    entry.task,
                    entry.category,
                    entry.provider,
                    entry.model,
                    entry.prompt_tokens,
                    entry.completion_tokens,
                    entry.latency_ms,
                    int(entry.ok),
                    entry.error,
                ),
            )
            self._conn.commit()

    def recent(self, limit: int = 50) -> list[tuple]:
        with self._lock:
            cursor = self._conn.execute(
                "SELECT ts, task, provider, model, prompt_tokens, completion_tokens, ok, error "
                "FROM llm_calls ORDER BY id DESC LIMIT ?",
                (limit,),
            )
            return cursor.fetchall()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
