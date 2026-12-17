"""Хранилище нормативных документов: SQLite + FTS5 + векторы в BLOB."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    path        TEXT UNIQUE NOT NULL,
    title       TEXT NOT NULL,
    number      TEXT,
    doc_date    TEXT,
    edition     TEXT,
    sha256      TEXT NOT NULL,
    pages       INTEGER,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id    INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord       INTEGER NOT NULL,
    section   TEXT,
    text      TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);
"""


@dataclass(slots=True)
class DocumentInfo:
    id: int
    path: str
    title: str
    number: str | None
    edition: str | None
    chunks: int


@dataclass(slots=True)
class Chunk:
    id: int
    doc_id: int
    doc_title: str
    section: str | None
    text: str


class RagStore:
    """SQLite stores document text and FTS; Qdrant indexes vectors."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        qdrant_url: str | None = None,
        collection_name: str = "ot_chunks",
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self.collection_name = collection_name
        self._qdrant = (
            QdrantClient(url=qdrant_url, timeout=30)
            if qdrant_url
            else QdrantClient(location=":memory:")
        )
        self._pending_vectors: list[models.PointStruct] = []
        self._sync_legacy_vectors()

    def _ensure_collection(self, size: int) -> None:
        if self._qdrant.collection_exists(self.collection_name):
            vector_config = self._qdrant.get_collection(
                self.collection_name
            ).config.params.vectors
            if not isinstance(vector_config, models.VectorParams):
                raise ValueError(
                    f"коллекция Qdrant '{self.collection_name}' должна иметь один вектор"
                )
            if vector_config.size != size:
                raise ValueError(
                    f"размерность векторов Qdrant ({vector_config.size}) "
                    f"не совпадает с эмбеддингами ({size})"
                )
            return

        self._qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(size=size, distance=models.Distance.DOT),
        )

    def _sync_legacy_vectors(self) -> None:
        with self._lock:
            total = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            if total == 0:
                return

            legacy_count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE length(embedding) > 0"
                ).fetchone()[0]
            )
            collection_exists = self._qdrant.collection_exists(self.collection_name)
            indexed = (
                self._qdrant.count(self.collection_name, exact=True).count
                if collection_exists
                else 0
            )
            if indexed == total:
                if legacy_count:
                    self._conn.execute("UPDATE chunks SET embedding = X''")
                    self._conn.commit()
                return
            if legacy_count != total:
                raise RuntimeError(
                    f"в Qdrant '{self.collection_name}' найдено {indexed} из {total} "
                    "фрагментов, а в SQLite нет всех исходных векторов. "
                    "Проверьте хранилище Qdrant или повторно проиндексируйте документы."
                )

            first_embedding = self._conn.execute(
                "SELECT embedding FROM chunks ORDER BY id LIMIT 1"
            ).fetchone()["embedding"]
            first_vector = np.frombuffer(first_embedding, dtype=np.float32)
            self._ensure_collection(len(first_vector))
            cursor = self._conn.execute(
                "SELECT id, embedding FROM chunks ORDER BY id"
            )
            while batch := cursor.fetchmany(256):
                self._qdrant.upsert(
                    collection_name=self.collection_name,
                    points=[
                        models.PointStruct(
                            id=int(row["id"]),
                            vector=np.frombuffer(row["embedding"], dtype=np.float32).tolist(),
                        )
                        for row in batch
                    ],
                    wait=True,
                )

            self._conn.execute("UPDATE chunks SET embedding = X''")
            self._conn.commit()

    # --- документы ---------------------------------------------------------

    def find_by_path(self, path: str) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM documents WHERE path = ?", (path,)
            ).fetchone()

    def find_by_sha256(self, sha256: str) -> sqlite3.Row | None:
        """Находит уже загруженный документ с тем же содержимым (любой путь)."""
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM documents WHERE sha256 = ? ORDER BY id LIMIT 1", (sha256,)
            ).fetchone()

    def add_document(
        self,
        *,
        path: str,
        title: str,
        sha256: str,
        number: str | None = None,
        doc_date: str | None = None,
        edition: str | None = None,
        pages: int | None = None,
    ) -> int:
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO documents
                    (path, title, number, doc_date, edition, sha256, pages, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    path,
                    title,
                    number,
                    doc_date,
                    edition,
                    sha256,
                    pages,
                    datetime.now(UTC).isoformat(timespec="seconds"),
                ),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def delete_document(self, doc_id: int) -> bool:
        with self._lock:
            ids = [
                row[0]
                for row in self._conn.execute("SELECT id FROM chunks WHERE doc_id = ?", (doc_id,))
            ]
            if not ids:
                existing = self._conn.execute(
                    "SELECT 1 FROM documents WHERE id = ?", (doc_id,)
                ).fetchone()
                if existing is None:
                    return False
            if ids and self._qdrant.collection_exists(self.collection_name):
                self._qdrant.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(points=ids),
                    wait=True,
                )
            self._conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(i,) for i in ids])
            self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            self._conn.commit()
        return True

    def list_documents(self) -> list[DocumentInfo]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT d.id, d.path, d.title, d.number, d.edition, COUNT(c.id) AS chunks
                FROM documents d LEFT JOIN chunks c ON c.doc_id = d.id
                GROUP BY d.id ORDER BY d.id
                """
            ).fetchall()
        return [
            DocumentInfo(
                id=row["id"],
                path=row["path"],
                title=row["title"],
                number=row["number"],
                edition=row["edition"],
                chunks=row["chunks"],
            )
            for row in rows
        ]

    # --- фрагменты ---------------------------------------------------------

    def add_chunk(
        self,
        *,
        doc_id: int,
        ordinal: int,
        text: str,
        embedding: np.ndarray,
        section: str | None = None,
    ) -> int:
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO chunks (doc_id, ord, section, text, embedding) VALUES (?, ?, ?, ?, ?)",
                (doc_id, ordinal, section, text, embedding.astype(np.float32).tobytes()),
            )
            chunk_id = int(cursor.lastrowid)
            self._conn.execute(
                "INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)", (chunk_id, text)
            )
            self._pending_vectors.append(
                models.PointStruct(
                    id=chunk_id,
                    vector=embedding.astype(np.float32).tolist(),
                )
            )
            return chunk_id

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()
            if not self._pending_vectors:
                return
            dimensions = len(self._pending_vectors[0].vector)
            self._ensure_collection(dimensions)
            for start in range(0, len(self._pending_vectors), 256):
                self._qdrant.upsert(
                    collection_name=self.collection_name,
                    points=self._pending_vectors[start : start + 256],
                    wait=True,
                )
            ids = [point.id for point in self._pending_vectors]
            for start in range(0, len(ids), 500):
                batch_ids = ids[start : start + 500]
                placeholders = ",".join("?" * len(batch_ids))
                self._conn.execute(
                    f"UPDATE chunks SET embedding = X'' WHERE id IN ({placeholders})",
                    batch_ids,
                )
            self._conn.commit()
            self._pending_vectors.clear()

    def chunk_count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def search_vector(self, query: np.ndarray, limit: int) -> list[tuple[int, float]]:
        if not self._qdrant.collection_exists(self.collection_name):
            return []
        results = self._qdrant.query_points(
            collection_name=self.collection_name,
            query=query.astype(np.float32).tolist(),
            limit=limit,
        ).points
        return [(int(point.id), float(point.score)) for point in results]

    def search_fts(self, match_query: str, limit: int) -> list[tuple[int, float]]:
        """BM25: меньшее значение bm25() — лучше, поэтому возвращаем -bm25."""
        with self._lock:
            try:
                rows = self._conn.execute(
                    """
                    SELECT rowid, bm25(chunks_fts) AS score
                    FROM chunks_fts WHERE chunks_fts MATCH ?
                    ORDER BY score LIMIT ?
                    """,
                    (match_query, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        return [(int(row["rowid"]), -float(row["score"])) for row in rows]

    def get_chunks(self, ids: list[int]) -> dict[int, Chunk]:
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT c.id, c.doc_id, c.section, c.text, d.title
                FROM chunks c JOIN documents d ON d.id = c.doc_id
                WHERE c.id IN ({placeholders})
                """,
                ids,
            ).fetchall()
        return {
            int(row["id"]): Chunk(
                id=int(row["id"]),
                doc_id=int(row["doc_id"]),
                doc_title=row["title"],
                section=row["section"],
                text=row["text"],
            )
            for row in rows
        }

    def document_sizes(self, doc_ids: list[int]) -> dict[int, tuple[int, int]]:
        """doc_id → (число фрагментов, суммарная длина текста)."""
        if not doc_ids:
            return {}
        placeholders = ",".join("?" * len(doc_ids))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT doc_id, COUNT(*) AS chunks, COALESCE(SUM(length(text)), 0) AS chars
                FROM chunks WHERE doc_id IN ({placeholders}) GROUP BY doc_id
                """,
                doc_ids,
            ).fetchall()
        return {int(row["doc_id"]): (int(row["chunks"]), int(row["chars"])) for row in rows}

    def get_chunks_for_documents(self, doc_ids: list[int]) -> dict[int, Chunk]:
        """Все фрагменты указанных документов в порядке (doc_id, ord)."""
        if not doc_ids:
            return {}
        placeholders = ",".join("?" * len(doc_ids))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT c.id, c.doc_id, c.section, c.text, d.title
                FROM chunks c JOIN documents d ON d.id = c.doc_id
                WHERE c.doc_id IN ({placeholders})
                ORDER BY c.doc_id, c.ord
                """,
                doc_ids,
            ).fetchall()
        return {
            int(row["id"]): Chunk(
                id=int(row["id"]),
                doc_id=int(row["doc_id"]),
                doc_title=row["title"],
                section=row["section"],
                text=row["text"],
            )
            for row in rows
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
            self._qdrant.close()
