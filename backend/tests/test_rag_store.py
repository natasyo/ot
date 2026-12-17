from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from app.db.rag_store import RagStore


@pytest.fixture()
def store(tmp_path: Path) -> RagStore:
    instance = RagStore(tmp_path / "rag.db")
    yield instance
    instance.close()


def _add_chunk(store: RagStore, doc_id: int, ordinal: int, section: str, text: str, vector) -> int:
    chunk_id = store.add_chunk(
        doc_id=doc_id,
        ordinal=ordinal,
        section=section,
        text=text,
        embedding=np.array(vector, dtype=np.float32),
    )
    return chunk_id


def test_vector_and_fts_search(store: RagStore) -> None:
    doc_id = store.add_document(path="/docs/law.pdf", title="Закон об охране труда", sha256="abc")
    first = _add_chunk(
        store, doc_id, 0, "3", "Повторный инструктаж проводится раз в шесть месяцев", [1, 0, 0, 0]
    )
    second = _add_chunk(store, doc_id, 1, "4", "Молоко выдаётся при вредных условиях", [0, 1, 0, 0])
    store.commit()

    assert store.chunk_count() == 2

    vector_hits = store.search_vector(np.array([1, 0, 0, 0], dtype=np.float32), 1)
    assert vector_hits[0][0] == first
    assert vector_hits[0][1] == pytest.approx(1.0)

    fts_hits = store.search_fts('"инструктаж"', 5)
    assert fts_hits and fts_hits[0][0] == first
    assert second not in [chunk_id for chunk_id, _ in fts_hits]


def test_get_chunks_returns_document_title(store: RagStore) -> None:
    doc_id = store.add_document(path="/docs/a.pdf", title="Инструкция № 175", sha256="x")
    chunk_id = _add_chunk(store, doc_id, 0, "2", "текст", [1, 0])
    store.commit()

    chunks = store.get_chunks([chunk_id])

    assert chunks[chunk_id].doc_title == "Инструкция № 175"
    assert chunks[chunk_id].section == "2"


def test_list_documents_counts_chunks(store: RagStore) -> None:
    doc_id = store.add_document(path="/docs/a.pdf", title="А", sha256="1")
    _add_chunk(store, doc_id, 0, "1", "раз", [1, 0])
    _add_chunk(store, doc_id, 1, "2", "два", [0, 1])
    store.commit()

    documents = store.list_documents()

    assert len(documents) == 1
    assert documents[0].chunks == 2


def test_delete_document_removes_chunks_and_index(store: RagStore) -> None:
    doc_id = store.add_document(path="/docs/a.pdf", title="А", sha256="1")
    _add_chunk(store, doc_id, 0, "1", "Повторный инструктаж", [1, 0])
    store.commit()

    assert store.delete_document(doc_id) is True
    assert store.chunk_count() == 0
    assert store.search_fts('"инструктаж"', 5) == []
    assert store.delete_document(doc_id) is False


def test_identical_path_is_reported(store: RagStore) -> None:
    store.add_document(path="/docs/a.pdf", title="А", sha256="1")
    assert store.find_by_path("/docs/a.pdf") is not None
    assert store.find_by_path("/docs/b.pdf") is None


def test_find_by_sha256_matches_any_path(store: RagStore) -> None:
    store.add_document(path="/docs/a.pdf", title="А", sha256="same")
    store.add_document(path="/docs/b.pdf", title="Б", sha256="other")

    assert store.find_by_sha256("same")["path"] == "/docs/a.pdf"
    assert store.find_by_sha256("missing") is None


def test_fts_syntax_errors_do_not_raise(store: RagStore) -> None:
    store.add_document(path="/docs/a.pdf", title="А", sha256="1")
    store.commit()

    assert store.search_fts('("незакрытая скобка', 5) == []
    assert store.search_fts("AND OR NOT", 5) == []


def test_legacy_embeddings_are_migrated_to_qdrant(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    connection = sqlite3.connect(db_path)
    connection.executescript(
        """
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, title TEXT NOT NULL,
            number TEXT, doc_date TEXT, edition TEXT, sha256 TEXT NOT NULL,
            pages INTEGER, created_at TEXT NOT NULL
        );
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL, ord INTEGER NOT NULL,
            section TEXT, text TEXT NOT NULL, embedding BLOB NOT NULL
        );
        INSERT INTO documents (id, path, title, sha256, created_at)
        VALUES (7, '/docs/legacy.pdf', 'Старый документ', 'abc', '2026-01-01');
        """
    )
    connection.execute(
        "INSERT INTO chunks (id, doc_id, ord, section, text, embedding) VALUES (?, ?, ?, ?, ?, ?)",
        (42, 7, 0, "1", "Старый фрагмент", np.array([1, 0], dtype=np.float32).tobytes()),
    )
    connection.commit()
    connection.close()

    store = RagStore(db_path)
    try:
        assert store.search_vector(np.array([1, 0], dtype=np.float32), 1) == [(42, 1.0)]
        with sqlite3.connect(db_path) as migrated:
            assert migrated.execute("SELECT length(embedding) FROM chunks").fetchone()[0] == 0
    finally:
        store.close()
