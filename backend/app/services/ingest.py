"""Загрузка нормативных документов: файл → фрагменты → эмбеддинги → SQLite."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from app.db.rag_store import RagStore
from app.services.chunker import split_into_chunks
from app.services.embeddings import Embedder
from app.services.extract import SUPPORTED, ExtractError, extract

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IngestResult:
    path: str
    title: str
    doc_id: int | None = None
    chunks: int = 0
    skipped: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest_file(
    path: Path | str,
    store: RagStore,
    embedder: Embedder,
    *,
    title: str | None = None,
    number: str | None = None,
    doc_date: str | None = None,
    edition: str | None = None,
    replace: bool = False,
) -> IngestResult:
    file_path = Path(path)
    try:
        checksum = _sha256(file_path)
    except OSError as exc:
        return IngestResult(path=str(file_path), title=title or file_path.name, error=str(exc))

    resolved = str(file_path.resolve())
    existing = store.find_by_path(resolved)
    if existing is not None:
        if existing["sha256"] == checksum and not replace:
            return IngestResult(
                path=resolved,
                title=existing["title"],
                doc_id=int(existing["id"]),
                skipped=True,
            )
        store.delete_document(int(existing["id"]))
        logger.info("документ '%s' перезаписан", existing["title"])

    duplicate = store.find_by_sha256(checksum)
    if duplicate is not None:
        logger.info("документ '%s' дублирует '%s' — пропущен", file_path.name, duplicate["title"])
        return IngestResult(
            path=resolved,
            title=duplicate["title"],
            doc_id=int(duplicate["id"]),
            skipped=True,
        )

    try:
        text, pages = extract(file_path)
    except ExtractError as exc:
        return IngestResult(path=resolved, title=title or file_path.name, error=str(exc))

    units = split_into_chunks(text)
    if not units:
        return IngestResult(
            path=resolved,
            title=title or file_path.name,
            error="не удалось выделить фрагменты текста",
        )

    doc_title = title or file_path.stem
    doc_id = store.add_document(
        path=resolved,
        title=doc_title,
        sha256=checksum,
        number=number,
        doc_date=doc_date,
        edition=edition,
        pages=pages,
    )

    vectors = embedder.encode([body for _, body in units], kind="passage")
    for ordinal, ((section, body), vector) in enumerate(zip(units, vectors, strict=True)):
        store.add_chunk(
            doc_id=doc_id,
            ordinal=ordinal,
            section=section,
            text=body,
            embedding=vector,
        )
    store.commit()

    logger.info("загружен '%s': %d фрагментов", doc_title, len(units))
    return IngestResult(path=resolved, title=doc_title, doc_id=doc_id, chunks=len(units))


def ingest_directory(
    directory: Path | str,
    store: RagStore,
    embedder: Embedder,
    *,
    replace: bool = False,
) -> list[IngestResult]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"нет каталога: {root}")
    results: list[IngestResult] = []
    for file_path in sorted(root.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED:
            results.append(ingest_file(file_path, store, embedder, replace=replace))
    return results
