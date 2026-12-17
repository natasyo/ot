"""Ленивая инициализация RAG-контура.

Модель эмбеддингов занимает ~250 МБ RAM и грузится ~1 с, поэтому создаём её
при первом обращении: сервис стартует мгновенно даже без скачанной модели.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from app.core.config import PROJECT_ROOT, AppConfig
from app.db.rag_store import RagStore
from app.services.embeddings import Embedder
from app.services.llm.router import LLMRouter
from app.services.rag import RagService

logger = logging.getLogger(__name__)


class RagRuntime:
    def __init__(self, config: AppConfig, router: LLMRouter) -> None:
        self.config = config
        self.router = router
        # RLock, а не Lock: свойство service под замком обращается к store и embedder,
        # которые берут тот же замок. С обычным Lock это дедлок на первом запросе.
        self._lock = threading.RLock()
        self._store: RagStore | None = None
        self._embedder: Embedder | None = None
        self._service: RagService | None = None

    @property
    def docs_dir(self) -> Path:
        return self.config.storage.data_dir.parent / "docs"

    @property
    def docs_dirs(self) -> tuple[Path, Path]:
        return self.docs_dir, PROJECT_ROOT / "docs"

    @property
    def store(self) -> RagStore:
        if self._store is None:
            with self._lock:
                if self._store is None:
                    self._store = RagStore(
                        self.config.storage.db_path,
                        qdrant_url=self.config.storage.qdrant_url,
                        collection_name=self.config.storage.qdrant_collection,
                    )
        return self._store

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            with self._lock:
                if self._embedder is None:
                    threads = max(1, min(os.cpu_count() or 4, 8))
                    self._embedder = Embedder(threads=threads)
        return self._embedder

    @property
    def service(self) -> RagService:
        if self._service is None:
            with self._lock:
                if self._service is None:
                    self._service = RagService(self.store, self.embedder, self.router)
        return self._service

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
