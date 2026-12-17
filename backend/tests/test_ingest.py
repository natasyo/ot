"""Тесты загрузки документов: пропуск дублей по содержимому."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.db.rag_store import RagStore
from app.services.ingest import ingest_file


class FakeEmbedder:
    def encode(self, texts: list[str], *, kind: str = "passage") -> np.ndarray:
        return np.zeros((len(texts), 3), dtype=np.float32)


_RTF = (
    "{\\rtf1\\ansi\\ansicpg1251\\deff0{\\fonttbl{\\f0 Times New Roman;}}"
    "\\f0\\fs24\\uc1 1. \\u1055?\\u1077?\\u1088?\\u1074?\\u1099?\\u1081? "
    "\\u1087?\\u1091?\\u1085?\\u1082?\\u1090?."
    "\\par 2. \\'cf\\'ee\\'e2\\'f2\\'ee\\'f0\\'ed\\'fb\\'e9 "
    "\\'e8\\'ed\\'f1\\'f2\\'f0\\'f3\\'ea\\'f2\\'e0\\'e6."
    "\\par }"
)


@pytest.fixture()
def store(tmp_path: Path) -> RagStore:
    instance = RagStore(tmp_path / "rag.db")
    yield instance
    instance.close()


def test_ingest_skips_same_content_at_another_path(
    tmp_path: Path, store: RagStore
) -> None:
    first = tmp_path / "a.rtf"
    second = tmp_path / "b.rtf"
    first.write_text(_RTF, encoding="utf-8")
    second.write_text(_RTF, encoding="utf-8")

    one = ingest_file(first, store, FakeEmbedder())
    two = ingest_file(second, store, FakeEmbedder())

    assert one.ok and not one.skipped
    assert two.ok and two.skipped
    assert two.doc_id == one.doc_id
    assert len(store.list_documents()) == 1
