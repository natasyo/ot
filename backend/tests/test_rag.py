from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.db.rag_store import RagStore
from app.services.llm.base import LLMResult, Message, Usage
from app.services.rag import RagService


class FakeEmbedder:
    """Детерминированные векторы: нужный фрагмент всегда ближе остальных."""

    def __init__(self) -> None:
        self.dim = 3
        self.queries: list[str] = []

    def encode(self, texts: list[str], *, kind: str = "passage") -> np.ndarray:
        if kind == "query":
            self.queries.extend(texts)
        rows = []
        for text in texts:
            lowered = text.lower()
            if "инструктаж" in lowered:
                rows.append([1.0, 0.0, 0.0])
            elif "молоко" in lowered:
                rows.append([0.0, 1.0, 0.0])
            else:
                rows.append([0.0, 0.0, 1.0])
        return np.array(rows, dtype=np.float32)


class FakeRouter:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[list] = []

    async def complete(self, task, messages, **kwargs) -> LLMResult:
        self.calls.append(list(messages))
        text = self.replies.pop(0) if self.replies else '{"answer": "пусто", "citations": []}'
        return LLMResult(
            text=text,
            provider="fake",
            model="fake-model",
            usage=Usage(prompt_tokens=10, completion_tokens=5),
            latency_ms=12,
        )


@pytest.fixture()
def store(tmp_path: Path) -> RagStore:
    instance = RagStore(tmp_path / "rag.db")
    doc_id = instance.add_document(path="/docs/175.docx", title="Инструкция № 175", sha256="s")
    embeddings = FakeEmbedder().encode(
        [
            "Повторный инструктаж проводится раз в шесть месяцев",
            "Молоко выдаётся при вредных условиях",
        ]
    )
    instance.add_chunk(
        doc_id=doc_id,
        ordinal=0,
        section="3",
        text="Повторный инструктаж проводится раз в шесть месяцев",
        embedding=embeddings[0],
    )
    instance.add_chunk(
        doc_id=doc_id,
        ordinal=1,
        section="4",
        text="Молоко выдаётся при вредных условиях",
        embedding=embeddings[1],
    )
    instance.commit()
    yield instance
    instance.close()


async def test_answer_uses_valid_citation(store: RagStore) -> None:
    router = FakeRouter(['{"answer": "Раз в шесть месяцев.", "citations": [1]}'])
    service = RagService(store, FakeEmbedder(), router)

    answer = await service.ask("Как часто проводится повторный инструктаж?")

    assert answer.insufficient is False
    assert answer.answer == "Раз в шесть месяцев."
    assert len(answer.sources) == 1
    assert answer.sources[0].section == "3"
    assert answer.sources[0].document == "Инструкция № 175"
    assert answer.warnings == []
    assert len(router.calls) == 1


async def test_follow_up_uses_recent_history_for_search_and_answer(store: RagStore) -> None:
    embedder = FakeEmbedder()
    router = FakeRouter(['{"answer": "Раз в шесть месяцев.", "citations": [1]}'])
    service = RagService(store, embedder, router)
    history = [
        Message(role="user", content="Как часто проводится повторный инструктаж?"),
        Message(role="assistant", content="Раз в шесть месяцев."),
    ]

    await service.ask("А где это указано?", history=history)

    assert embedder.queries == [
        "Как часто проводится повторный инструктаж? А где это указано?"
    ]
    assert router.calls[0][1:3] == history
    assert router.calls[0][-1].role == "user"
    assert "Вопрос: А где это указано?" in router.calls[0][-1].content


async def test_invalid_citation_triggers_one_retry(store: RagStore) -> None:
    router = FakeRouter(
        [
            '{"answer": "Ответ без ссылки", "citations": [99]}',
            '{"answer": "Раз в шесть месяцев.", "citations": [1]}',
        ]
    )
    service = RagService(store, FakeEmbedder(), router)

    answer = await service.ask("Как часто проводится повторный инструктаж?")

    assert len(router.calls) == 2
    assert answer.insufficient is False
    assert answer.answer == "Раз в шесть месяцев."
    assert answer.sources[0].section == "3"


async def test_missing_citations_are_flagged(store: RagStore) -> None:
    empty = '{"answer": "Не знаю", "citations": []}'
    router = FakeRouter([empty, empty])
    service = RagService(store, FakeEmbedder(), router)

    answer = await service.ask("Есть ли требования к огнетушителям?")

    assert answer.insufficient is True
    assert "no_citations" in answer.warnings
    assert answer.sources == []


async def test_non_json_reply_is_flagged(store: RagStore) -> None:
    router = FakeRouter(["просто текст без json", "и снова текст"])
    service = RagService(store, FakeEmbedder(), router)

    answer = await service.ask("Как часто проводится повторный инструктаж?")

    assert answer.insufficient is True
    assert "no_citations" in answer.warnings
    assert len(router.calls) == 2


async def test_empty_store_skips_model(tmp_path: Path) -> None:
    store = RagStore(tmp_path / "empty.db")
    router = FakeRouter([])
    service = RagService(store, FakeEmbedder(), router)

    answer = await service.ask("любой вопрос")

    assert answer.insufficient is True
    assert "no_documents" in answer.warnings
    assert router.calls == []
    store.close()


def test_search_ranks_relevant_chunk_first(store: RagStore) -> None:
    service = RagService(store, FakeEmbedder(), FakeRouter([]))

    sources = service.search("когда проводится повторный инструктаж", limit=2)

    assert sources[0].section == "3"
    assert sources[0].similarity == pytest.approx(1.0)
    assert [item.number for item in sources] == [1, 2]


def test_search_includes_whole_small_document(tmp_path: Path) -> None:
    store = RagStore(tmp_path / "rag.db")
    try:
        doc_id = store.add_document(path="/docs/milk.rtf", title="О молоке", sha256="x")
        embedder = FakeEmbedder()
        texts = [
            "установить перечень вредных веществ при работе с которыми положено молоко",
            "бутан изобутан пентан",
            "бензол толуол ксилол",
        ]
        for ordinal, text in enumerate(texts):
            store.add_chunk(
                doc_id=doc_id,
                ordinal=ordinal,
                section=str(ordinal),
                text=text,
                embedding=embedder.encode([text])[0],
            )
        store.commit()

        service = RagService(store, embedder, FakeRouter([]))
        sources = service.search("при работе с какими веществами положено молоко", limit=1)

        assert [item.section for item in sources] == ["0", "1", "2"]
    finally:
        store.close()


async def test_inline_reference_is_rendered_from_metadata(store: RagStore) -> None:
    router = FakeRouter(['{"answer": "Раз в шесть месяцев [1].", "citations": [1]}'])
    service = RagService(store, FakeEmbedder(), router)

    answer = await service.ask("Как часто проводится повторный инструктаж?")

    assert answer.answer == "Раз в шесть месяцев (Инструкция № 175, п. 3)."
    assert answer.warnings == []


async def test_fabricated_section_is_flagged(store: RagStore) -> None:
    reply = '{"answer": "Согласно п. 12, раз в шесть месяцев [1].", "citations": [1]}'
    router = FakeRouter([reply])
    service = RagService(store, FakeEmbedder(), router)

    answer = await service.ask("Как часто проводится повторный инструктаж?")

    assert "section_mismatch" in answer.warnings


def test_section_mismatches_ignores_known_sections(store: RagStore) -> None:
    service = RagService(store, FakeEmbedder(), FakeRouter([]))
    sources = service.search("повторный инструктаж", limit=1)

    assert service._section_mismatches("согласно п. 3", sources) == []
    assert service._section_mismatches("согласно п. 12", sources) == ["12"]


def test_fts_query_is_quoted() -> None:
    assert RagService._fts_query("повторный инструктаж (6 месяцев)") == (
        '"повторный" OR "инструктаж" OR "месяцев"'
    )
    assert RagService._fts_query("а б") == ""


def test_parse_handles_code_fence_and_noise() -> None:
    fenced = '```json\n{"answer": "текст", "citations": [1, 2]}\n```'
    assert RagService._parse(fenced) == ("текст", [1, 2])

    noisy = 'Вот ответ: {"answer": "текст", "citations": ["3"]} — надеюсь, подойдёт.'
    assert RagService._parse(noisy) == ("текст", [3])

    with pytest.raises(ValueError):
        RagService._parse("совсем не json")
