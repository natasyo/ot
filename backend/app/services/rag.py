"""RAG: гибридный поиск (вектор + BM25) и ответ со ссылками на пункты."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.db.rag_store import Chunk, RagStore
from app.services.embeddings import Embedder
from app.services.llm.base import Message
from app.services.llm.router import LLMRouter

logger = logging.getLogger(__name__)

RRF_K = 60
MIN_SIMILARITY = 0.70
MAX_FRAGMENT_CHARS = 800
MAX_QUERY_TERMS = 12
# Небольшие документы подтягиваются целиком: иначе приложение/перечень,
# который не содержит слов запроса, не попадает в выборку.
MAX_FULL_DOC_CHARS = 16_000
MAX_FULL_DOC_CHUNKS = 150

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answer", "citations"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """Ты — помощник специалиста по охране труда Республики Беларусь.

Правила:
1. Отвечай ТОЛЬКО по фрагментам, приведённым в сообщении. Не добавляй знания извне.
2. Если во фрагментах нет ответа — верни answer "В предоставленных документах нет информации"
   и пустой citations.
3. В citations укажи номера фрагментов, на которые опираешься. Без ссылок ответ не принимается.
4. В тексте ссылайся на фрагменты в квадратных скобках: [1], [2]. Не пиши номера пунктов
   и названия документов — они подставляются автоматически из метаданных.
5. Не выдумывай номера пунктов и названия документов.
6. Используй историю только для понимания текущего вопроса; факты подтверждай
   только фрагментами документов в последнем сообщении.
7. Если вопрос о конкретном веществе или объекте, проверь его точное упоминание
   в источниках. Если оно есть, объясни, что именно сказано, и укажи условия
   применения; не отвечай «информации нет» без объяснения этого упоминания.
8. Не считай упоминание безусловным разрешением или льготой: сохраняй область
   действия пункта, условия и исключения.
9. Если вопрос просит перечислить, а во фрагментах есть перечень или приложение —
   перечисляй его пункты по порядку и сошли на них в citations.

Ответ верни строго JSON: {"answer": "...", "citations": [1, 2]}"""

RETRY_NOTE = (
    "Предыдущий ответ не соответствовал формату. Верни строго JSON-объект "
    '{"answer": "<текст>", "citations": [<номера фрагментов>]} без пояснений.'
)

_WORD = re.compile(r"[\w\-]{3,}", re.UNICODE)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_INLINE_REF = re.compile(r"\[(\d{1,2})\]")
# Модель не должна писать номера пунктов сама — иначе выдумывает («согласно п. 12»).
_SECTION_REF = re.compile(r"(?:п\.\s*|пункт[аеуи]?\s*)(\d+(?:\.\d+)*)", re.IGNORECASE)


@dataclass(slots=True)
class Source:
    number: int
    chunk_id: int
    document: str
    section: str | None
    text: str
    similarity: float
    rrf: float

    def label(self) -> str:
        if self.section:
            return f"{self.document}, п. {self.section}"
        return self.document

    def to_dict(self) -> dict[str, object]:
        return {
            "number": self.number,
            "chunk_id": self.chunk_id,
            "document": self.document,
            "section": self.section,
            "similarity": round(self.similarity, 4),
            "text": self.text,
        }


@dataclass(slots=True)
class RagAnswer:
    answer: str
    sources: list[Source] = field(default_factory=list)
    insufficient: bool = False
    warnings: list[str] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    latency_ms: int = 0


class RagService:
    def __init__(self, store: RagStore, embedder: Embedder, router: LLMRouter) -> None:
        self.store = store
        self.embedder = embedder
        self.router = router

    @staticmethod
    def _fts_query(question: str) -> str:
        terms: list[str] = []
        for term in _WORD.findall(question.lower()):
            if term not in terms:
                terms.append(term)
        return " OR ".join(f'"{term}"' for term in terms[:MAX_QUERY_TERMS])

    def search(self, question: str, *, limit: int = 5, pool_factor: int = 3) -> list[Source]:
        if not question.strip() or self.store.chunk_count() == 0:
            return []

        pool = max(limit * pool_factor, limit)
        query_vector = self.embedder.encode([question], kind="query")[0]
        vector_hits = self.store.search_vector(query_vector, pool)
        fts_hits = self.store.search_fts(self._fts_query(question), pool)

        similarities = {chunk_id: score for chunk_id, score in vector_hits}
        fused: dict[int, float] = {}
        for rank, (chunk_id, _) in enumerate(vector_hits):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, (chunk_id, _) in enumerate(fts_hits):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)

        top = [chunk_id for chunk_id, _ in sorted(fused.items(), key=lambda item: -item[1])[:limit]]
        chunks = self.store.get_chunks(top)

        ordered: list[Chunk] = []
        seen: set[int] = set()
        for chunk_id in top:
            chunk = chunks.get(chunk_id)
            if chunk is not None and chunk.id not in seen:
                seen.add(chunk.id)
                ordered.append(chunk)

        # Небольшие документы отдаём целиком, чтобы не потерять приложения.
        doc_ids = list(dict.fromkeys(chunk.doc_id for chunk in ordered))
        sizes = self.store.document_sizes(doc_ids)
        full_doc_ids = [
            doc_id
            for doc_id, (count, chars) in sizes.items()
            if count <= MAX_FULL_DOC_CHUNKS and chars <= MAX_FULL_DOC_CHARS
        ]
        for chunk in self.store.get_chunks_for_documents(full_doc_ids).values():
            if chunk.id not in seen:
                seen.add(chunk.id)
                ordered.append(chunk)

        return [
            Source(
                number=number,
                chunk_id=chunk.id,
                document=chunk.doc_title,
                section=chunk.section,
                text=chunk.text,
                similarity=similarities.get(chunk.id, 0.0),
                rrf=fused.get(chunk.id, 0.0),
            )
            for number, chunk in enumerate(ordered, start=1)
        ]

    @staticmethod
    def _build_user_message(question: str, sources: list[Source]) -> str:
        blocks: list[str] = []
        for source in sources:
            body = source.text[:MAX_FRAGMENT_CHARS]
            if len(source.text) > MAX_FRAGMENT_CHARS:
                body += " …"
            blocks.append(f"[{source.number}] {source.label()}\n{body}")
        return "Фрагменты документов:\n\n" + "\n\n".join(blocks) + f"\n\nВопрос: {question}"

    @staticmethod
    def _parse(raw: str) -> tuple[str, list[int]]:
        text = _FENCE.sub("", raw.strip())
        try:
            data = json.loads(text)
        except ValueError:
            start, end = text.find("{"), text.rfind("}")
            if start == -1 or end <= start:
                raise ValueError("модель вернула не JSON") from None
            data = json.loads(text[start : end + 1])
        if not isinstance(data, dict):
            raise ValueError("ожидался JSON-объект")

        answer = str(data.get("answer") or "").strip()
        citations: list[int] = []
        for item in data.get("citations") or []:
            try:
                citations.append(int(item))
            except (TypeError, ValueError):
                continue
        return answer, citations

    @staticmethod
    def _parse_or_empty(raw: str) -> tuple[str, list[int]]:
        try:
            return RagService._parse(raw)
        except (ValueError, json.JSONDecodeError):
            logger.info("не удалось разобрать ответ модели как JSON")
            return raw.strip(), []

    @staticmethod
    def _render_refs(text: str, sources: list[Source]) -> str:
        """[1] → «(Документ, п. 3)»: номер пункта берём из метаданных, а не от модели."""

        def replace(match: re.Match[str]) -> str:
            number = int(match.group(1))
            if 1 <= number <= len(sources):
                return f"({sources[number - 1].label()})"
            return match.group(0)

        return _INLINE_REF.sub(replace, text)

    @staticmethod
    def _section_mismatches(text: str, sources: list[Source]) -> list[str]:
        """Номера пунктов, которых нет среди процитированных источников."""
        known = {source.section for source in sources if source.section}
        mentioned = {match.group(1).rstrip(".") for match in _SECTION_REF.finditer(text)}
        return sorted(number for number in mentioned if number not in known)

    async def ask(
        self,
        question: str,
        *,
        limit: int = 5,
        task: str = "chat",
        category: str | None = None,
        history: Sequence[Message] = (),
    ) -> RagAnswer:
        if self.store.chunk_count() == 0:
            return RagAnswer(
                answer="База документов пуста: сначала загрузите нормативные документы.",
                insufficient=True,
                warnings=["no_documents"],
            )

        recent_history = list(history[-12:])
        previous_questions = [
            item.content for item in recent_history if item.role == "user"
        ][-2:]
        search_question = " ".join([*previous_questions, question])
        sources = self.search(search_question, limit=limit)
        if not sources:
            return RagAnswer(
                answer="В базе документов нет информации по этому вопросу.",
                insufficient=True,
                warnings=["no_results"],
            )

        messages = [
            Message(role="system", content=SYSTEM_PROMPT),
            *recent_history,
            Message(role="user", content=self._build_user_message(question, sources)),
        ]

        result = await self.router.complete(
            task,
            messages,
            category=category,
            temperature=0.1,
            json_schema=ANSWER_SCHEMA,
        )

        answer, citations = self._parse_or_empty(result.text)
        if not any(1 <= number <= len(sources) for number in citations):
            retry_messages = [
                *messages,
                Message(role="assistant", content=result.text[:400]),
                Message(role="user", content=RETRY_NOTE),
            ]
            retry = await self.router.complete(
                task,
                retry_messages,
                category=category,
                temperature=0.0,
                json_schema=ANSWER_SCHEMA,
            )
            retry_answer, retry_citations = self._parse_or_empty(retry.text)
            if any(1 <= number <= len(sources) for number in retry_citations):
                answer, citations = retry_answer, retry_citations
                result = retry
            elif retry_answer:
                answer = retry_answer

        valid = [number for number in dict.fromkeys(citations) if 1 <= number <= len(sources)]
        used = [sources[number - 1] for number in sorted(valid)]

        warnings: list[str] = []
        if not valid:
            warnings.append("no_citations")
        if sources[0].similarity < MIN_SIMILARITY:
            warnings.append("low_similarity")

        answer = answer or "Не удалось получить ответ."
        rendered = self._render_refs(answer, used) if used else answer
        if used:
            mismatches = self._section_mismatches(rendered, used)
            if mismatches:
                logger.warning(
                    "модель сослалась на пункты %s, которых нет в источниках", mismatches
                )
                warnings.append("section_mismatch")

        return RagAnswer(
            answer=rendered,
            sources=used,
            insufficient=not valid,
            warnings=warnings,
            provider=result.provider,
            model=result.model,
            latency_ms=result.latency_ms,
        )
