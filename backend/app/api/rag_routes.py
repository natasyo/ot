"""HTTP-роуты RAG: документы, загрузка, поиск и ответы со ссылками."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.services.embeddings import EmbedderError
from app.services.extract import SUPPORTED, ExtractError
from app.services.ingest import ingest_directory, ingest_file
from app.services.llm.base import LLMError, Message
from app.services.llm.router import NoProviderAvailable

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=5, ge=1, le=12)
    category: str | None = None
    history: list[HistoryMessage] = Field(default_factory=list, max_length=12)


class AskSource(BaseModel):
    number: int
    chunk_id: int
    document: str
    section: str | None
    similarity: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[AskSource]
    insufficient: bool
    warnings: list[str]
    provider: str
    model: str
    latency_ms: int


class IngestRequest(BaseModel):
    path: str | None = None
    directory: bool = False
    replace: bool = False
    title: str | None = None
    number: str | None = None
    edition: str | None = None


def _rag(request: Request):
    return request.app.state.rag


def _embedder_error(exc: EmbedderError) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail={
            "error": "embedding_model_missing",
            "message": str(exc),
            "hint": "python scripts/fetch_embedding_model.py",
        },
    )


@router.get("/documents")
async def list_documents(request: Request) -> list[dict[str, Any]]:
    runtime = _rag(request)
    try:
        return [
            {
                "id": item.id,
                "path": item.path,
                "title": item.title,
                "number": item.number,
                "edition": item.edition,
                "chunks": item.chunks,
            }
            for item in runtime.store.list_documents()
        ]
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"хранилище недоступно: {exc}") from exc


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: int, request: Request) -> dict[str, Any]:
    runtime = _rag(request)
    removed = await run_in_threadpool(runtime.store.delete_document, doc_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"документ {doc_id} не найден")
    return {"deleted": doc_id}


@router.post("/documents/ingest")
async def ingest(request: Request, payload: IngestRequest) -> dict[str, Any]:
    runtime = _rag(request)
    try:
        embedder = runtime.embedder
    except EmbedderError as exc:
        raise _embedder_error(exc) from exc

    if payload.path:
        target = Path(payload.path)
        if target.is_dir() or payload.directory:
            results = await run_in_threadpool(
                ingest_directory, target, runtime.store, embedder, replace=payload.replace
            )
        else:
            results = [
                await run_in_threadpool(
                    ingest_file,
                    target,
                    runtime.store,
                    embedder,
                    title=payload.title,
                    number=payload.number,
                    edition=payload.edition,
                    replace=payload.replace,
                )
            ]
    else:
        directories = tuple(dict.fromkeys(path for path in runtime.docs_dirs if path.is_dir()))
        if not directories:
            directories = (runtime.docs_dir,)
        results = []
        for directory in directories:
            results.extend(
                await run_in_threadpool(
                    ingest_directory,
                    directory,
                    runtime.store,
                    embedder,
                    replace=payload.replace,
                )
            )

    return {
        "results": [
            {
                "path": item.path,
                "title": item.title,
                "doc_id": item.doc_id,
                "chunks": item.chunks,
                "skipped": item.skipped,
                "error": item.error,
            }
            for item in results
        ],
        "total_chunks": runtime.store.chunk_count(),
    }


@router.post("/documents/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    replace: bool = False,
) -> dict[str, Any]:
    runtime = _rag(request)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(
            status_code=415,
            detail=f"поддерживаются только {', '.join(sorted(SUPPORTED))}",
        )
    try:
        embedder = runtime.embedder
    except EmbedderError as exc:
        raise _embedder_error(exc) from exc

    runtime.docs_dir.mkdir(parents=True, exist_ok=True)
    target = runtime.docs_dir / Path(file.filename or "document").name
    target.write_bytes(await file.read())

    result = await run_in_threadpool(
        ingest_file, target, runtime.store, embedder, replace=replace
    )
    if result.error:
        raise HTTPException(status_code=422, detail=result.error)
    return {
        "doc_id": result.doc_id,
        "title": result.title,
        "chunks": result.chunks,
        "skipped": result.skipped,
        "path": result.path,
    }


@router.post("/rag/ask", response_model=AskResponse)
async def ask(payload: AskRequest, request: Request) -> AskResponse:
    runtime = _rag(request)
    try:
        answer = await runtime.service.ask(
            payload.question,
            limit=payload.k,
            category=payload.category,
            history=[
                Message(role=item.role, content=item.content) for item in payload.history
            ],
        )
    except EmbedderError as exc:
        raise _embedder_error(exc) from exc
    except ExtractError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except NoProviderAvailable as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": "no_provider", "message": str(exc), "errors": exc.errors},
        ) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return AskResponse(
        answer=answer.answer,
        sources=[
            AskSource(
                number=item.number,
                chunk_id=item.chunk_id,
                document=item.document,
                section=item.section,
                similarity=item.similarity,
                text=item.text,
            )
            for item in answer.sources
        ],
        insufficient=answer.insufficient,
        warnings=answer.warnings,
        provider=answer.provider,
        model=answer.model,
        latency_ms=answer.latency_ms,
    )


@router.get("/rag/search")
async def search(request: Request, q: str, k: int = 5) -> dict[str, Any]:
    if len(q.strip()) < 3:
        raise HTTPException(status_code=422, detail="слишком короткий запрос")
    runtime = _rag(request)
    try:
        found = await run_in_threadpool(runtime.service.search, q, limit=max(1, min(k, 12)))
    except EmbedderError as exc:
        raise _embedder_error(exc) from exc
    return {"query": q, "results": [item.to_dict() for item in found]}
