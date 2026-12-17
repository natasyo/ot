from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app.core.config import AppConfig, LLMConfig, ProviderConfig, StorageConfig
from app.main import create_app
from app.services.llm.base import LLMError, LLMProvider, LLMResult, Usage


class FakeProvider(LLMProvider):
    def __init__(self, name: str = "local", *, error: LLMError | None = None) -> None:
        self.name = name
        self.model = "fake"
        self.is_remote = False
        self._error = error

    async def complete(self, messages, *, temperature=None, max_tokens=None, json_schema=None):
        if self._error is not None:
            raise self._error
        return LLMResult(
            text="Ответ по п. 12",
            provider=self.name,
            model=self.model,
            usage=Usage(prompt_tokens=10, completion_tokens=6),
            latency_ms=42,
        )

    async def health(self) -> bool:
        return True


def make_app(provider: LLMProvider):
    config = AppConfig(
        llm=LLMConfig(
            policy="hybrid",
            routing={"chat": ["local"]},
            providers={
                "local": ProviderConfig("local", "ollama", "http://127.0.0.1:11434", "fake")
            },
        ),
        storage=StorageConfig(
            data_dir=Path("unused"),
            db_path=Path("unused.db"),
            audit_enabled=False,
        ),
    )
    return create_app(config=config, providers={"local": provider})


async def make_client(provider: LLMProvider) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=make_app(provider))
    return httpx.AsyncClient(transport=transport, base_url="http://test")


async def test_health_reports_provider_status() -> None:
    async with await make_client(FakeProvider()) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["policy"] == "hybrid"
    assert body["providers"][0] == {
        "name": "local",
        "model": "fake",
        "remote": False,
        "allowed": True,
        "healthy": True,
    }


async def test_chat_returns_answer_and_usage() -> None:
    async with await make_client(FakeProvider()) as client:
        response = await client.post("/api/chat", json={"question": "Нужен ли инструктаж?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Ответ по п. 12"
    assert body["provider"] == "local"
    assert body["prompt_tokens"] == 10
    assert body["completion_tokens"] == 6


async def test_chat_requires_question_or_messages() -> None:
    async with await make_client(FakeProvider()) as client:
        response = await client.post("/api/chat", json={})

    assert response.status_code == 422


async def test_chat_returns_503_when_no_provider() -> None:
    async with await make_client(FakeProvider(error=LLMError("модель лежит"))) as client:
        response = await client.post("/api/chat", json={"question": "тест"})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["error"] == "no_provider"
    assert "local" in detail["errors"]


async def test_public_config_hides_secrets() -> None:
    async with await make_client(FakeProvider()) as client:
        response = await client.get("/api/config")

    body = response.json()
    assert body["policy"] == "hybrid"
    assert body["providers"][0]["name"] == "local"
    assert "api_key" not in response.text


async def test_probe_unknown_provider() -> None:
    async with await make_client(FakeProvider()) as client:
        response = await client.post("/api/providers/ghost/probe")
    assert response.status_code == 404


class HealthCountingProvider(FakeProvider):
    def __init__(self, name: str, *, remote: bool) -> None:
        super().__init__(name)
        self.is_remote = remote
        self.health_calls = 0

    async def health(self) -> bool:
        self.health_calls += 1
        return True


async def test_local_only_does_not_probe_remote_provider() -> None:
    local = HealthCountingProvider("local", remote=False)
    cloud = HealthCountingProvider("cloud", remote=True)
    config = AppConfig(
        llm=LLMConfig(
            policy="local_only",
            routing={"default": ["local", "cloud"]},
            providers={
                "local": ProviderConfig("local", "ollama", "http://127.0.0.1:11434", "fake"),
                "cloud": ProviderConfig(
                    "cloud", "openai_compat", "https://api.openai.com/v1", "fake"
                ),
            },
        ),
        storage=StorageConfig(
            data_dir=Path("unused"), db_path=Path("unused.db"), audit_enabled=False
        ),
    )
    app = create_app(config=config, providers={"local": local, "cloud": cloud})

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    body = response.json()
    assert cloud.health_calls == 0
    assert body["providers"][1] == {
        "name": "cloud",
        "model": "fake",
        "remote": True,
        "allowed": False,
        "healthy": False,
    }


@pytest.mark.parametrize("task", ["chat", "doc_generation", "test_generation"])
async def test_task_routing_defaults(task: str) -> None:
    # неизвестная задача падает на default-маршрут
    config = LLMConfig(
        policy="hybrid",
        routing={"default": ["local"]},
        providers={"local": ProviderConfig("local", "ollama", "http://127.0.0.1:11434", "fake")},
    )
    from app.services.llm.router import LLMRouter

    router = LLMRouter({"local": FakeProvider()}, config)
    assert router.resolve_chain(task) == ["local"]


async def test_ingest_defaults_to_both_docs_directories(monkeypatch, tmp_path: Path) -> None:
    from app.api import rag_routes

    backend_docs = tmp_path / "backend-docs"
    project_docs = tmp_path / "project-docs"
    backend_docs.mkdir()
    project_docs.mkdir()
    ingested: list[Path] = []

    def fake_ingest_directory(directory, store, embedder, *, replace=False):
        ingested.append(directory)
        return []

    monkeypatch.setattr(rag_routes, "ingest_directory", fake_ingest_directory)
    rag = SimpleNamespace(
        docs_dir=backend_docs,
        docs_dirs=(backend_docs, project_docs),
        embedder=object(),
        store=SimpleNamespace(chunk_count=lambda: 0),
    )
    config = AppConfig(
        llm=LLMConfig(
            policy="hybrid",
            routing={"chat": ["local"]},
            providers={
                "local": ProviderConfig("local", "ollama", "http://127.0.0.1:11434", "fake")
            },
        ),
        storage=StorageConfig(
            data_dir=Path("unused"), db_path=Path("unused.db"), audit_enabled=False
        ),
    )
    app = create_app(config=config, providers={"local": FakeProvider()}, rag=rag)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/documents/ingest", json={})

    assert response.status_code == 200
    assert ingested == [backend_docs, project_docs]
