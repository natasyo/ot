from __future__ import annotations

import threading
from pathlib import Path

from app.core.config import PROJECT_ROOT, AppConfig, LLMConfig, ProviderConfig, StorageConfig
from app.services.llm.base import LLMProvider, LLMResult, Usage
from app.services.rag_runtime import RagRuntime


class _FakeProvider(LLMProvider):
    def __init__(self) -> None:
        self.name = "local"
        self.model = "fake"
        self.is_remote = False

    async def complete(self, messages, **kwargs) -> LLMResult:
        return LLMResult(text="{}", provider=self.name, model=self.model, usage=Usage())


def _config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        llm=LLMConfig(
            policy="hybrid",
            routing={"chat": ["local"]},
            providers={"local": ProviderConfig("local", "ollama", "http://127.0.0.1:11434", "f")},
        ),
        storage=StorageConfig(
            data_dir=tmp_path / "data",
            db_path=tmp_path / "data" / "app.db",
            audit_enabled=False,
        ),
    )


def test_service_property_does_not_deadlock(tmp_path: Path) -> None:
    """service под замком обращается к store/embedder — это не должно висеть."""
    from app.services.llm.router import LLMRouter

    config = _config(tmp_path)
    providers = {"local": _FakeProvider()}
    runtime = RagRuntime(config, LLMRouter(providers, config.llm))

    result: list[object] = []
    thread = threading.Thread(target=lambda: result.append(runtime.store), daemon=True)
    thread.start()
    thread.join(timeout=5)

    assert not thread.is_alive(), "обращение к store зависло"
    assert result and runtime.store.chunk_count() == 0
    runtime.close()


def test_concurrent_access_is_serialized(tmp_path: Path) -> None:
    from app.services.llm.router import LLMRouter

    config = _config(tmp_path)
    runtime = RagRuntime(config, LLMRouter({"local": _FakeProvider()}, config.llm))

    errors: list[BaseException] = []

    def worker() -> None:
        try:
            for _ in range(5):
                runtime.store.chunk_count()
        except BaseException as exc:  # pragma: no cover - диагностика
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)
        assert not thread.is_alive(), "поток не завершился"
    assert errors == []
    runtime.close()


def test_docs_dir_is_beside_data(tmp_path: Path) -> None:
    from app.services.llm.router import LLMRouter

    config = _config(tmp_path)
    runtime = RagRuntime(config, LLMRouter({"local": _FakeProvider()}, config.llm))

    assert runtime.docs_dir == tmp_path / "docs"
    assert runtime.docs_dir.name == "docs"
    assert runtime.docs_dirs == (tmp_path / "docs", PROJECT_ROOT / "docs")
