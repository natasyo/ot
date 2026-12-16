from __future__ import annotations

from app.core.config import LLMConfig, ProviderConfig
from app.services.llm.base import LLMError, LLMProvider, LLMResult, Usage
from app.services.llm.router import LLMRouter, NoProviderAvailable


class FakeProvider(LLMProvider):
    def __init__(
        self,
        name: str,
        *,
        remote: bool = False,
        healthy: bool = True,
        error: LLMError | None = None,
        text: str = "ответ",
    ) -> None:
        self.name = name
        self.model = "fake-model"
        self.is_remote = remote
        self._healthy = healthy
        self._error = error
        self._text = text
        self.calls = 0

    async def complete(self, messages, *, temperature=None, max_tokens=None, json_schema=None):
        self.calls += 1
        if self._error is not None:
            raise self._error
        return LLMResult(
            text=self._text,
            provider=self.name,
            model=self.model,
            usage=Usage(prompt_tokens=3, completion_tokens=5),
            latency_ms=7,
        )

    async def health(self) -> bool:
        return self._healthy


class CollectingAudit:
    def __init__(self) -> None:
        self.entries: list = []

    def record(self, entry) -> None:
        self.entries.append(entry)


def make_config(policy: str = "hybrid", routing: dict[str, list[str]] | None = None, block=()):
    return LLMConfig(
        policy=policy,
        routing=routing or {"chat": ["local", "cloud"]},
        block_cloud_for=set(block),
        health_ttl_s=30,
        providers={
            "local": ProviderConfig("local", "ollama", "http://127.0.0.1:11434", "qwen"),
            "cloud": ProviderConfig("cloud", "openai_compat", "https://api.openai.com/v1", "gpt"),
        },
    )


async def test_local_only_excludes_remote() -> None:
    providers = {"local": FakeProvider("local"), "cloud": FakeProvider("cloud", remote=True)}
    router = LLMRouter(providers, make_config(policy="local_only"))
    assert router.resolve_chain("chat") == ["local"]


async def test_hybrid_falls_back_to_cloud() -> None:
    local = FakeProvider("local", error=LLMError("локальная модель недоступна"))
    cloud = FakeProvider("cloud", remote=True)
    audit = CollectingAudit()
    router = LLMRouter({"local": local, "cloud": cloud}, make_config(), audit)

    result = await router.complete("chat", [])

    assert result.provider == "cloud"
    assert result.fallback_from == "local"
    assert (local.calls, cloud.calls) == (1, 1)
    assert [entry.ok for entry in audit.entries] == [False, True]
    assert audit.entries[0].provider == "local"
    assert audit.entries[1].prompt_tokens == 3


async def test_external_preferred_puts_cloud_first() -> None:
    providers = {"local": FakeProvider("local"), "cloud": FakeProvider("cloud", remote=True)}
    router = LLMRouter(providers, make_config(policy="external_preferred"))
    assert router.resolve_chain("chat") == ["cloud", "local"]


async def test_guard_blocks_cloud_for_sensitive_category() -> None:
    local = FakeProvider("local", error=LLMError("локальная упала"))
    cloud = FakeProvider("cloud", remote=True)
    router = LLMRouter({"local": local, "cloud": cloud}, make_config(block=["pii"]))

    assert router.resolve_chain("chat", category="pii") == ["local"]

    try:
        await router.complete("chat", [], category="pii")
    except NoProviderAvailable as exc:
        assert "local" in exc.errors
    else:
        raise AssertionError("ожидался NoProviderAvailable")
    assert cloud.calls == 0


async def test_unhealthy_provider_is_skipped() -> None:
    local = FakeProvider("local", healthy=False)
    cloud = FakeProvider("cloud", remote=True)
    router = LLMRouter({"local": local, "cloud": cloud}, make_config())

    result = await router.complete("chat", [])

    assert result.provider == "cloud"
    assert local.calls == 0


async def test_no_chain_raises() -> None:
    providers = {"local": FakeProvider("local"), "cloud": FakeProvider("cloud", remote=True)}
    router = LLMRouter(providers, make_config(policy="local_only", routing={"chat": ["cloud"]}))

    try:
        await router.complete("chat", [])
    except NoProviderAvailable as exc:
        assert "политикой" in str(exc)
    else:
        raise AssertionError("ожидался NoProviderAvailable")
