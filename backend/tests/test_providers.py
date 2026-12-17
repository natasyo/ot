from __future__ import annotations

import json

import httpx
import pytest

from app.core.config import ProviderConfig
from app.services.llm.base import LLMError, LLMTimeout, LLMUnavailable, Message
from app.services.llm.ollama import OllamaProvider
from app.services.llm.openai_compat import OpenAICompatProvider


def ollama_config(**overrides) -> ProviderConfig:
    params = {
        "name": "local",
        "type": "ollama",
        "base_url": "http://127.0.0.1:11434/",
        "model": "qwen2.5:3b-instruct",
        "timeout_s": 30,
        "keep_alive": -1,
        "num_thread": 4,
    }
    params.update(overrides)
    return ProviderConfig(**params)


async def test_ollama_request_payload_and_response() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "  Согласно п. 5  "},
                "prompt_eval_count": 11,
                "eval_count": 4,
            },
        )

    provider = OllamaProvider(ollama_config(), transport=httpx.MockTransport(handler))
    result = await provider.complete(
        [Message(role="user", content="вопрос")],
        max_tokens=64,
        json_schema={"type": "object"},
    )

    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    payload = captured["payload"]
    assert payload["stream"] is False
    assert payload["keep_alive"] == -1
    assert payload["options"]["num_predict"] == 64
    assert payload["options"]["num_thread"] == 4
    assert payload["format"] == {"type": "object"}
    assert result.text == "Согласно п. 5"
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (11, 4)
    assert provider.is_remote is False


async def test_ollama_http_error_maps_to_llm_error() -> None:
    provider = OllamaProvider(
        ollama_config(),
        transport=httpx.MockTransport(lambda request: httpx.Response(500, text="boom")),
    )
    with pytest.raises(LLMError):
        await provider.complete([Message(role="user", content="x")])


async def test_ollama_empty_answer_is_error() -> None:
    provider = OllamaProvider(
        ollama_config(),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"message": {"content": "  "}})
        ),
    )
    with pytest.raises(LLMError):
        await provider.complete([Message(role="user", content="x")])


async def test_ollama_timeout_and_unavailable_mapping() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    slow = OllamaProvider(ollama_config(), transport=httpx.MockTransport(timeout_handler))
    dead = OllamaProvider(ollama_config(), transport=httpx.MockTransport(connect_handler))

    with pytest.raises(LLMTimeout):
        await slow.complete([Message(role="user", content="x")])
    with pytest.raises(LLMUnavailable):
        await dead.complete([Message(role="user", content="x")])


async def test_ollama_health() -> None:
    healthy = OllamaProvider(
        ollama_config(),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"models": []})),
    )
    assert await healthy.health() is True

    dead = OllamaProvider(
        ollama_config(),
        transport=httpx.MockTransport(
            lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused", request=request))
        ),
    )
    assert await dead.health() is False


def cloud_config(**overrides) -> ProviderConfig:
    params = {
        "name": "cloud",
        "type": "openai_compat",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "api_key_ref": "cloud_openai",
        "timeout_s": 30,
    }
    params.update(overrides)
    return ProviderConfig(**params)


async def test_openai_payload_headers_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OT_SECRET_CLOUD_OPENAI", "sk-test")
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        captured["auth"] = request.headers.get("authorization")
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [{"message": {"content": "ответ модели"}}],
                "usage": {"prompt_tokens": 21, "completion_tokens": 8},
            },
        )

    provider = OpenAICompatProvider(cloud_config(), transport=httpx.MockTransport(handler))
    result = await provider.complete(
        [Message(role="user", content="вопрос")],
        json_schema={"type": "object"},
    )

    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-test"
    assert captured["payload"]["store"] is False
    assert captured["payload"]["response_format"]["type"] == "json_schema"
    assert result.text == "ответ модели"
    assert result.model == "gpt-4o-mini-2024-07-18"
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (21, 8)


async def test_openai_no_store_false_for_third_party_gateway() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    provider = OpenAICompatProvider(
        cloud_config(base_url="https://gateway.local/v1"),
        transport=httpx.MockTransport(handler),
    )
    await provider.complete([Message(role="user", content="x")])
    assert "store" not in captured["payload"]


async def test_zai_uses_json_mode_and_glm_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OT_SECRET_ZAI_API_KEY", "zai-test")
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        captured["auth"] = request.headers.get("authorization")
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "model": "glm-5.4",
                "choices": [{"message": {"content": '{"answer":"ok","citations":[1]}'}}],
            },
        )

    provider = OpenAICompatProvider(
        cloud_config(
            name="zai",
            base_url="https://api.z.ai/api/paas/v4",
            model="glm-5.4",
            api_key_ref="zai_api_key",
            json_mode=True,
        ),
        transport=httpx.MockTransport(handler),
    )
    await provider.complete(
        [Message(role="user", content="вопрос")],
        json_schema={"type": "object"},
    )

    assert captured["url"] == "https://api.z.ai/api/paas/v4/chat/completions"
    assert captured["auth"] == "Bearer zai-test"
    assert captured["payload"]["model"] == "glm-5.4"
    assert captured["payload"]["response_format"] == {"type": "json_object"}


async def test_openai_error_status_and_health() -> None:
    provider = OpenAICompatProvider(
        cloud_config(),
        transport=httpx.MockTransport(lambda request: httpx.Response(401, text="no key")),
    )
    with pytest.raises(LLMError):
        await provider.complete([Message(role="user", content="x")])

    healthy = OpenAICompatProvider(
        cloud_config(),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"data": []})),
    )
    assert await healthy.health() is True
