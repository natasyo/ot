"""Провайдер для OpenAI-совместимых API: OpenAI, OpenRouter, vLLM, LM Studio, шлюзы."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

import httpx

from app.core.config import ProviderConfig
from app.core.secrets import resolve_secret
from app.services.llm.base import (
    LLMError,
    LLMProvider,
    LLMResult,
    LLMTimeout,
    LLMUnavailable,
    Message,
    Usage,
)

logger = logging.getLogger(__name__)

_OPENAI_HOSTS = {"api.openai.com"}


def _wants_store_false(cfg: ProviderConfig) -> bool:
    if cfg.send_store_false is not None:
        return cfg.send_store_false
    return (urlparse(cfg.base_url).hostname or "") in _OPENAI_HOSTS


class OpenAICompatProvider(LLMProvider):
    def __init__(
        self,
        cfg: ProviderConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = cfg.name
        self.model = cfg.model
        self.base_url = cfg.base_url.rstrip("/")
        self.timeout = httpx.Timeout(cfg.timeout_s, connect=10.0)
        self.temperature = cfg.temperature
        self.max_tokens = cfg.max_tokens
        self.is_remote = cfg.is_remote if cfg.is_remote is not None else True
        self._api_key_ref = cfg.api_key_ref
        self._send_store_false = _wants_store_false(cfg)
        self._json_mode = cfg.json_mode
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self.timeout, transport=self._transport)

    def _headers(self) -> dict[str, str]:
        key = resolve_secret(self._api_key_ref)
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": item.role, "content": item.content} for item in messages],
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if self._send_store_false:
            payload["store"] = False
        if json_schema is not None:
            if self._json_mode:
                payload["response_format"] = {"type": "json_object"}
            else:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "response", "schema": json_schema, "strict": True},
                }

        url = f"{self.base_url}/chat/completions"
        started = time.perf_counter()
        async with self._client() as client:
            try:
                response = await client.post(url, json=payload, headers=self._headers())
            except httpx.TimeoutException as exc:
                raise LLMTimeout(f"{self.name}: таймаут запроса") from exc
            except httpx.HTTPError as exc:
                raise LLMUnavailable(f"{self.name}: недоступен ({exc.__class__.__name__})") from exc

        if response.status_code >= 400:
            raise LLMError(f"{self.name}: HTTP {response.status_code} {response.text[:200]}")
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError(f"{self.name}: некорректный JSON в ответе") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"{self.name}: в ответе нет choices")
        text = str((choices[0].get("message") or {}).get("content") or "").strip()
        if not text:
            raise LLMError(f"{self.name}: пустой ответ модели")

        raw_usage = data.get("usage") or {}
        return LLMResult(
            text=text,
            provider=self.name,
            model=str(data.get("model") or self.model),
            usage=Usage(
                prompt_tokens=int(raw_usage.get("prompt_tokens") or 0),
                completion_tokens=int(raw_usage.get("completion_tokens") or 0),
            ),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    async def health(self) -> bool:
        async with self._client() as client:
            try:
                response = await client.get(
                    f"{self.base_url}/models",
                    headers=self._headers(),
                    timeout=5.0,
                )
            except httpx.HTTPError:
                return False
        # 401/403 — ключ не задан или неверен, провайдер непригоден
        return response.status_code < 400
