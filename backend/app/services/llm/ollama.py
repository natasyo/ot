"""Локальный провайдер на базе Ollama (нативный API)."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

import httpx

from app.core.config import ProviderConfig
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

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}


def is_local_url(url: str) -> bool:
    return (urlparse(url).hostname or "") in _LOCAL_HOSTS


class OllamaProvider(LLMProvider):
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
        self.keep_alive = cfg.keep_alive
        self.num_thread = cfg.num_thread
        self.temperature = cfg.temperature
        self.max_tokens = cfg.max_tokens
        self.is_remote = (
            cfg.is_remote if cfg.is_remote is not None else not is_local_url(self.base_url)
        )
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=self._transport,
        )

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResult:
        options: dict[str, Any] = {
            "temperature": self.temperature if temperature is None else temperature,
            "num_predict": max_tokens or self.max_tokens,
        }
        if self.num_thread:
            options["num_thread"] = self.num_thread

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": item.role, "content": item.content} for item in messages],
            "stream": False,
            "options": options,
            "keep_alive": self.keep_alive,
        }
        if json_schema is not None:
            payload["format"] = json_schema

        started = time.perf_counter()
        async with self._client() as client:
            try:
                response = await client.post("/api/chat", json=payload)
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

        text = str((data.get("message") or {}).get("content") or "").strip()
        if not text:
            raise LLMError(f"{self.name}: пустой ответ модели")

        return LLMResult(
            text=text,
            provider=self.name,
            model=self.model,
            usage=Usage(
                prompt_tokens=int(data.get("prompt_eval_count") or 0),
                completion_tokens=int(data.get("eval_count") or 0),
            ),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    async def health(self) -> bool:
        async with self._client() as client:
            try:
                response = await client.get("/api/tags", timeout=5.0)
            except httpx.HTTPError:
                return False
        return response.status_code < 400
