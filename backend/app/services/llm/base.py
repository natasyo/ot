"""Базовые типы LLM-слоя: сообщения, результат, провайдер, ошибки."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant"]


@dataclass(slots=True)
class Message:
    role: Role
    content: str


@dataclass(slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(slots=True)
class LLMResult:
    text: str
    provider: str
    model: str
    usage: Usage = field(default_factory=Usage)
    latency_ms: int = 0
    fallback_from: str | None = None


class LLMError(Exception):
    """Провайдер не смог выдать ответ."""


class LLMTimeout(LLMError):
    """Провайдер не ответил в отведённое время."""


class LLMUnavailable(LLMError):
    """Провайдер недоступен (сеть, процесс не запущен)."""


class LLMProvider(ABC):
    """Единый интерфейс модели: локальной или внешней."""

    name: str
    model: str
    is_remote: bool

    @abstractmethod
    async def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResult:
        """Возвращает ответ модели; при любой проблеме бросает LLMError."""

    async def health(self) -> bool:
        """Быстрая проверка доступности провайдера."""
        return True

    @property
    def label(self) -> str:
        return f"{self.name}/{self.model}"
