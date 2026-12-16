"""Фабрика провайдеров и экспорт публичных типов LLM-слоя."""

from __future__ import annotations

from typing import Any

from app.core.config import LLMConfig, ProviderConfig
from app.services.llm.base import (
    LLMError,
    LLMProvider,
    LLMResult,
    LLMTimeout,
    LLMUnavailable,
    Message,
    Usage,
)
from app.services.llm.ollama import OllamaProvider
from app.services.llm.openai_compat import OpenAICompatProvider

_PROVIDER_TYPES = {
    "ollama": OllamaProvider,
    "openai_compat": OpenAICompatProvider,
}


def create_provider(cfg: ProviderConfig, **kwargs: Any) -> LLMProvider:
    try:
        factory = _PROVIDER_TYPES[cfg.type]
    except KeyError:
        raise ValueError(
            f"неизвестный тип провайдера '{cfg.type}' (доступно: {', '.join(_PROVIDER_TYPES)})"
        ) from None
    return factory(cfg, **kwargs)


def build_providers(cfg: LLMConfig, **kwargs: Any) -> dict[str, LLMProvider]:
    return {name: create_provider(item, **kwargs) for name, item in cfg.providers.items()}


__all__ = [
    "LLMError",
    "LLMProvider",
    "LLMResult",
    "LLMTimeout",
    "LLMUnavailable",
    "Message",
    "Usage",
    "build_providers",
    "create_provider",
]
