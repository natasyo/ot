"""Маршрутизация запросов между локальным и внешним провайдерами."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

from app.core.config import LLMConfig
from app.db.audit import AuditEntry, AuditLog, NullAuditLog
from app.services.llm.base import LLMError, LLMProvider, LLMResult, Message

logger = logging.getLogger(__name__)


class NoProviderAvailable(LLMError):
    """Ни один провайдер не смог ответить."""

    def __init__(self, task: str, errors: dict[str, str]) -> None:
        self.task = task
        self.errors = errors
        detail = (
            "; ".join(f"{name}: {reason}" for name, reason in errors.items())
            or "нет провайдеров"
        )
        super().__init__(f"нет доступных провайдеров для задачи '{task}' ({detail})")


class LLMRouter:
    """Применяет политику, guard-правила и откат по цепочке провайдеров."""

    def __init__(
        self,
        providers: dict[str, LLMProvider],
        cfg: LLMConfig,
        audit: AuditLog | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.providers = providers
        self.cfg = cfg
        self.audit = audit or NullAuditLog()
        self._clock = clock
        self._health: dict[str, tuple[float, bool]] = {}

    def resolve_chain(self, task: str, category: str | None = None) -> list[str]:
        """Возвращает порядок провайдеров с учётом политики и guard-правил."""
        chain: list[str] = []
        for name in self.cfg.chain(task):
            if name in self.providers and name not in chain:
                chain.append(name)

        if self.cfg.policy == "local_only":
            chain = [name for name in chain if not self.providers[name].is_remote]
        elif self.cfg.policy == "external_preferred":
            chain.sort(key=lambda name: 0 if self.providers[name].is_remote else 1)

        if category and category in self.cfg.block_cloud_for:
            chain = [name for name in chain if not self.providers[name].is_remote]

        return chain

    async def _healthy(self, name: str) -> bool:
        now = self._clock()
        cached = self._health.get(name)
        if cached and now - cached[0] < self.cfg.health_ttl_s:
            return cached[1]
        try:
            ok = await self.providers[name].health()
        except Exception as exc:  # health-check не должен ронять запрос
            logger.warning("health-check '%s' упал: %s", name, exc)
            ok = False
        self._health[name] = (now, ok)
        return ok

    async def complete(
        self,
        task: str,
        messages: Sequence[Message],
        *,
        category: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResult:
        chain = self.resolve_chain(task, category)
        if not chain:
            raise NoProviderAvailable(
                task,
                {"-": "провайдеры отключены политикой или guard-правилом"},
            )

        errors: dict[str, str] = {}
        first_attempt: str | None = None

        for name in chain:
            provider = self.providers[name]
            if not await self._healthy(name):
                errors[name] = "health-check не пройден"
                self._record(
                    task, category, provider.name, provider.model, None, False, "unhealthy"
                )
                continue

            if first_attempt is None:
                first_attempt = name

            try:
                result = await provider.complete(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_schema=json_schema,
                )
            except LLMError as exc:
                errors[name] = str(exc)
                logger.warning("провайдер '%s' не ответил: %s", name, exc)
                self._record(task, category, provider.name, provider.model, None, False, str(exc))
                continue

            if first_attempt != name:
                result.fallback_from = first_attempt
                logger.info(
                    "ответ получен резервным провайдером '%s' вместо '%s'", name, first_attempt
                )

            self._record(task, category, provider.name, provider.model, result, True, None)
            return result

        raise NoProviderAvailable(task, errors)

    def _record(
        self,
        task: str,
        category: str | None,
        provider: str,
        model: str,
        result: LLMResult | None,
        ok: bool,
        error: str | None,
    ) -> None:
        entry = AuditEntry(
            task=task,
            category=category,
            provider=provider,
            model=model,
            prompt_tokens=result.usage.prompt_tokens if result else 0,
            completion_tokens=result.usage.completion_tokens if result else 0,
            latency_ms=result.latency_ms if result else None,
            ok=ok,
            error=error,
        )
        try:
            self.audit.record(entry)
        except Exception as exc:  # аудит не должен ломать основной сценарий
            logger.error("не удалось записать запись аудита: %s", exc)
