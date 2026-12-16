"""HTTP-роуты: health, чат, статус провайдеров, безопасный снимок конфигурации."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from app import __version__
from app.core.config import AppConfig
from app.schemas import ChatRequest, ChatResponse, HealthResponse, ProviderStatus
from app.services.llm.base import LLMError, Message
from app.services.llm.router import NoProviderAvailable

router = APIRouter()


def provider_label(cfg: AppConfig, name: str) -> str:
    item = cfg.llm.providers.get(name)
    return item.type if item else "unknown"


def provider_base_url(cfg: AppConfig, name: str) -> str:
    item = cfg.llm.providers.get(name)
    return item.base_url if item else ""


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    providers = request.app.state.providers
    cfg = request.app.state.config
    # Провайдеры, запрещённые политикой (например, внешние при local_only),
    # не опрашиваются — наружу не уходит ни одного запроса.
    allowed = set(request.app.state.router.resolve_chain("default"))

    async def probe(name: str) -> bool:
        return await providers[name].health() if name in allowed else False

    checks = await asyncio.gather(*(probe(name) for name in providers))
    statuses = [
        ProviderStatus(
            name=provider.name,
            model=provider.model,
            remote=provider.is_remote,
            allowed=provider.name in allowed,
            healthy=ok,
        )
        for provider, ok in zip(providers.values(), checks, strict=False)
    ]
    return HealthResponse(
        status="ok" if any(item.healthy for item in statuses) else "degraded",
        policy=cfg.llm.policy,
        version=__version__,
        providers=statuses,
    )


@router.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    messages: list[Message] = []
    if payload.system_prompt:
        messages.append(Message(role="system", content=payload.system_prompt))
    if payload.messages:
        messages.extend(Message(role=item.role, content=item.content) for item in payload.messages)
    elif payload.question:
        messages.append(Message(role="user", content=payload.question))
    else:
        raise HTTPException(status_code=422, detail="нужен 'question' или непустой 'messages'")

    try:
        result = await request.app.state.router.complete(
            payload.task,
            messages,
            category=payload.category,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )
    except NoProviderAvailable as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": "no_provider", "message": str(exc), "errors": exc.errors},
        ) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ChatResponse(
        answer=result.text,
        provider=result.provider,
        model=result.model,
        prompt_tokens=result.usage.prompt_tokens,
        completion_tokens=result.usage.completion_tokens,
        latency_ms=result.latency_ms,
        fallback_from=result.fallback_from,
    )


@router.get("/api/config")
async def public_config(request: Request) -> dict[str, Any]:
    cfg = request.app.state.config
    return {
        "policy": cfg.llm.policy,
        "routing": cfg.llm.routing,
        "guards": {"block_cloud_for": sorted(cfg.llm.block_cloud_for)},
        "health_ttl_s": cfg.llm.health_ttl_s,
        "providers": [
            {
                "name": provider.name,
                "type": provider_label(cfg, provider.name),
                "base_url": provider_base_url(cfg, provider.name),
                "model": provider.model,
                "remote": provider.is_remote,
            }
            for provider in request.app.state.providers.values()
        ],
    }


@router.post("/api/providers/{name}/probe")
async def probe_provider(name: str, request: Request) -> dict[str, Any]:
    provider = request.app.state.providers.get(name)
    if provider is None:
        raise HTTPException(status_code=404, detail=f"провайдер '{name}' не найден")
    try:
        healthy = await provider.health()
    except Exception as exc:  # health не должен отдавать 500 наружу
        return {"name": name, "healthy": False, "error": str(exc)}
    return {"name": name, "healthy": healthy}
