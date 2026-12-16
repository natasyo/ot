"""Pydantic-схемы HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant"]


class ChatMessageIn(BaseModel):
    role: Role
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[ChatMessageIn] | None = None
    question: str | None = Field(default=None, min_length=1)
    task: str = "chat"
    category: str | None = None
    system_prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)


class ChatResponse(BaseModel):
    answer: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    fallback_from: str | None = None


class ProviderStatus(BaseModel):
    name: str
    model: str
    remote: bool
    allowed: bool = True
    healthy: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    policy: str
    version: str
    providers: list[ProviderStatus]
