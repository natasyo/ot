"""Точка входа FastAPI: собирает конфигурацию, провайдеров и роутер."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api.rag_routes import router as rag_router
from app.api.routes import router as api_router
from app.core.config import AppConfig, load_config
from app.db.audit import AuditLog, NullAuditLog, SqliteAuditLog
from app.services.llm import LLMProvider, build_providers
from app.services.llm.router import LLMRouter
from app.services.rag_runtime import RagRuntime

logger = logging.getLogger("ot")

STATIC_DIR = Path(__file__).resolve().parent / "static"


def setup_logging() -> None:
    level = os.environ.get("OT_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def create_app(
    config: AppConfig | None = None,
    providers: dict[str, LLMProvider] | None = None,
    audit: AuditLog | None = None,
    rag: RagRuntime | None = None,
) -> FastAPI:
    setup_logging()
    cfg = config or load_config()
    provider_map = providers if providers is not None else build_providers(cfg.llm)
    if audit is None:
        audit = SqliteAuditLog(cfg.storage.db_path) if cfg.storage.audit_enabled else NullAuditLog()

    llm_router = LLMRouter(provider_map, cfg.llm, audit)
    rag_runtime = rag or RagRuntime(cfg, llm_router)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        described = ", ".join(
            f"{item.name}({'remote' if item.is_remote else 'local'})"
            for item in provider_map.values()
        )
        logger.info(
            "OT Assistant %s: политика=%s, провайдеры=%s",
            __version__,
            cfg.llm.policy,
            described or "нет",
        )
        yield
        rag_runtime.close()

    app = FastAPI(title="OT Assistant API", version=__version__, lifespan=lifespan)
    app.state.config = cfg
    app.state.providers = provider_map
    app.state.router = llm_router
    app.state.rag = rag_runtime
    app.include_router(api_router)
    app.include_router(rag_router)
    # Монтируется последним: /api и /docs уже заняты явными маршрутами.
    if STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
    return app
