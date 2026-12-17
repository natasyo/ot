"""Загрузка конфигурации приложения из YAML с подстановкой переменных окружения."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LLM_CONFIG = PROJECT_ROOT / "config" / "llm.yaml"
DEFAULT_APP_CONFIG = PROJECT_ROOT / "config" / "app.yaml"

POLICIES = ("local_only", "hybrid", "external_preferred")

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


class ConfigError(ValueError):
    """Некорректная конфигурация."""


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise ConfigError(f"не задана переменная окружения {name}")

        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


@dataclass(slots=True)
class ProviderConfig:
    name: str
    type: str
    base_url: str
    model: str
    api_key_ref: str | None = None
    timeout_s: float = 120.0
    temperature: float = 0.2
    max_tokens: int = 1024
    keep_alive: int = -1
    num_thread: int | None = None
    is_remote: bool | None = None
    send_store_false: bool | None = None
    json_mode: bool = False


@dataclass(slots=True)
class LLMConfig:
    policy: str = "hybrid"
    routing: dict[str, list[str]] = field(default_factory=dict)
    block_cloud_for: set[str] = field(default_factory=set)
    health_ttl_s: float = 30.0
    providers: dict[str, ProviderConfig] = field(default_factory=dict)

    def chain(self, task: str) -> list[str]:
        return list(self.routing.get(task) or self.routing.get("default") or list(self.providers))


@dataclass(slots=True)
class StorageConfig:
    data_dir: Path
    db_path: Path
    audit_enabled: bool = True
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "ot_chunks"


@dataclass(slots=True)
class AppConfig:
    llm: LLMConfig
    storage: StorageConfig
    server: dict[str, Any] = field(default_factory=dict)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"не найден файл конфигурации: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"ожидался YAML-объект в {path}")
    return _expand_env(data)


def _parse_llm(raw: dict[str, Any]) -> LLMConfig:
    llm_raw = raw.get("llm") or {}
    providers_raw = llm_raw.get("providers") or {}
    if not providers_raw:
        raise ConfigError("в конфигурации нет ни одного LLM-провайдера")
    if not isinstance(providers_raw, dict):
        raise ConfigError("'llm.providers' должен быть словарём")

    providers: dict[str, ProviderConfig] = {}
    for name, item in providers_raw.items():
        if not isinstance(item, dict):
            raise ConfigError(f"провайдер '{name}' описан неверно")
        missing = [key for key in ("type", "base_url", "model") if not item.get(key)]
        if missing:
            raise ConfigError(f"у провайдера '{name}' отсутствуют поля: {', '.join(missing)}")
        providers[name] = ProviderConfig(
            name=name,
            type=str(item["type"]),
            base_url=str(item["base_url"]),
            model=str(item["model"]),
            api_key_ref=item.get("api_key_ref"),
            timeout_s=float(item.get("timeout_s", 120)),
            temperature=float(item.get("temperature", 0.2)),
            max_tokens=int(item.get("max_tokens", 1024)),
            keep_alive=int(item.get("keep_alive", -1)),
            num_thread=item.get("num_thread"),
            is_remote=item.get("is_remote"),
            send_store_false=item.get("send_store_false"),
            json_mode=bool(item.get("json_mode", False)),
        )

    policy = str(llm_raw.get("policy", "hybrid"))
    if policy not in POLICIES:
        raise ConfigError(f"неизвестная политика '{policy}', допустимо: {', '.join(POLICIES)}")

    routing_raw = llm_raw.get("routing") or {"default": list(providers)}
    routing: dict[str, list[str]] = {}
    for task, chain in routing_raw.items():
        if not isinstance(chain, list) or not chain:
            raise ConfigError(f"маршрут '{task}' должен быть непустым списком")
        unknown = [name for name in chain if name not in providers]
        if unknown:
            raise ConfigError(f"маршрут '{task}' ссылается на неизвестных провайдеров: {unknown}")
        routing[str(task)] = [str(name) for name in chain]

    guards = (llm_raw.get("guards") or {}).get("block_cloud_for") or []
    return LLMConfig(
        policy=policy,
        routing=routing,
        block_cloud_for={str(item) for item in guards},
        health_ttl_s=float(llm_raw.get("health_ttl_s", 30)),
        providers=providers,
    )


def _parse_storage(raw: dict[str, Any]) -> StorageConfig:
    storage_raw = raw.get("storage") or {}
    data_dir = Path(os.environ.get("OT_DATA_DIR", storage_raw.get("data_dir", "backend/data")))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    db_path = Path(os.environ.get("OT_DB_PATH", storage_raw.get("db_path", "app.db")))
    if not db_path.is_absolute():
        db_path = data_dir / db_path
    return StorageConfig(
        data_dir=data_dir,
        db_path=db_path,
        audit_enabled=bool(storage_raw.get("audit_enabled", True)),
        qdrant_url=os.environ.get(
            "OT_QDRANT_URL", str(storage_raw.get("qdrant_url", "http://127.0.0.1:6333"))
        ),
        qdrant_collection=os.environ.get(
            "OT_QDRANT_COLLECTION", str(storage_raw.get("qdrant_collection", "ot_chunks"))
        ),
    )


def load_config(
    llm_path: Path | str | None = None,
    app_path: Path | str | None = None,
) -> AppConfig:
    """Читает llm.yaml и app.yaml, применяет переменные окружения и проверяет результат."""
    env_file = Path(os.environ.get("OT_ENV_FILE", PROJECT_ROOT / ".env"))
    if env_file.exists():
        load_dotenv(env_file, override=False)

    llm_file = Path(llm_path or os.environ.get("OT_LLM_CONFIG", DEFAULT_LLM_CONFIG))
    app_file = Path(app_path or os.environ.get("OT_APP_CONFIG", DEFAULT_APP_CONFIG))

    app_raw = _read_yaml(app_file)
    config = AppConfig(
        llm=_parse_llm(_read_yaml(llm_file)),
        storage=_parse_storage(app_raw),
        server=dict(app_raw.get("server") or {}),
    )

    if policy := os.environ.get("OT_LLM_POLICY"):
        if policy not in POLICIES:
            raise ConfigError(f"OT_LLM_POLICY='{policy}' недопустим")
        config.llm.policy = policy

    return config
