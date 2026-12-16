"""Доступ к секретам: переменные окружения, затем системное хранилище (keyring)."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

KEYRING_SERVICE = "ot-assistant"


def secret_env_name(ref: str) -> str:
    return "OT_SECRET_" + ref.upper().replace("-", "_").replace(".", "_")


def resolve_secret(ref: str | None) -> str | None:
    """Возвращает секрет по ссылке (например, 'cloud_openai') или None.

    Порядок: переменная окружения OT_SECRET_<REF> -> keyring -> None.
    Ключи никогда не пишутся в конфиг и не логируются.
    """
    if not ref:
        return None

    if value := os.environ.get(secret_env_name(ref)):
        return value

    try:
        import keyring
    except ImportError:
        logger.debug("keyring не установлен, секрет '%s' недоступен", ref)
        return None

    try:
        return keyring.get_password(KEYRING_SERVICE, ref)
    except Exception as exc:  # хранилище ОС может быть недоступно
        logger.warning("не удалось прочитать секрет '%s' из keyring: %s", ref, exc)
        return None


def mask(secret: str | None) -> str | None:
    if not secret:
        return None
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-2:]}"
