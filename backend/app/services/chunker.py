"""Разбиение нормативного текста на фрагменты по пунктам.

Для нормативки резать «по 500 символов» нельзя: разорванный пункт теряет
смысл и ломает цитирование. Поэтому сначала ищем структурные единицы
(пункты, статьи, главы), а режем по размеру только внутри них.
"""

from __future__ import annotations

import re

MAX_CHARS = 900
MIN_CHARS = 180

# Начало структурной единицы: "1.", "1.2.3.", "Статья 12.", "ГЛАВА 3", "РАЗДЕЛ II".
_SECTION_START = re.compile(
    r"^\s*(?:"
    r"\d+(?:\.\d+)*\.(?:\s|$)"
    r"|\d+(?:\.\d+)*\)(?:\s|$)"
    r"|Стать[яи]\s+[\dIVXLC]+"
    r"|СТАТЬ[ЯИ]\s+[\dIVXLC]+"
    r"|ГЛАВА\s+[\dIVXLC]+"
    r"|Глава\s+[\dIVXLC]+"
    r"|РАЗДЕЛ\s+[IVXLC]+"
    r"|Раздел\s+[IVXLC]+"
    r")"
)

_SECTION_NUMBER = re.compile(
    r"^\s*(\d+(?:\.\d+)*[.)]?|Стать[яи]\s+[\dIVXLC]+|ГЛАВА\s+[\dIVXLC]+|РАЗДЕЛ\s+[IVXLC]+)",
    re.IGNORECASE,
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;:])\s+")


def _section_of(paragraph: str) -> str | None:
    match = _SECTION_NUMBER.match(paragraph)
    if not match:
        return None
    return match.group(1).rstrip(".") or None


def _split_long(text: str, limit: int) -> list[str]:
    """Режет слишком длинный абзац по предложениям, не разрывая их."""
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    buffer = ""
    for sentence in _SENTENCE_SPLIT.split(text):
        candidate = f"{buffer} {sentence}".strip()
        if len(candidate) > limit and buffer:
            parts.append(buffer)
            buffer = sentence
        else:
            buffer = candidate
    if buffer:
        parts.append(buffer)
    return parts


def split_into_chunks(
    text: str,
    *,
    max_chars: int = MAX_CHARS,
    min_chars: int = MIN_CHARS,
) -> list[tuple[str | None, str]]:
    """Возвращает список (пункт, текст), где пункт — метка для цитирования."""
    paragraphs = [line.strip() for line in text.splitlines()]
    paragraphs = [item for item in paragraphs if item]

    units: list[tuple[str | None, str]] = []
    current_section: str | None = None
    buffer = ""

    def flush() -> None:
        nonlocal buffer
        if buffer.strip():
            units.append((current_section, buffer.strip()))
        buffer = ""

    for paragraph in paragraphs:
        starts_new = bool(_SECTION_START.match(paragraph))
        if starts_new:
            flush()
            current_section = _section_of(paragraph)

        if len(paragraph) > max_chars:
            flush()
            for piece in _split_long(paragraph, max_chars):
                units.append((current_section, piece.strip()))
            continue

        candidate = f"{buffer}\n{paragraph}".strip() if buffer else paragraph
        if len(candidate) > max_chars:
            flush()
            buffer = paragraph
        else:
            buffer = candidate

    flush()

    # Слишком короткие «огрызки» присоединяем к соседу, если пункт тот же.
    merged: list[tuple[str | None, str]] = []
    for section, body in units:
        if (
            merged
            and len(body) < min_chars
            and merged[-1][0] == section
            and len(merged[-1][1]) + len(body) <= max_chars
        ):
            merged[-1] = (merged[-1][0], f"{merged[-1][1]}\n{body}")
        else:
            merged.append((section, body))

    return merged
