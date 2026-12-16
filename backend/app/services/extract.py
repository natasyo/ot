"""Извлечение текста из PDF, DOCX и RTF с удалением колонтитулов и номеров страниц."""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".docx", ".rtf"}

_PAGE_NUMBER = re.compile(r"^\s*(?:[-–—]\s*)?\d{1,4}(?:\s*[-–—])?\s*$")


class ExtractError(RuntimeError):
    """Не удалось получить текст из файла."""


def _drop_repeated_lines(pages: list[str]) -> str:
    """Убирает колонтитулы: строки, повторяющиеся почти на каждой странице."""
    if len(pages) < 3:
        return "\n".join(pages)

    counts: Counter[str] = Counter()
    for page in pages:
        unique = {line.strip() for line in page.splitlines() if line.strip()}
        counts.update(unique)

    threshold = max(3, int(len(pages) * 0.6))
    repeated = {line for line, hits in counts.items() if hits >= threshold and len(line) < 120}

    kept: list[str] = []
    for page in pages:
        for line in page.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped in repeated or _PAGE_NUMBER.match(stripped):
                continue
            kept.append(stripped)
    return "\n".join(kept)


def extract_pdf(path: Path) -> tuple[str, int]:
    import pymupdf

    try:
        with pymupdf.open(path) as document:
            pages = [page.get_text("text") or "" for page in document]
            page_count = document.page_count
    except Exception as exc:
        raise ExtractError(f"{path.name}: не удалось открыть PDF ({exc})") from exc

    text = _drop_repeated_lines(pages)
    if not text.strip():
        raise ExtractError(
            f"{path.name}: текст не извлечён — вероятно, скан без слоя текста (нужен OCR)"
        )
    return text, page_count


def extract_docx(path: Path) -> tuple[str, None]:
    import docx

    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise ExtractError(f"{path.name}: не удалось открыть DOCX ({exc})") from exc

    lines: list[str] = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                lines.append(" | ".join(cells))

    text = "\n".join(line.strip() for line in lines if line.strip())
    if not text:
        raise ExtractError(f"{path.name}: документ не содержит текста")
    return text, None


def extract_rtf(path: Path) -> tuple[str, None]:
    from striprtf.striprtf import rtf_to_text

    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExtractError(f"{path.name}: не удалось прочитать RTF ({exc})") from exc

    try:
        text = rtf_to_text(raw.decode("utf-8-sig", errors="replace"))
    except Exception as exc:
        raise ExtractError(f"{path.name}: не удалось открыть RTF ({exc})") from exc

    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not text:
        raise ExtractError(f"{path.name}: документ не содержит текста")
    return text, None


def extract(path: Path | str) -> tuple[str, int | None]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED:
        supported = ", ".join(sorted(SUPPORTED))
        raise ExtractError(f"{file_path.name}: поддерживаются только {supported}")
    if not file_path.exists():
        raise ExtractError(f"файл не найден: {file_path}")
    if suffix == ".pdf":
        return extract_pdf(file_path)
    if suffix == ".docx":
        return extract_docx(file_path)
    return extract_rtf(file_path)
