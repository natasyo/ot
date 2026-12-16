from __future__ import annotations

from pathlib import Path

import pytest

from app.services.extract import SUPPORTED, ExtractError, extract, extract_rtf


def _cyrillic_rtf() -> str:
    """RTF с кириллицей: часть через \\uN, часть через \\'hh (cp1251)."""
    return (
        "{\\rtf1\\ansi\\ansicpg1251\\deff0{\\fonttbl{\\f0 Times New Roman;}}"
        "\\f0\\fs24\\uc1 1. \\u1055?\\u1077?\\u1088?\\u1074?\\u1099?\\u1081? "
        "\\u1087?\\u1091?\\u1085?\\u1082?\\u1090?."
        "\\par 2. \\'cf\\'ee\\'e2\\'f2\\'ee\\'f0\\'ed\\'fb\\'e9 "
        "\\'e8\\'ed\\'f1\\'f2\\'f0\\'f3\\'ea\\'f2\\'e0\\'e6."
        "\\par }"
    )


def test_rtf_is_supported() -> None:
    assert ".rtf" in SUPPORTED


def test_extract_rtf_decodes_cyrillic(tmp_path: Path) -> None:
    path = tmp_path / "инструкция.rtf"
    path.write_text(_cyrillic_rtf(), encoding="utf-8")

    text, pages = extract_rtf(path)

    assert pages is None
    assert "Первый пункт." in text
    assert "Повторный инструктаж." in text


def test_extract_dispatches_rtf(tmp_path: Path) -> None:
    path = tmp_path / "doc.rtf"
    path.write_text(_cyrillic_rtf(), encoding="utf-8")

    text, pages = extract(path)

    assert pages is None
    assert "Первый пункт." in text


def test_extract_rejects_unknown_extension(tmp_path: Path) -> None:
    path = tmp_path / "doc.txt"
    path.write_text("просто текст", encoding="utf-8")

    with pytest.raises(ExtractError, match="поддерживаются только"):
        extract(path)


def test_extract_rtf_rejects_empty(tmp_path: Path) -> None:
    path = tmp_path / "empty.rtf"
    path.write_text("{\\rtf1\\ansi }", encoding="utf-8")

    with pytest.raises(ExtractError, match="не содержит текста"):
        extract_rtf(path)


def test_extract_rtf_ignores_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "bom.rtf"
    path.write_bytes(b"\xef\xbb\xbf" + _cyrillic_rtf().encode("utf-8"))

    text, _ = extract_rtf(path)

    assert "Первый пункт." in text
    assert not text.startswith("\ufeff")
