from __future__ import annotations

from app.services.chunker import split_into_chunks

DOCUMENT = """1. Настоящая инструкция определяет порядок проведения инструктажей по охране труда
и распространяется на всех работников организации.

2. Вводный инструктаж проводит специалист по охране труда при приёме на работу.

3. Повторный инструктаж проводится не реже одного раза в шесть месяцев
по программе первичного инструктажа на рабочем месте.
"""


def test_sections_are_detected() -> None:
    units = split_into_chunks(DOCUMENT, max_chars=400, min_chars=10)

    sections = [section for section, _ in units]
    assert "1" in sections
    assert "2" in sections
    assert "3" in sections
    assert all(body.strip() for _, body in units)


def test_section_text_is_not_lost() -> None:
    units = split_into_chunks(DOCUMENT, max_chars=400, min_chars=10)

    joined = "\n".join(body for _, body in units)
    assert "Вводный инструктаж проводит специалист" in joined
    assert "не реже одного раза в шесть месяцев" in joined


def test_long_paragraph_is_split_by_sentences() -> None:
    sentence = "Работник обязан соблюдать требования охраны труда. "
    text = "1. " + sentence * 40

    units = split_into_chunks(text, max_chars=300, min_chars=10)

    assert len(units) > 1
    assert all(len(body) <= 400 for _, body in units)
    assert all(section == "1" for section, _ in units)
    assert all(body.rstrip().endswith(".") for _, body in units)


def test_short_fragments_of_same_section_are_merged() -> None:
    text = "1. Короткий пункт.\nЕщё одна строка того же пункта."

    units = split_into_chunks(text, max_chars=500, min_chars=200)

    assert len(units) == 1
    section, body = units[0]
    assert section == "1"
    assert "Ещё одна строка" in body


def test_article_heading_is_a_boundary() -> None:
    text = "Статья 12. Требования к условиям труда\nТекст статьи о условиях труда."

    units = split_into_chunks(text, max_chars=500, min_chars=10)

    assert units[0][0].lower().startswith("статья 12")
    assert "Требования к условиям труда" in units[0][1]


def test_empty_text_gives_no_chunks() -> None:
    assert split_into_chunks("   \n\n  ") == []
