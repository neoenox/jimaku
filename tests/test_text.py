from __future__ import annotations

import pytest

from jimaku.text import (
    NO_LINE_START,
    char_width,
    is_sentence_end,
    looks_japanese,
    normalize_space,
    text_width,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("あ", 1.0),
        ("a", 0.5),
        ("。", 1.0),
        ("", 0.0),
        ("字幕です", 4.0),
    ],
)
def test_text_width(text: str, expected: float) -> None:
    assert text_width(text) == pytest.approx(expected)


def test_char_width_mixed() -> None:
    assert char_width("ｱ") == pytest.approx(0.5)
    assert char_width("ア") == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("これはテストです。", True),
        ("本当に？", True),
        ("すごい！", True),
        ("「そうですか。」", True),
        ("まだ途中で", False),
        ("", False),
    ],
)
def test_is_sentence_end(text: str, expected: bool) -> None:
    assert is_sentence_end(text) is expected


def test_normalize_space() -> None:
    assert normalize_space("  a   b\u3000c ") == "a b c"


def test_looks_japanese() -> None:
    assert looks_japanese("こんにちは")
    assert not looks_japanese("hello world")


def test_no_line_start_contains_punctuation() -> None:
    for ch in "、。！？」』）":
        assert ch in NO_LINE_START
