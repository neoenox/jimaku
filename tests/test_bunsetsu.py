from __future__ import annotations

import pytest

from jimaku.bunsetsu import chunk_bunsetsu, wrap_text
from jimaku.text import NO_LINE_END, NO_LINE_START, text_width


def texts(s: str) -> list[str]:
    return [c.text for c in chunk_bunsetsu(s)]


def test_chunk_basic_particles() -> None:
    # 助詞は前の語に付く
    assert texts("今日はいい天気ですね。") == ["今日は", "いい天気ですね。"]


def test_chunk_keeps_punctuation() -> None:
    chunks = texts("散歩でもしませんか。")
    assert chunks[-1].endswith("。")


def test_chunk_offsets_are_consistent() -> None:
    src = "駅前の新しいカフェに行ってみたいんですよ。"
    chunks = chunk_bunsetsu(src)
    assert "".join(c.text for c in chunks) == src
    for c in chunks:
        assert src[c.start : c.end] == c.text


def test_chunk_suffix_attaches() -> None:
    # 接尾辞は前の語と一体
    assert texts("田中さんが来た。")[0] == "田中さんが"


def test_chunk_prefix_attaches() -> None:
    assert texts("お茶を飲む。")[0] == "お茶を"


def test_wrap_never_starts_line_with_punctuation() -> None:
    lines = wrap_text(
        "東京から大阪まで新幹線で移動する場合、だいたい二時間半くらいかかります。",
        max_width=16,
        max_lines=2,
    )
    assert len(lines) == 2
    for line in lines[1:]:
        assert line[0] not in NO_LINE_START


def test_wrap_never_ends_line_with_open_bracket() -> None:
    lines = wrap_text(
        "彼女が突然「もう無理かもしれない」と言い出したので驚いた。",
        max_width=14,
        max_lines=3,
    )
    for line in lines:
        assert not line.endswith(tuple(NO_LINE_END))


def test_wrap_prefers_balanced_lines() -> None:
    lines = wrap_text("駅前の新しいカフェに行ってみたいんですよ。", max_width=16)
    assert len(lines) == 2
    widths = [text_width(x) for x in lines]
    assert max(widths) - min(widths) <= 3


def test_wrap_short_text_single_line() -> None:
    assert wrap_text("はい。", max_width=16) == ["はい。"]


def test_wrap_breaks_overlong_chunk() -> None:
    long_token = "あ" * 40
    lines = wrap_text(long_token, max_width=10, max_lines=4)
    assert len(lines) >= 4
    assert all(text_width(x) <= 10 for x in lines)


@pytest.mark.parametrize("width", [10, 13, 16, 20])
def test_wrap_respects_width_when_possible(width: int) -> None:
    text = "この動画では字幕を自動で作る方法を紹介していきます。"
    lines = wrap_text(text, max_width=width, max_lines=3)
    assert "".join(lines) == text.replace("\n", "")
    assert all(text_width(x) <= width + 1 for x in lines)
