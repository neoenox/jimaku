from __future__ import annotations

import pytest

from jimaku.cue import Cue
from jimaku.fonts import resolve_font
from jimaku.subtitle import (
    STYLE_PRESETS,
    ass_time,
    srt_time,
    to_ass,
    to_srt,
    to_txt,
    to_vtt,
    vtt_time,
    write_subtitle,
)


@pytest.fixture
def cues() -> list[Cue]:
    return [
        Cue(start=0.0, end=1.32, lines=["今日はいい天気ですね。"]),
        Cue(start=2.16, end=4.5, lines=["ちょっと散歩でも", "しませんか。"]),
    ]


def test_srt_time() -> None:
    assert srt_time(0) == "00:00:00,000"
    assert srt_time(1.5) == "00:00:01,500"
    assert srt_time(3661.234) == "01:01:01,234"


def test_vtt_time_uses_dot() -> None:
    assert vtt_time(1.5) == "00:00:01.500"


def test_ass_time_centiseconds() -> None:
    assert ass_time(0) == "0:00:00.00"
    assert ass_time(1.5) == "0:00:01.50"
    assert ass_time(3661.239) == "1:01:01.24"


def test_to_srt_format(cues: list[Cue]) -> None:
    out = to_srt(cues)
    blocks = out.strip().split("\n\n")
    assert len(blocks) == 2
    assert blocks[0].startswith("1\n00:00:00,000 --> 00:00:01,320")
    assert blocks[1].splitlines()[2:] == ["ちょっと散歩でも", "しませんか。"]


def test_to_vtt_header(cues: list[Cue]) -> None:
    out = to_vtt(cues)
    assert out.startswith("WEBVTT\n")
    assert "00:00:02.160 --> 00:00:04.500" in out


def test_to_txt_without_timestamps(cues: list[Cue]) -> None:
    t = to_txt(cues, timestamps=False)
    assert t.splitlines() == ["今日はいい天気ですね。", "ちょっと散歩でもしませんか。"]


def test_to_ass_structure(cues: list[Cue]) -> None:
    out = to_ass(cues, width=1920, height=1080)
    assert "[Script Info]" in out
    assert "PlayResX: 1920" in out
    assert "PlayResY: 1080" in out
    assert "Format: Layer, Start, End, Style" in out
    assert out.count("Dialogue:") == 2
    # 改行は \N
    assert "ちょっと散歩でも\\Nしませんか。" in out


def test_to_ass_escapes_braces() -> None:
    out = to_ass([Cue(0.0, 1.0, ["a{b}c"])], width=100, height=100)
    assert "a\\{b\\}c" in out


def test_to_ass_font_size_scales_with_height() -> None:
    small = to_ass([], width=1280, height=720)
    large = to_ass([], width=1920, height=1080)
    # フォントは環境で差し替わるため, 解決後の名前で比較する
    family = resolve_font(STYLE_PRESETS["standard"].font)
    assert family in small and family in large
    # Fontsize は高さに比例する
    assert ",37," in small or ",38," in small
    assert ",56," in large or ",55," in large


def test_write_subtitle_utf8(tmp_path, cues: list[Cue]) -> None:
    path = write_subtitle(tmp_path / "out.srt", cues, "srt")
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert "今日はいい天気ですね。" in raw.decode("utf-8")


def test_write_subtitle_rejects_unknown(tmp_path, cues: list[Cue]) -> None:
    with pytest.raises(ValueError):
        write_subtitle(tmp_path / "x.xyz", cues, "xyz")
