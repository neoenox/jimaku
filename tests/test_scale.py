"""長時間音声のスケール検証。

1時間の素材で, メモリが二重確保にならないこと, 字幕生成が破綻しないことを見る。
"""

from __future__ import annotations

import itertools
import subprocess
from pathlib import Path

import psutil
import pytest

from jimaku.audio import SAMPLE_RATE, decode_audio
from jimaku.cue import CueOptions, Word, build_cues, timing_issues

from .conftest import requires_ffmpeg

HOUR = 3600
CHARS_PER_SEC = 8  # 日本語の早口相当


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


@requires_ffmpeg
def test_one_hour_decode_does_not_double_allocate(tmp_path: Path) -> None:
    """1時間の音声を展開しても, ピークが想定の1.6倍を超えないこと。

    float32 / 16kHz / モノラルで 3600 × 16000 × 4 = 230MB。
    以前は ffmpeg の出力バイト列と配列が同時に存在し, 約2倍になっていた。
    """
    src = tmp_path / "hour.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={HOUR}",
            "-ac", "1", "-ar", str(SAMPLE_RATE), str(src),
        ],
        check=True,
    )
    expected_mb = HOUR * SAMPLE_RATE * 4 / (1024 * 1024)

    before = rss_mb()
    audio = decode_audio(src, duration=HOUR)
    grew = rss_mb() - before

    assert len(audio) == pytest.approx(HOUR * SAMPLE_RATE, rel=0.01)
    # 単一コピーなら +230MB 程度。二重確保なら +460MB 以上になる。
    assert grew < expected_mb * 1.6, (
        f"メモリ増加 {grew:.0f}MB が想定 {expected_mb:.0f}MB の 1.6 倍を超えています"
    )


def test_one_hour_transcript_keeps_every_character() -> None:
    """1時間ぶんの単語列でも文字が欠落せず, 字幕枚数が破綻しないこと。"""
    step = 1.0 / CHARS_PER_SEC
    words = [
        Word(start=round(i * step, 3), end=round((i + 1) * step, 3), text="あ")
        for i in range(HOUR * CHARS_PER_SEC)
    ]
    cues = build_cues(words, CueOptions())

    assert "".join(c.text for c in cues) == "あ" * len(words), "文字が欠落しています"
    # 1時間で 300〜2000 枚に収まる (1枚あたり 1.8〜12 秒)
    assert 300 < len(cues) < 2000, f"字幕枚数が異常です: {len(cues)}"

    for a, b in itertools.pairwise(cues):
        assert a.end <= b.start + 1e-6, "字幕が重なっています"
    assert all(c.start >= 0 for c in cues)


def test_one_hour_transcript_duration_covers_input() -> None:
    """最後の字幕が入力の終端付近まで届いていること (取りこぼし検出)。"""
    step = 1.0 / CHARS_PER_SEC
    total = HOUR * CHARS_PER_SEC
    words = [
        Word(start=round(i * step, 3), end=round((i + 1) * step, 3), text="い")
        for i in range(total)
    ]
    cues = build_cues(words, CueOptions())
    assert cues[-1].start <= HOUR - step * 4
    assert cues[-1].end >= HOUR - 2.0


def test_timing_issues_scale_with_long_input() -> None:
    """長時間入力でも制約未達の件数が常識的な範囲に収まること。"""
    step = 0.5  # 1文字 0.5 秒 = ゆっくり
    words = [
        Word(start=round(i * step, 3), end=round((i + 1) * step, 3), text="う")
        for i in range(600)
    ]
    opts = CueOptions()
    cues = build_cues(words, opts)
    issues = timing_issues(cues, opts)
    assert issues["too_fast"] == 0
    assert issues["too_short"] == 0
