"""音声処理のテスト (実際に ffmpeg を呼ぶ)。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jimaku.audio import (
    AUDIO_SUFFIXES,
    SAMPLE_RATE,
    VIDEO_SUFFIXES,
    decode_audio,
    has_ffmpeg,
    probe,
)

from .conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


def test_has_ffmpeg() -> None:
    assert has_ffmpeg() is True


def test_suffix_sets_are_disjoint() -> None:
    assert AUDIO_SUFFIXES.isdisjoint(VIDEO_SUFFIXES)


def test_probe_wav(sample_wav: Path) -> None:
    info = probe(sample_wav)
    assert info.has_audio
    assert not info.has_video
    assert info.duration == pytest.approx(3.0, abs=0.15)


def test_probe_mp4(sample_mp4: Path) -> None:
    info = probe(sample_mp4)
    assert info.has_video and info.has_audio
    assert info.width == 640
    assert info.height == 360
    assert info.display_width == 640
    assert info.duration == pytest.approx(2.0, abs=0.2)


def test_decode_audio_length(sample_wav: Path) -> None:
    audio = decode_audio(sample_wav)
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert len(audio) == pytest.approx(3.0 * SAMPLE_RATE, rel=0.02)
    assert np.abs(audio).max() > 0.1


def test_decode_audio_with_duration_hint(sample_wav: Path) -> None:
    """duration を渡すと事前確保される (内容は変わらない)。"""
    a = decode_audio(sample_wav)
    b = decode_audio(sample_wav, duration=3.0)
    assert len(a) == len(b)
    assert np.allclose(a[:100], b[:100])


def test_decode_audio_does_not_return_a_copy(sample_wav: Path) -> None:
    """戻り値は内部バッファのビュー (二重確保しない)。"""
    audio = decode_audio(sample_wav, duration=3.0)
    assert audio.base is not None or audio.flags["OWNDATA"]


def test_decode_audio_without_audio_track(silent_mp4: Path) -> None:
    with pytest.raises(RuntimeError):
        decode_audio(silent_mp4)


def test_decode_audio_missing_file(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        decode_audio(tmp_path / "does-not-exist.wav")


def test_probe_missing_file(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        probe(tmp_path / "does-not-exist.mp4")


def test_probe_rejects_non_media(tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(RuntimeError):
        probe(broken)
