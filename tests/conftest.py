"""テスト共通のフィクスチャ。"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import ClassVar

import pytest

from jimaku.cue import Cue, Word
from jimaku.pipeline import RunResult

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
requires_ffmpeg = pytest.mark.skipif(
    not HAS_FFMPEG, reason="ffmpeg / ffprobe が必要です"
)


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


@pytest.fixture
def sample_wav(tmp_path: Path) -> Path:
    """3秒の正弦波 WAV (16kHz モノラル)。"""
    out = tmp_path / "sample.wav"
    _ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(out),
        ]
    )
    return out


@pytest.fixture
def sample_mp4(tmp_path: Path) -> Path:
    """音声つきの小さい mp4 (640x360, 2秒)。"""
    out = tmp_path / "sample.mp4"
    _ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=640x360:d=2:r=15",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out),
        ]
    )
    return out


@pytest.fixture
def silent_mp4(tmp_path: Path) -> Path:
    """音声トラックの無い mp4。"""
    out = tmp_path / "silent.mp4"
    _ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:d=1:r=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ]
    )
    return out


def words_for(text: str, t0: float = 0.0, per_char: float = 0.12) -> list[Word]:
    """1文字ずつ等間隔に並べた擬似単語列。"""
    out: list[Word] = []
    t = t0
    for ch in text:
        out.append(Word(start=round(t, 3), end=round(t + per_char, 3), text=ch))
        t += per_char
    return out


class FakeTranscriber:
    """モデルを読まずに固定の単語列を返す差し替え用。"""

    words: ClassVar[list[Word]] = []
    calls: ClassVar[list[dict]] = []
    device = "cpu"
    compute_type = "int8"

    def __init__(self, model: str, **kwargs: object) -> None:
        self.model_id = model
        self.kwargs = kwargs

    def load(self) -> object:
        return object()

    def transcribe(self, audio, opts=None, *, duration=None, progress=None):
        type(self).calls.append({"duration": duration, "opts": opts})
        if progress:
            progress(0.5, "認識中")
            progress(1.0, "認識完了")
        return list(type(self).words)


def fake_run_result(
    source: Path, formats: list[str], *, burn: bool = False
) -> RunResult:
    """server テスト用: 実ファイルを書いて結果を返す。"""
    cues = [
        Cue(start=0.0, end=1.2, lines=["こんにちは。"]),
        Cue(start=1.4, end=2.6, lines=["いい天気ですね。"]),
    ]
    files: dict[str, Path] = {}
    for fmt in formats:
        path = source.with_suffix(f".{fmt}")
        path.write_text(f"{fmt} ダミー\n", encoding="utf-8")
        files[fmt] = path
    if burn:
        hardsub = source.with_suffix(".hardsub.mp4")
        hardsub.write_bytes(b"fake-hardsub")
        files["hardsub"] = hardsub
    return RunResult(
        source=source,
        cues=cues,
        files=files,
        media=None,
        words=12,
        elapsed=0.5,
        issues={"too_short": 0, "too_fast": 0},
        style=None,
        width=640,
        height=360,
    )
