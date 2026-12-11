"""ffmpeg の異常系と一時ファイルの後始末。

「失敗したときに何も残さない」ことを検証する。
一時ディレクトリはプレフィックスで数える。
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

import jimaku.audio as audio_mod
import jimaku.burn as burn_mod
from jimaku.audio import FFmpegNotFound, decode_audio
from jimaku.burn import BurnOptions, burn_in, embed_softsub
from jimaku.cue import Cue

from .conftest import requires_ffmpeg

TEMP_PREFIXES = ("jimaku-burn-", "jimaku-soft-", "jimaku-audio-")


def leftover_temp_dirs() -> set[Path]:
    base = Path(tempfile.gettempdir())
    found: set[Path] = set()
    for prefix in TEMP_PREFIXES:
        found.update(base.glob(f"{prefix}*"))
    return found


@pytest.fixture
def temp_snapshot() -> set[Path]:
    return leftover_temp_dirs()


def cue() -> list[Cue]:
    return [Cue(0.0, 1.0, ["テスト"])]


# --- 失敗しても何も残さない -----------------------------------------------


@requires_ffmpeg
def test_burn_failure_leaves_no_temp_dir(tmp_path: Path, temp_snapshot: set[Path]) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    out = tmp_path / "out.mp4"

    with pytest.raises(RuntimeError):
        burn_in(broken, cue(), out, width=320, height=240)

    assert not out.exists()
    assert leftover_temp_dirs() == temp_snapshot, "一時ディレクトリが残っています"


@requires_ffmpeg
def test_embed_softsub_failure_leaves_nothing(
    tmp_path: Path, temp_snapshot: set[Path]
) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    out = tmp_path / "out.mp4"

    with pytest.raises(RuntimeError):
        embed_softsub(broken, cue(), out)

    assert not out.exists()
    assert leftover_temp_dirs() == temp_snapshot


@requires_ffmpeg
def test_burn_timeout_removes_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, temp_snapshot: set[Path]
) -> None:
    """ffmpeg がハングした場合, 打ち切って出力を残さない。"""

    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=kwargs.get("timeout"))

    monkeypatch.setattr(burn_mod.subprocess, "run", fake_run)
    out = tmp_path / "out.mp4"
    # 途中まで書かれた状態を作る
    out.write_bytes(b"partial")

    with pytest.raises(RuntimeError, match="タイムアウト"):
        burn_in(
            tmp_path / "in.mp4",
            cue(),
            out,
            width=320,
            height=240,
            opts=BurnOptions(timeout=1),
        )

    assert not out.exists(), "打ち切り時に不完全な出力が残っています"
    assert leftover_temp_dirs() == temp_snapshot


@requires_ffmpeg
def test_embed_softsub_timeout_removes_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, temp_snapshot: set[Path]
) -> None:
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=kwargs.get("timeout"))

    monkeypatch.setattr(burn_mod.subprocess, "run", fake_run)
    out = tmp_path / "out.mp4"
    out.write_bytes(b"partial")

    with pytest.raises(RuntimeError, match="タイムアウト"):
        embed_softsub(tmp_path / "in.mp4", cue(), out, timeout=1)

    assert not out.exists()
    assert leftover_temp_dirs() == temp_snapshot


# --- 音声デコード ---------------------------------------------------------


def test_decode_audio_reports_missing_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio_mod.shutil, "which", lambda name: None)
    with pytest.raises(FFmpegNotFound):
        decode_audio(Path("whatever.wav"))


@requires_ffmpeg
def test_decode_audio_broken_input_is_reported(tmp_path: Path) -> None:
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"\x00" * 100)
    with pytest.raises(RuntimeError, match="音声を抽出できませんでした"):
        decode_audio(broken)


@requires_ffmpeg
def test_decode_audio_leaves_no_temp_files(
    tmp_path: Path, sample_wav: Path, temp_snapshot: set[Path]
) -> None:
    audio = decode_audio(sample_wav)
    assert len(audio) > 0
    assert leftover_temp_dirs() == temp_snapshot


@requires_ffmpeg
def test_probe_failure_is_reported(tmp_path: Path) -> None:
    broken = tmp_path / "x.mp4"
    broken.write_bytes(b"junk")
    with pytest.raises(RuntimeError):
        audio_mod.probe(broken)


# --- 途中で落ちても壊れない -------------------------------------------------


@requires_ffmpeg
def test_burn_can_run_twice_to_the_same_output(tmp_path: Path, sample_mp4: Path) -> None:
    """同じ出力先への再実行で失敗しない (一時ディレクトリが残らない)。"""
    out = tmp_path / "out.mp4"
    burn_in(sample_mp4, cue(), out, width=640, height=360)
    first = out.stat().st_size
    burn_in(sample_mp4, cue(), out, width=640, height=360)
    assert out.is_file() and out.stat().st_size > 0
    assert first > 0
