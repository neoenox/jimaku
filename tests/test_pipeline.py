"""パイプラインの統合テスト (ASR だけ差し替える)。"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from jimaku.pipeline import CancelledError, RunOptions, run_video

from .conftest import FakeTranscriber, requires_ffmpeg, words_for

pytestmark = requires_ffmpeg


@pytest.fixture
def fake_asr(monkeypatch: pytest.MonkeyPatch) -> type[FakeTranscriber]:
    from jimaku import pipeline

    FakeTranscriber.words = words_for("今日はいい天気ですね。", 0.0) + words_for(
        "散歩でもしませんか。", 2.0
    )
    FakeTranscriber.calls = []
    monkeypatch.setattr(pipeline, "Transcriber", FakeTranscriber)
    return FakeTranscriber


def test_run_video_writes_subtitles(tmp_path: Path, sample_mp4: Path, fake_asr) -> None:
    out = tmp_path / "out"
    result = run_video(sample_mp4, RunOptions(formats=["srt", "vtt", "txt"], outdir=out))

    assert result.cue_count >= 2
    assert result.words == len(words_for("今日はいい天気ですね。")) + len(
        words_for("散歩でもしませんか。")
    )
    for ext in ("srt", "vtt", "txt"):
        assert result.files[ext].is_file()
        assert result.files[ext].parent == out.resolve()

    srt = result.files["srt"].read_text(encoding="utf-8")
    assert "今日はいい天気ですね。" in srt
    assert "-->" in srt


def test_run_video_reports_progress(tmp_path: Path, sample_mp4: Path, fake_asr) -> None:
    seen: list[float] = []
    run_video(
        sample_mp4,
        RunOptions(formats=["srt"], outdir=tmp_path / "o"),
        progress=lambda f, m: seen.append(f),
    )
    assert seen and seen[-1] == pytest.approx(1.0)
    assert seen == sorted(seen), "進捗は単調増加であること"


def test_run_video_dump_json(tmp_path: Path, sample_mp4: Path, fake_asr) -> None:
    result = run_video(
        sample_mp4,
        RunOptions(formats=["srt"], outdir=tmp_path / "o", dump_json=True),
    )
    assert "json" in result.files
    assert '"words"' in result.files["json"].read_text(encoding="utf-8")


def test_run_video_without_overwrite_keeps_existing(
    tmp_path: Path, sample_mp4: Path, fake_asr
) -> None:
    out = tmp_path / "o"
    out.mkdir()
    target = out / f"{sample_mp4.stem}.srt"
    target.write_text("既存の内容\n", encoding="utf-8")

    result = run_video(
        sample_mp4, RunOptions(formats=["srt"], outdir=out, overwrite=False)
    )
    assert "srt" not in result.files
    assert target.read_text(encoding="utf-8") == "既存の内容\n"


def test_run_video_overwrites_by_default(
    tmp_path: Path, sample_mp4: Path, fake_asr
) -> None:
    out = tmp_path / "o"
    out.mkdir()
    target = out / f"{sample_mp4.stem}.srt"
    target.write_text("既存の内容\n", encoding="utf-8")

    result = run_video(sample_mp4, RunOptions(formats=["srt"], outdir=out))
    assert "srt" in result.files
    assert "既存の内容" not in target.read_text(encoding="utf-8")


def test_run_video_can_be_cancelled(tmp_path: Path, sample_mp4: Path, fake_asr) -> None:
    event = threading.Event()
    event.set()
    with pytest.raises(CancelledError):
        run_video(
            sample_mp4,
            RunOptions(formats=["srt"], outdir=tmp_path / "o", cancel_event=event),
        )


def test_run_video_missing_file(tmp_path: Path, fake_asr) -> None:
    with pytest.raises(FileNotFoundError):
        run_video(tmp_path / "nope.mp4", RunOptions())


def test_run_video_without_audio(tmp_path: Path, silent_mp4: Path, fake_asr) -> None:
    with pytest.raises(RuntimeError):
        run_video(silent_mp4, RunOptions(outdir=tmp_path / "o"))


def test_timing_issues_are_reported(tmp_path: Path, sample_mp4: Path, fake_asr) -> None:
    """どうしても読めない設定では issues に件数が入る。"""
    result = run_video(
        sample_mp4,
        RunOptions(
            formats=["srt"],
            outdir=tmp_path / "o",
            cue=RunOptions().cue.__class__(
                min_duration=5.0, max_cps=40.0, max_cue_width=8, max_line_width=8
            ),
        ),
    )
    assert set(result.issues) == {"too_short", "too_fast"}
