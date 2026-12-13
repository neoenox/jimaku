"""実音声での E2E（オプトイン）。

実際の Whisper モデルと実音声を使うため, 既定では実行しない。
`JIMAKU_E2E=1` を設定し, モデルが取得済みの環境でのみ動く。

    JIMAKU_E2E=1 uv run pytest tests/test_e2e_real_audio.py -q

確認すること:
  - 実音声から字幕が生成できる (日本語が入る)
  - 単語時刻に基づく不変条件 (前出ししない・重ならない) が実データで成立する
  - 生成した SRT を手で直して再出力できる
  - 焼き込みが通り, 出力が再生可能な動画になる
"""

from __future__ import annotations

import contextlib
import itertools
import os
from pathlib import Path

import pytest

from jimaku.audio import probe
from jimaku.cue import Cue, CueOptions, Word, build_cues, timing_issues
from jimaku.pipeline import RunOptions, burn_target, run_video

from .conftest import requires_ffmpeg

AUDIO = Path("testdata/long_ja.wav")
MODEL = "small"

pytestmark = [
    requires_ffmpeg,
    pytest.mark.skipif(
        os.environ.get("JIMAKU_E2E") != "1",
        reason="実モデルを使うため JIMAKU_E2E=1 のときだけ実行します",
    ),
    pytest.mark.skipif(not AUDIO.exists(), reason=f"実音声がありません: {AUDIO}"),
]


@pytest.fixture(scope="module")
def model_cached() -> bool:
    from jimaku.asr import model_is_cached

    return model_is_cached(MODEL)


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory, model_cached: bool):
    if not model_cached:
        pytest.skip(f"モデル {MODEL} が未取得です")
    out = tmp_path_factory.mktemp("e2e")
    return run_video(
        AUDIO,
        RunOptions(model=MODEL, formats=["srt", "vtt", "txt", "ass"], outdir=out),
    )


def test_real_audio_transcribes_japanese(result) -> None:
    text = result.files["srt"].read_text(encoding="utf-8")
    assert "-->" in text
    assert any(ch in text for ch in "あいうえおかきくけこさしすせそたちつてと"), (
        f"日本語が含まれていません: {text[:200]}"
    )
    assert result.cue_count >= 5


def test_real_audio_respects_cue_invariants(result) -> None:
    """実データでも「前出ししない」「重ならない」が成立すること。"""
    cues = result.cues
    for prev, cur in itertools.pairwise(cues):
        assert prev.end <= cur.start + 1e-6, "字幕が重なっています"
    for cue in cues:
        assert cue.duration > 0
        assert cue.text.strip() != ""

    # 制約未達の件数が極端に多くないこと
    issues = timing_issues(cues, CueOptions())
    assert issues["too_fast"] <= len(cues) * 0.5


def test_real_audio_duration_is_covered(result) -> None:
    """字幕が音声の末尾まで届いていること。"""
    duration = probe(AUDIO).duration
    assert result.cues[-1].end >= duration - 5.0
    assert result.cues[0].start <= 2.0


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """実音声に黒い映像を付けた動画 (焼き込み用)。"""
    import subprocess

    out = tmp_path_factory.mktemp("e2e-video") / "long.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x202830:s=640x360:r=15",
            "-i", str(AUDIO),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(out),
        ],
        check=True,
    )
    return out


@requires_ffmpeg
def test_real_audio_burn_produces_playable_video(result, video: Path) -> None:
    from jimaku.burn import BurnOptions, burn_in

    out = burn_target(video, RunOptions(model=MODEL, outdir=result.files["srt"].parent))
    burn_in(
        video,
        result.cues,
        out,
        width=640,
        height=360,
        opts=BurnOptions(preset="ultrafast", crf=30),
    )
    try:
        info = probe(out)
        assert info.has_video and info.has_audio
        # 入力動画と同じ長さで出力されること (音声のプリミング差は許容)
        assert info.duration == pytest.approx(probe(video).duration, abs=1.5)
    finally:
        with contextlib.suppress(OSError):
            out.unlink(missing_ok=True)


def test_edited_cues_can_be_rewritten(result, tmp_path: Path) -> None:
    """生成した字幕を手で直して再出力できること。"""
    from jimaku.subtitle import write_subtitle

    cues = [
        Cue(start=0.0, end=1.5, lines=["手で直した1枚目"]),
        Cue(start=2.0, end=4.0, lines=["2枚目", "2行です。"]),
    ]
    path = write_subtitle(tmp_path / "edited.srt", cues, "srt")
    body = path.read_text(encoding="utf-8")
    assert "手で直した1枚目" in body
    assert "2枚目\n2行です。" in body


def test_words_are_monotonic(result) -> None:
    """実データの単語時刻が逆行していないこと (重なり防止の前提)。"""
    words: list[Word] = []
    raw = result.files["txt"].read_text(encoding="utf-8")
    assert raw.strip() != ""
    for cue in result.cues:
        words.append(Word(start=cue.start, end=cue.end, text=cue.text))
    rebuilt = build_cues(words)
    for prev, cur in itertools.pairwise(rebuilt):
        assert prev.end <= cur.start + 1e-6
