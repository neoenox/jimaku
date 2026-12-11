"""焼き込みとフォント解決のテスト。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from jimaku.audio import probe
from jimaku.burn import (
    GENERIC_FALLBACK,
    WINDOWS_FONT_DIR,
    burn_in,
    embed_softsub,
    installed_fonts,
    resolve_font,
)
from jimaku.cue import Cue

from .conftest import requires_ffmpeg


@pytest.fixture
def fake_fonts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Windows のフォントディレクトリを差し替える。"""
    d = tmp_path / "Fonts"
    d.mkdir()
    (d / "meiryo.ttc").write_bytes(b"\0")
    monkeypatch.setattr("jimaku.fonts.WINDOWS_FONT_DIR", d)
    return d


def test_installed_fonts_detects_known_fonts(fake_fonts: Path) -> None:
    found = installed_fonts()
    assert found["Meiryo"] is True
    assert found["Yu Gothic UI"] is False


def test_resolve_font_keeps_available_font(fake_fonts: Path) -> None:
    assert resolve_font("Meiryo") == "Meiryo"


def test_resolve_font_falls_back_when_missing(fake_fonts: Path) -> None:
    """入っていないフォントは, 入っている日本語フォントへ差し替わる。"""
    got = resolve_font("Yu Gothic UI")
    assert got in {"Meiryo UI", "Meiryo"}
    assert installed_fonts()[got] is True


def test_resolve_font_without_font_dir_keeps_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """フォントの所在が分からない環境では, 要求名を変えず libass に任せる。"""
    monkeypatch.setattr("jimaku.fonts.WINDOWS_FONT_DIR", tmp_path / "nonexistent")
    # fontconfig も無い状況を作る (Linux では Noto が見つかってしまうため)
    monkeypatch.setattr("jimaku.fonts.fontconfig_families", lambda: set())
    assert resolve_font("Yu Gothic UI") == "Yu Gothic UI"


def test_resolve_font_no_japanese_font(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "Fonts"
    empty.mkdir()
    monkeypatch.setattr("jimaku.fonts.WINDOWS_FONT_DIR", empty)
    assert resolve_font("Yu Gothic UI") == GENERIC_FALLBACK


@requires_ffmpeg
def test_burn_failure_leaves_no_output(tmp_path: Path) -> None:
    """ffmpeg が失敗したとき, 中途半端な出力を残さない。"""
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    out = tmp_path / "out.mp4"

    with pytest.raises(RuntimeError):
        burn_in(
            broken,
            [Cue(0.0, 1.0, ["テスト"])],
            out,
            width=320,
            height=240,
        )
    assert not out.exists()


@requires_ffmpeg
def test_burn_produces_video(tmp_path: Path, sample_mp4: Path) -> None:
    out = tmp_path / "out.mp4"
    burn_in(
        sample_mp4,
        [Cue(0.0, 1.0, ["テスト"]), Cue(1.0, 2.0, ["2行目", "です。"])],
        out,
        width=640,
        height=360,
    )
    assert out.is_file() and out.stat().st_size > 0
    info = probe(out)
    assert info.has_video
    assert info.duration == pytest.approx(2.0, abs=0.3)


@requires_ffmpeg
def test_embed_softsub_adds_track(tmp_path: Path, sample_mp4: Path) -> None:
    out = tmp_path / "soft.mp4"
    embed_softsub(sample_mp4, [Cue(0.0, 1.0, ["テスト"])], out)
    assert out.is_file()
    probe_out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name",
            "-of",
            "csv=p=0",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "subtitle" in probe_out


def test_windows_font_dir_is_a_path() -> None:
    assert isinstance(WINDOWS_FONT_DIR, Path)


# --- fontconfig (Linux) の解決 -------------------------------------------


def test_fontconfig_families_without_fc_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jimaku.fonts as fonts_mod

    monkeypatch.setattr(fonts_mod.shutil, "which", lambda name: None)
    # lru_cache されているので, パッチ後に消してから呼ぶ
    fonts_mod.fontconfig_families.cache_clear()
    try:
        assert fonts_mod.fontconfig_families() == set()
    finally:
        fonts_mod.fontconfig_families.cache_clear()


def test_resolve_font_uses_fontconfig(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jimaku.fonts as fonts_mod

    monkeypatch.setattr(fonts_mod, "WINDOWS_FONT_DIR", tmp_path / "none")
    monkeypatch.setattr(
        fonts_mod, "fontconfig_families", lambda: {"DejaVu Sans", "Noto Sans CJK JP"}
    )
    assert fonts_mod.resolve_font("Yu Gothic UI") == "Noto Sans CJK JP"


def test_resolve_font_keeps_available_fontconfig_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jimaku.fonts as fonts_mod

    monkeypatch.setattr(fonts_mod, "WINDOWS_FONT_DIR", tmp_path / "none")
    monkeypatch.setattr(
        fonts_mod, "fontconfig_families", lambda: {"BIZ UDPGothic", "Noto Sans CJK JP"}
    )
    assert fonts_mod.resolve_font("BIZ UDPGothic") == "BIZ UDPGothic"


def test_has_japanese_font_is_false_with_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jimaku.fonts as fonts_mod

    monkeypatch.setattr(fonts_mod, "WINDOWS_FONT_DIR", tmp_path / "none")
    monkeypatch.setattr(fonts_mod, "fontconfig_families", lambda: set())
    assert fonts_mod.has_japanese_font() is False
