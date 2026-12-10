"""ffmpeg による字幕の焼き込み (ハードサブ) とソフトサブの埋め込み。

Windows のパス (``E:\\...``) は ffmpeg のフィルタ文字列でエスケープが必要に
なるため, 字幕ファイルを一時ディレクトリへ ASCII 名でコピーし, ``cwd`` を
そこにして相対パスで参照する。これでエスケープ事故を根本的に避ける。
"""

from __future__ import annotations

import contextlib
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from .audio import _which
from .cue import Cue
from .subtitle import SubtitleStyle, to_ass, write_subtitle

logger = logging.getLogger(__name__)


@dataclass
class BurnOptions:
    crf: int = 18
    preset: str = "medium"
    audio_bitrate: str = "192k"
    copy_audio: bool = True
    faststart: bool = True
    style: SubtitleStyle | None = None


WINDOWS_FONT_DIR = Path("C:/Windows/Fonts")

# 日本語字幕で使えるフォントの候補 (優先順)
_FONT_CANDIDATES: list[tuple[str, tuple[str, ...]]] = [
    ("Yu Gothic UI", ("YuGothR.ttc", "YuGothM.ttc", "YuGothB.ttc")),
    ("Yu Gothic", ("YuGothR.ttc", "YuGothM.ttc")),
    ("Meiryo UI", ("meiryo.ttc", "meiryoUI.ttc")),
    ("Meiryo", ("meiryo.ttc",)),
    ("BIZ UDPGothic", ("BIZ-UDGothicR.ttf", "BIZ-UDGothicB.ttf")),
    ("Noto Sans JP", ("NotoSansJP-Regular.ttf", "NotoSansCJKjp-Regular.otf")),
    ("MS Gothic", ("msgothic.ttc",)),
]

# fontconfig に任せる場合の最終フォールバック
GENERIC_FALLBACK = "sans-serif"


def installed_fonts() -> dict[str, bool]:
    """既知の日本語フォントが存在するかを返す。"""
    if not WINDOWS_FONT_DIR.is_dir():
        return {}
    names = {p.name.lower() for p in WINDOWS_FONT_DIR.iterdir() if p.is_file()}
    return {
        family: any(f.lower() in names for f in files)
        for family, files in _FONT_CANDIDATES
    }


def resolve_font(requested: str) -> str:
    """要求されたフォントが無ければ, 入っている日本語フォントへ差し替える。

    Windows 以外 (Docker 等) では ``C:/Windows/Fonts`` が無いので,
    libass/fontconfig に任せて要求名をそのまま返す。
    """
    found = installed_fonts()
    if not found:
        return requested
    if found.get(requested):
        return requested
    for family, ok in found.items():
        if ok:
            logger.warning(
                "フォント %r が見つからないため %r で描画します", requested, family
            )
            return family
    logger.warning("日本語フォントが見つかりません。libass の既定フォントを使います")
    return GENERIC_FALLBACK


def _run(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(cmd, capture_output=True, check=False, cwd=str(cwd) if cwd else None)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-12:]
        raise RuntimeError("ffmpeg が失敗しました:\n" + "\n".join(tail))
    return proc


def burn_in(
    video: Path,
    cues: list[Cue],
    out: Path,
    *,
    width: int,
    height: int,
    opts: BurnOptions | None = None,
    progress_cb=None,
) -> Path:
    """ASS を生成して動画に焼き込む。"""
    opts = opts or BurnOptions()
    ffmpeg = _which("ffmpeg")
    base_style = opts.style or SubtitleStyle()
    # 環境に無いフォントを指定されても描画できるようにする
    style = replace(base_style, font=resolve_font(base_style.font))

    out.parent.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="jimaku-burn-"))
    try:
        ass_path = tmpdir / "sub.ass"
        ass_path.write_text(
            to_ass(cues, width=width, height=height, style=style),
            encoding="utf-8",
            newline="\n",
        )

        def build_vf(use_fontsdir: bool) -> str:
            vf = "subtitles=sub.ass"
            if use_fontsdir and WINDOWS_FONT_DIR.is_dir():
                vf += ":fontsdir=/Windows/Fonts"
            return vf

        def build_cmd(copy_audio: bool, use_fontsdir: bool = True) -> list[str]:
            c = [
                ffmpeg,
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-i",
                str(video.resolve()),
                "-vf",
                build_vf(use_fontsdir),
                "-c:v",
                "libx264",
                "-preset",
                opts.preset,
                "-crf",
                str(opts.crf),
                "-pix_fmt",
                "yuv420p",
            ]
            if copy_audio:
                c += ["-c:a", "copy"]
            else:
                c += ["-c:a", "aac", "-b:a", opts.audio_bitrate]
            if opts.faststart:
                c += ["-movflags", "+faststart"]
            c += ["-stats_period", "1", str(out.resolve())]
            return c

        def run(copy_audio: bool, use_fontsdir: bool = True) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                build_cmd(copy_audio, use_fontsdir),
                cwd=str(tmpdir),
                capture_output=True,
                check=False,
                text=True,
            )

        proc = run(opts.copy_audio)
        if proc.returncode != 0 and opts.copy_audio:
            # 音声をコピーできないコンテナ (mp4 に合わないコーデックなど) は再エンコード
            logger.info("音声のコピーに失敗したため AAC で再エンコードします")
            proc = run(False)
        if proc.returncode != 0:
            # fontconfig 経由のフォント解決で失敗することがあるので,
            # fontsdir を外して一度だけやり直す
            logger.info("fontsdir 指定で失敗したため, 指定なしで再試行します")
            proc = run(opts.copy_audio, use_fontsdir=False)
        if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
            tail = (proc.stderr or "").strip().splitlines()[-12:]
            # 中途半端な出力を残さない
            with contextlib.suppress(OSError):
                out.unlink(missing_ok=True)
            raise RuntimeError("字幕の焼き込みに失敗しました:\n" + "\n".join(tail))
        return out
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def embed_softsub(
    video: Path,
    cues: list[Cue],
    out: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    style: SubtitleStyle | None = None,
    language: str = "jpn",
) -> Path:
    """字幕をトラックとして埋め込む (再エンコードなし)。"""
    ffmpeg = _which("ffmpeg")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="jimaku-soft-"))
    try:
        sub_path = tmpdir / "sub.ass"
        sub_path.write_text(
            to_ass(cues, width=width, height=height, style=style or SubtitleStyle()),
            encoding="utf-8",
            newline="\n",
        )
        ext = out.suffix.lower()
        codec = "mov_text" if ext in (".mp4", ".m4v", ".mov") else "ass"
        cmd = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(video.resolve()),
            "-i",
            "sub.ass",
            "-map",
            "0",
            "-map",
            "1",
            "-c",
            "copy",
            "-c:s",
            codec,
            "-metadata:s:s:0",
            f"language={language}",
            "-metadata:s:s:0",
            "title=日本語",
            str(out.resolve()),
        ]
        proc = subprocess.run(
            cmd, cwd=str(tmpdir), capture_output=True, check=False, text=True
        )
        if proc.returncode != 0:
            tail = (proc.stderr or "").strip().splitlines()[-12:]
            raise RuntimeError("字幕トラックの埋め込みに失敗しました:\n" + "\n".join(tail))
        return out
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def write_ass_sidecar(
    out: Path,
    cues: list[Cue],
    *,
    width: int,
    height: int,
    style: SubtitleStyle | None = None,
) -> Path:
    return write_subtitle(out, cues, "ass", width=width, height=height, style=style)

