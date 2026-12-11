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
    #: 焼き込みの制限時間 (秒)。None なら制限なし。
    #: ハングした ffmpeg がワーカーを占有し続けるのを防ぐために使う。
    timeout: float | None = None


# フォントの検出・選択は jimaku.fonts に集約。ここでは名前を再輸出して
# 既存の import 経路 (jimaku.burn.resolve_font など) を保つ。
from .fonts import (  # noqa: F401
    GENERIC_FALLBACK,
    WINDOWS_FONT_DIR,
    fontconfig_families,
    has_japanese_font,
    installed_fonts,
    resolve_font,
)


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
            try:
                return subprocess.run(
                    build_cmd(copy_audio, use_fontsdir),
                    cwd=str(tmpdir),
                    capture_output=True,
                    check=False,
                    text=True,
                    timeout=opts.timeout,
                )
            except subprocess.TimeoutExpired as exc:
                # 打ち切り時も中途半端な出力を残さない
                with contextlib.suppress(OSError):
                    out.unlink(missing_ok=True)
                raise RuntimeError(
                    f"字幕の焼き込みがタイムアウトしました ({opts.timeout} 秒)"
                ) from exc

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
    timeout: float | None = None,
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
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tmpdir),
                capture_output=True,
                check=False,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            with contextlib.suppress(OSError):
                out.unlink(missing_ok=True)
            raise RuntimeError(f"字幕トラックの埋め込みがタイムアウトしました ({timeout} 秒)") from exc
        if proc.returncode != 0:
            tail = (proc.stderr or "").strip().splitlines()[-12:]
            with contextlib.suppress(OSError):
                out.unlink(missing_ok=True)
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

