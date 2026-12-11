"""動画 → 字幕 のパイプライン全体。"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .asr import DEFAULT_MODEL, TranscribeOptions, Transcriber
from .audio import AUDIO_SUFFIXES, MediaInfo, decode_audio, probe
from .burn import BurnOptions, burn_in, embed_softsub
from .cue import Cue, CueOptions, Word, build_cues, timing_issues
from .subtitle import (
    StyleLayout,
    SubtitleStyle,
    reading_speed,
    total_chars,
    write_subtitle,
)

logger = logging.getLogger(__name__)

ProgressCB = Callable[[float, str], None]


class CancelledError(RuntimeError):
    """利用者が処理を中断したことを表す。"""


def _check_cancel(opts: RunOptions) -> None:
    event = opts.cancel_event
    if event is not None and event.is_set():
        raise CancelledError("処理を中断しました")


@dataclass
class RunOptions:
    model: str = DEFAULT_MODEL
    device: str = "auto"
    compute_type: str | None = None
    language: str | None = "ja"
    task: str = "transcribe"
    vad: bool = True
    initial_prompt: str | None = None

    cue: CueOptions = field(default_factory=CueOptions)
    formats: list[str] = field(default_factory=lambda: ["srt", "vtt", "txt"])

    burn: bool = False
    softsub: bool = False
    style: SubtitleStyle | None = None
    crf: int = 18
    preset: str = "medium"

    outdir: Path | None = None
    suffix: str = ""
    burn_suffix: str = ".hardsub"
    overwrite: bool = True
    dump_json: bool = False
    cancel_event: threading.Event | None = None


@dataclass
class RunResult:
    source: Path
    cues: list[Cue]
    files: dict[str, Path] = field(default_factory=dict)
    media: MediaInfo | None = None
    words: int = 0
    elapsed: float = 0.0
    language: str | None = None
    issues: dict[str, int] = field(default_factory=dict)
    style: SubtitleStyle | None = None
    width: int = 0
    height: int = 0

    def layout(self) -> StyleLayout | None:
        """焼き込み・プレビュー共通の描画値。"""
        if self.style is None or not self.width or not self.height:
            return None
        return self.style.layout(self.width, self.height)

    @property
    def cue_count(self) -> int:
        return len(self.cues)

    @property
    def chars(self) -> int:
        return total_chars(self.cues)

    @property
    def cps(self) -> float:
        return reading_speed(self.cues)


def _out_base(video: Path, opts: RunOptions) -> Path:
    base_dir = (opts.outdir if opts.outdir else video.parent).resolve()
    stem = Path(video.stem + (opts.suffix or "")).name
    base = (base_dir / stem).resolve()
    # 出力が出力先ディレクトリの外へ出ないことを保証する
    if base_dir != base.parent and base_dir not in base.parents:
        raise RuntimeError(f"出力先が不正です: {base}")
    return base


def _burn_container(video: Path) -> str:
    return ".mkv" if video.suffix.lower() == ".mkv" else ".mp4"


def burn_target(video: Path, opts: RunOptions | None = None) -> Path:
    """焼き込み動画の出力パス。"""
    opts = opts or RunOptions()
    base = _out_base(video, opts)
    return base.with_name(f"{base.name}{opts.burn_suffix}{_burn_container(video)}")


def run_video(
    video: Path,
    opts: RunOptions | None = None,
    *,
    progress: ProgressCB | None = None,
) -> RunResult:
    """1本の動画を処理する。"""
    opts = opts or RunOptions()
    video = Path(video)
    if not video.exists():
        raise FileNotFoundError(f"ファイルが見つかりません: {video}")

    started = time.perf_counter()
    report = progress or (lambda *_: None)

    _check_cancel(opts)
    report(0.01, "メディアを解析中")
    media = probe(video)
    if not media.has_audio:
        raise RuntimeError(f"音声トラックがありません: {video.name}")
    if not media.has_video and video.suffix.lower() not in AUDIO_SUFFIXES:
        logger.warning("映像ストリームが見つかりません: %s", video.name)

    _check_cancel(opts)
    report(0.05, "音声を抽出中")
    audio = decode_audio(video, duration=media.duration or None)

    transcriber = Transcriber(
        opts.model,
        device=opts.device,
        compute_type=opts.compute_type,
    )
    report(0.10, f"モデル準備中 ({opts.model} / {transcriber.device})")
    transcriber.load()

    def asr_progress(frac: float, msg: str) -> None:
        # セグメント単位で中断要求を見る
        _check_cancel(opts)
        report(0.10 + 0.65 * frac, msg)

    words: list[Word] = transcriber.transcribe(
        audio,
        TranscribeOptions(
            language=opts.language,
            task=opts.task,
            vad=opts.vad,
            initial_prompt=opts.initial_prompt,
        ),
        duration=media.duration or (len(audio) / 16000.0),
        progress=asr_progress,
    )

    _check_cancel(opts)
    report(0.78, "字幕を組み立て中")
    cues = build_cues(words, opts.cue)
    if not cues:
        raise RuntimeError("字幕を生成できませんでした (音声が検出されませんでした)")

    _check_cancel(opts)
    report(0.84, "字幕ファイルを書き出し中")
    base = _out_base(video, opts)
    base.parent.mkdir(parents=True, exist_ok=True)
    width = media.display_width or 1920
    height = media.display_height or 1080

    files: dict[str, Path] = {}
    skipped: list[str] = []
    for fmt in opts.formats:
        ext = fmt.lower().lstrip(".")
        path = base.with_name(f"{base.name}.{ext}")
        if path.exists() and not opts.overwrite:
            skipped.append(ext)
            continue
        write_subtitle(
            path, cues, ext, width=width, height=height, style=opts.style
        )
        files[ext] = path
    if skipped:
        logger.warning(
            "既存ファイルを上書きしませんでした (%s)。上書きするには --overwrite を指定してください。",
            ", ".join(skipped),
        )

    if opts.burn:
        _check_cancel(opts)
        report(0.88, "字幕を焼き込み中")
        out = burn_target(video, opts)
        burn_in(
            video,
            cues,
            out,
            width=width,
            height=height,
            opts=BurnOptions(crf=opts.crf, preset=opts.preset, style=opts.style),
        )
        files["hardsub"] = out

    if opts.softsub:
        _check_cancel(opts)
        report(0.94, "字幕トラックを埋め込み中")
        ext = _burn_container(video)
        out = base.with_name(f"{base.name}.softsub{ext}")
        embed_softsub(video, cues, out, width=width, height=height, style=opts.style)
        files["softsub"] = out

    if opts.dump_json:
        dump = base.with_name(f"{base.name}.jimaku.json")
        dump.write_text(
            json.dumps(
                {
                    "source": str(video),
                    "media": {
                        "duration": media.duration,
                        "width": media.display_width,
                        "height": media.display_height,
                    },
                    "cues": [
                        {
                            "start": round(c.start, 3),
                            "end": round(c.end, 3),
                            "lines": c.lines,
                            "cps": round(c.cps, 2),
                        }
                        for c in cues
                    ],
                    "words": [
                        {
                            "start": round(w.start, 3),
                            "end": round(w.end, 3),
                            "text": w.text,
                        }
                        for w in words
                    ],
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        files["json"] = dump

    issues = timing_issues(cues, opts.cue)
    if issues["too_short"] or issues["too_fast"]:
        logger.warning(
            "制約を満たせない字幕があります: 短すぎ %d 枚 / 速すぎ %d 枚"
            " (結合や分割では解決できませんでした)",
            issues["too_short"],
            issues["too_fast"],
        )

    elapsed = time.perf_counter() - started
    report(1.0, "完了")
    logger.info(
        "%s: %d字幕 / %d文字 / 平均%.1f字毎秒 / %.1fs",
        video.name,
        len(cues),
        total_chars(cues),
        reading_speed(cues),
        elapsed,
    )
    return RunResult(
        source=video,
        cues=cues,
        files=files,
        media=media,
        words=len(words),
        elapsed=elapsed,
        language=opts.language,
        issues=issues,
        style=(opts.style or SubtitleStyle()).normalized(),
        width=width,
        height=height,
    )


def reburn_video(
    source: Path,
    cues: list[Cue],
    *,
    out: Path,
    width: int,
    height: int,
    style: SubtitleStyle | None = None,
    crf: int = 18,
    preset: str = "medium",
    progress: ProgressCB | None = None,
) -> Path:
    """字幕を作り直さずに焼き込みだけやり直す。

    スタイルを変えたときの反映に使う (認識のやり直しはしない)。
    """
    report = progress or (lambda *_: None)
    report(0.2, "字幕を焼き込み中")
    path = burn_in(
        source,
        cues,
        out,
        width=width,
        height=height,
        opts=BurnOptions(crf=crf, preset=preset, style=style),
    )
    report(1.0, "完了")
    return path
