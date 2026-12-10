"""動画 → 字幕 のパイプライン全体。"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .asr import DEFAULT_MODEL, TranscribeOptions, Transcriber
from .audio import AUDIO_SUFFIXES, MediaInfo, decode_audio, probe
from .burn import BurnOptions, burn_in, embed_softsub
from .cue import Cue, CueOptions, Word, build_cues
from .subtitle import SubtitleStyle, reading_speed, total_chars, write_subtitle

logger = logging.getLogger(__name__)

ProgressCB = Callable[[float, str], None]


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


@dataclass
class RunResult:
    source: Path
    cues: list[Cue]
    files: dict[str, Path] = field(default_factory=dict)
    media: MediaInfo | None = None
    words: int = 0
    elapsed: float = 0.0
    language: str | None = None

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
    base_dir = opts.outdir if opts.outdir else video.parent
    stem = video.stem + (opts.suffix or "")
    return base_dir / stem


def _burn_container(video: Path) -> str:
    return ".mkv" if video.suffix.lower() == ".mkv" else ".mp4"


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

    report(0.01, "メディアを解析中")
    media = probe(video)
    if not media.has_audio:
        raise RuntimeError(f"音声トラックがありません: {video.name}")
    if not media.has_video and video.suffix.lower() not in AUDIO_SUFFIXES:
        logger.warning("映像ストリームが見つかりません: %s", video.name)

    report(0.05, "音声を抽出中")
    audio = decode_audio(video)

    transcriber = Transcriber(
        opts.model,
        device=opts.device,
        compute_type=opts.compute_type,
    )
    report(0.10, f"モデル準備中 ({opts.model} / {transcriber.device})")
    transcriber.load()

    def asr_progress(frac: float, msg: str) -> None:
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

    report(0.78, "字幕を組み立て中")
    cues = build_cues(words, opts.cue)
    if not cues:
        raise RuntimeError("字幕を生成できませんでした (音声が検出されませんでした)")

    report(0.84, "字幕ファイルを書き出し中")
    base = _out_base(video, opts)
    base.parent.mkdir(parents=True, exist_ok=True)
    width = media.display_width or 1920
    height = media.display_height or 1080

    files: dict[str, Path] = {}
    for fmt in opts.formats:
        ext = fmt.lower().lstrip(".")
        path = base.with_name(f"{base.name}.{ext}")
        write_subtitle(
            path, cues, ext, width=width, height=height, style=opts.style
        )
        files[ext] = path

    if opts.burn:
        report(0.88, "字幕を焼き込み中")
        out = base.with_name(f"{base.name}{opts.burn_suffix}{_burn_container(video)}")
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
    )
