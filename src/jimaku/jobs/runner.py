"""ジョブの実行 (パイプライン / 焼き直し)。

キュー管理 (:mod:`.store`) と「どうやって結果を作るか」を分ける。
ここだけが pipeline (ffmpeg / ASR) に触れる。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from ..cue import Cue
from ..pipeline import RunOptions, burn_target, reburn_video, run_video
from .model import DONE, Job

logger = logging.getLogger(__name__)

ProgressCB = Callable[[float, str], None]


class JobRunner:
    """ジョブを実行して結果を ``Job`` に書き戻す。"""

    def run(
        self,
        job: Job,
        opts: RunOptions,
        source: Path,
        mode: str,
        progress: ProgressCB,
    ) -> None:
        if mode == "burn":
            self.reburn(job, opts, source, progress)
            return
        self.transcribe(job, opts, source, progress)

    # -- 認識から --

    def transcribe(
        self, job: Job, opts: RunOptions, source: Path, progress: ProgressCB
    ) -> None:
        result = run_video(source, opts, progress=progress)

        job.paths = dict(result.files)
        # プレビュー用に元動画も配信できるようにする (トークン認証の内側)
        if source.is_file() and job.workdir.resolve() in source.resolve().parents:
            job.paths["source"] = source
        job.files = job.file_urls()
        job.cues = [
            {"start": round(c.start, 3), "end": round(c.end, 3), "lines": c.lines}
            for c in result.cues
        ]
        job.stats = {
            "cues": result.cue_count,
            "chars": result.chars,
            "cps": round(result.cps, 2),
            "words": result.words,
            "elapsed": round(result.elapsed, 2),
            "duration": round(result.media.duration, 2) if result.media else 0.0,
            "width": result.width or (result.media.display_width if result.media else 0),
            "height": result.height
            or (result.media.display_height if result.media else 0),
            "too_short": result.issues.get("too_short", 0),
            "too_fast": result.issues.get("too_fast", 0),
        }
        job.status = DONE
        job.progress = 1.0
        job.message = "完了"

    # -- 焼き直し --

    def reburn(
        self, job: Job, opts: RunOptions, source: Path, progress: ProgressCB
    ) -> None:
        """認識をやり直さず, 字幕の焼き込みだけを更新する。"""
        width = int(job.stats.get("width") or 0) or 1920
        height = int(job.stats.get("height") or 0) or 1080
        cues = cues_from_job(job)
        if not cues:
            raise RuntimeError("字幕がありません。先に認識を実行してください")

        out = burn_target(source, opts)
        reburn_video(
            source,
            cues,
            out=out,
            width=width,
            height=height,
            style=opts.style,
            crf=opts.crf,
            preset=opts.preset,
            progress=progress,
        )
        job.paths["hardsub"] = out
        job.files = job.file_urls()
        job.stats["hardsub_stale"] = False
        job.status = DONE
        job.progress = 1.0
        job.message = "焼き直し完了"


def cues_from_job(job: Job) -> list[Cue]:
    """``Job.cues`` (JSON 表現) を ``Cue`` に戻す。"""
    return [
        Cue(start=float(c["start"]), end=float(c["end"]), lines=list(c["lines"]))
        for c in job.cues
    ]
