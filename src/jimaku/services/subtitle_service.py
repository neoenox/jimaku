"""字幕の検証と書き直し。

キューの妥当性検査 (時刻・行数・文字数) と, 字幕ファイルの再生成を
ここに集約する。ジョブの状態判定は :mod:`.job_service` の責務。
"""

from __future__ import annotations

import itertools
from typing import Any

from ..config import SUBTITLE_FORMATS, Settings
from ..cue import Cue
from ..errors import BadRequest
from ..jobs import Job
from ..subtitle import SubtitleStyle, write_subtitle

MAX_LINES_PER_CUE = 3
MAX_LINE_CHARS = 200


class SubtitleService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    # -- 検証 ----------------------------------------------------------

    @staticmethod
    def parse_cues(raw: Any) -> list[Cue]:
        """PATCH された字幕を検証して ``Cue`` にする。"""
        if not isinstance(raw, list) or not raw:
            raise BadRequest("cues が不正です")

        cues: list[Cue] = []
        for i, item in enumerate(raw):
            try:
                start = float(item["start"])
                end = float(item["end"])
                lines = [str(x) for x in item["lines"]]
            except (KeyError, TypeError, ValueError) as exc:
                raise BadRequest(f"{i + 1}番目の字幕が不正です") from exc
            if start < 0 or end <= start:
                raise BadRequest(f"{i + 1}番目の時刻が不正です")
            if not lines or len(lines) > MAX_LINES_PER_CUE:
                raise BadRequest(f"{i + 1}番目の行数が不正です")
            lines = [ln.strip() for ln in lines]
            if not any(lines) or max(len(ln) for ln in lines) > MAX_LINE_CHARS:
                raise BadRequest(f"{i + 1}番目のテキストが不正です")
            cues.append(Cue(start=start, end=end, lines=[ln for ln in lines if ln]))

        cues.sort(key=lambda c: c.start)
        # 重複した字幕は SRT/ASS として不正なので受け付けない
        for prev, cur in itertools.pairwise(cues):
            if prev.end > cur.start + 1e-6:
                raise BadRequest(
                    f"字幕が重なっています ({prev.start:.2f}-{prev.end:.2f} と "
                    f"{cur.start:.2f}-{cur.end:.2f})"
                )
        return cues

    # -- 反映 ----------------------------------------------------------

    @staticmethod
    def dimensions(job: Job) -> tuple[int, int]:
        return (
            int(job.stats.get("width") or 0) or 1920,
            int(job.stats.get("height") or 0) or 1080,
        )

    def rewrite(self, job: Job, cues: list[Cue]) -> None:
        """存在する字幕ファイルをすべて書き直す。"""
        width, height = self.dimensions(job)
        style = job.options.style if job.options else None
        for key, path in job.paths.items():
            if key not in SUBTITLE_FORMATS:
                continue
            write_subtitle(
                path, cues, key, width=width, height=height, style=style
            )

    def store_on_job(self, job: Job, cues: list[Cue]) -> None:
        """``Job`` の中身を字幕に合わせて更新する。"""
        job.cues = [
            {"start": round(c.start, 3), "end": round(c.end, 3), "lines": c.lines}
            for c in cues
        ]
        job.stats["cues"] = len(cues)
        job.stats["chars"] = sum(len(c.text) for c in cues)

    def mark_hardsub_stale(self, job: Job) -> None:
        if "hardsub" in job.paths:
            job.stats["hardsub_stale"] = True

    def apply_cues(self, job: Job, raw: Any) -> None:
        """字幕テキスト・時刻を検証して反映し, ファイルを書き直す。"""
        cues = self.parse_cues(raw)
        self.rewrite(job, cues)
        self.store_on_job(job, cues)
        self.mark_hardsub_stale(job)

    def write_style_sidecar(self, job: Job, style: SubtitleStyle) -> None:
        """ASS があれば即座に新しいスタイルで書き直す。"""
        path = job.paths.get("ass")
        if path is None:
            return
        cues = [
            Cue(start=float(c["start"]), end=float(c["end"]), lines=list(c["lines"]))
            for c in job.cues
        ]
        width, height = self.dimensions(job)
        write_subtitle(path, cues, "ass", width=width, height=height, style=style)
