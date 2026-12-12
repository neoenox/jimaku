"""ジョブのユースケース。

ルートはここを1回呼ぶだけにし, 状態判定・上限・後始末はここで完結させる。
``JobStore`` や ffmpeg には直接触らせない。
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from ..config import SUBTITLE_FORMATS, Settings
from ..cue import CueOptions
from ..errors import Conflict, NotFound, QueueFullError
from ..jobs import DONE, RUNNING, Job, JobActive, JobStore, QueueFull
from ..pipeline import RunOptions
from ..subtitle import style_from_preset
from .media_service import MediaService
from .style_service import StyleService
from .subtitle_service import SubtitleService


@dataclass
class CreateJobRequest:
    """アップロード時のフォーム値。"""

    model: str
    language: str | None = None
    max_line_width: float = 16.0
    max_lines: int = 2
    max_cps: float = 14.0
    min_duration: float = 1.0
    tail: float = 0.2
    lead_in: float = 0.0
    style: str = "standard"
    style_json: str = ""
    burn_video: bool = False
    formats: str = "srt,vtt,txt"

    def formats_list(self) -> list[str]:
        picked = [
            f.strip().lower().lstrip(".")
            for f in self.formats.split(",")
            if f.strip().lower().lstrip(".") in SUBTITLE_FORMATS
        ] or ["srt"]
        if "ass" not in picked:
            picked.append("ass")
        return picked

    def cue_options(self) -> CueOptions:
        return CueOptions(
            max_line_width=self.max_line_width,
            max_lines=self.max_lines,
            max_cps=self.max_cps,
            min_duration=self.min_duration,
            tail=self.tail,
            lead_in=self.lead_in,
        ).normalized()


class JobService:
    def __init__(
        self,
        store: JobStore,
        settings: Settings,
        media: MediaService,
        subtitles: SubtitleService,
        styles: StyleService,
    ) -> None:
        self.store = store
        self.settings = settings
        self.media = media
        self.subtitles = subtitles
        self.styles = styles

    # -- 読み取り ------------------------------------------------------

    def list_jobs(self) -> list[Job]:
        return self.store.list()

    def queue_size(self) -> int:
        return self.store.queue_size()

    def get(self, job_id: str) -> Job:
        job = self.store.get(job_id)
        if job is None:
            raise NotFound("ジョブが見つかりません")
        return job

    # -- 作成 ----------------------------------------------------------

    async def create(
        self, filename: str, chunks: AsyncIterator[bytes], req: CreateJobRequest
    ) -> Job:
        # アップロード中の件数を制限する (受信中の巨大ファイルで容量を食い潰さない)
        try:
            self.store.reserve_upload()
        except QueueFull as exc:
            raise QueueFullError(str(exc)) from exc
        try:
            return await self._create_reserved(filename, chunks, req)
        finally:
            self.store.release_upload()

    async def _create_reserved(
        self, filename: str, chunks: AsyncIterator[bytes], req: CreateJobRequest
    ) -> Job:
        if self.store.queue_size() >= self.store.max_queue:
            raise QueueFullError("待機中のジョブが上限に達しています")

        safe_name = self.media.validate_upload_name(filename)
        self.media.check_free_space()
        # ファイルを書く前にスタイルを検証する (不正なら孤児ディレクトリを残さない)
        style = self.styles.from_preset(req.style, req.style_json)

        job = self.store.create(filename)
        dest: Path = job.workdir / safe_name
        try:
            await self.media.save_stream(
                chunks, dest, self.settings.max_upload_bytes
            )
        except Exception:
            self.store.drop(job.id)
            raise

        opts = RunOptions(
            model=req.model,
            device=self.settings.device,
            language=None if req.language in ("auto", "") else req.language,
            cue=req.cue_options(),
            formats=req.formats_list(),
            burn=req.burn_video,
            style=style,
        )
        try:
            self.store.submit(job, opts, dest)
        except QueueFull as exc:
            self.store.drop(job.id)
            raise QueueFullError(str(exc)) from exc
        return job

    # -- 操作 ----------------------------------------------------------

    def cancel(self, job_id: str) -> tuple[bool, str]:
        job = self.get(job_id)
        cancelled = self.store.cancel(job_id)
        return cancelled, job.status

    def retry(self, job_id: str) -> Job:
        try:
            return self.store.retry(job_id)
        except KeyError as exc:
            raise NotFound("ジョブが見つかりません") from exc
        except (JobActive, QueueFull, RuntimeError) as exc:
            raise Conflict(str(exc)) from exc

    def delete(self, job_id: str) -> str:
        """ジョブを削除する。実行中ならワーカー停止後にファイルを消す。"""
        self.get(job_id)  # 存在確認 (404)
        try:
            self.store.request_delete(job_id)
        except KeyError as exc:
            raise NotFound("ジョブが見つかりません") from exc
        return job_id

    # -- 字幕 / スタイル -----------------------------------------------

    def update_cues(self, job_id: str, raw: object) -> Job:
        job = self.get(job_id)
        if job.status != DONE:
            raise Conflict("完了したジョブだけ編集できます")
        self.subtitles.apply_cues(job, raw)
        job.updated = time.time()
        return job

    def update_style(self, job_id: str, data: dict[str, object]) -> Job:
        job = self.get(job_id)
        if job.status == RUNNING:
            raise Conflict("処理中はスタイルを変更できません")
        if job.options is None:
            raise Conflict("ジョブが初期化されていません")

        base = job.style() or style_from_preset("standard")
        style = self.styles.apply(base, data)
        job.options.style = style
        self.subtitles.write_style_sidecar(job, style)
        self.subtitles.mark_hardsub_stale(job)
        job.updated = time.time()
        return job

    def reburn(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.options is None or job.source is None or not job.cues:
            raise Conflict("先に認識を実行してください")
        if job.status == RUNNING:
            raise Conflict("処理中です")
        try:
            self.store.submit(job, job.options, job.source, mode="burn")
        except JobActive as exc:
            raise Conflict(str(exc)) from exc
        except QueueFull as exc:
            raise QueueFullError(str(exc)) from exc
        return job

    # -- 配信 ----------------------------------------------------------

    def file_for(self, job_id: str, key: str) -> Path:
        job = self.get(job_id)
        if job.status != DONE:
            raise Conflict("まだ完了していません")
        return self.media.resolve(job, key)
