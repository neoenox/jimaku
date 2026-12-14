"""ジョブのキューと保管。

GPU を使う処理は1本ずつ。件数・保持期間に上限を設け, 古いジョブは
メタデータと生成物ごと削除する。実行そのものは :class:`.runner.JobRunner`
に任せ, ここは状態遷移と排他に集中する。
"""

from __future__ import annotations

import contextlib
import logging
import shutil
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path

from ..pipeline import CancelledError, RunOptions
from .model import (
    CANCELLED,
    DONE,
    ERROR,
    QUEUED,
    RUNNING,
    Job,
    JobActive,
    QueueFull,
)
from .runner import JobRunner

logger = logging.getLogger(__name__)

ProgressCB = Callable[[float, str], None]

DEFAULT_MAX_QUEUE = 8
DEFAULT_KEEP_JOBS = 20
DEFAULT_TTL_HOURS = 24.0
DEFAULT_MAX_UPLOAD_SLOTS = 4


class JobStore:
    def __init__(
        self,
        root: Path,
        *,
        max_queue: int = DEFAULT_MAX_QUEUE,
        keep_jobs: int = DEFAULT_KEEP_JOBS,
        ttl_seconds: float = DEFAULT_TTL_HOURS * 3600,
        max_upload_slots: int = DEFAULT_MAX_UPLOAD_SLOTS,
        runner: JobRunner | None = None,
    ) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_queue = max_queue
        self.keep_jobs = keep_jobs
        self.ttl_seconds = ttl_seconds
        self.max_upload_slots = max(1, int(max_upload_slots))
        self.runner = runner or JobRunner()
        self._uploads = 0
        self._jobs: dict[str, Job] = {}
        self._order: deque[str] = deque()
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._queue: deque[tuple[str, RunOptions, Path, str]] = deque()
        self._wake = threading.Event()
        self._cleanup_orphans()

    # -- 後始末 --------------------------------------------------------

    def _cleanup_orphans(self) -> None:
        """前回起動時の残骸 (どのジョブにも属さないディレクトリ) を消す。"""
        now = time.time()
        for path in self.root.iterdir():
            if not path.is_dir() or path.name in self._jobs:
                continue
            try:
                age = now - path.stat().st_mtime
                if age > self.ttl_seconds:
                    shutil.rmtree(path)
                    logger.info("古い作業ディレクトリを削除しました: %s", path.name)
            except OSError:
                logger.debug("残骸を削除できませんでした: %s", path)

    def remove_dir(self, path: Path) -> bool:
        """作業ディレクトリを消す。消せたら True。"""
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            logger.warning("作業ディレクトリを削除できませんでした: %s", path)
            return False

    def purge(self, job: Job) -> bool:
        """ファイルを消してから登録を外す。

        先に登録を外すと, 削除に失敗したときジョブの状態を失ってしまう。
        消せなかった場合は登録を残し, TTL の掃除で再試行させる。
        """
        if not self.remove_dir(job.workdir):
            job.error = job.error or "作業ディレクトリを削除できませんでした"
            job.message = "削除に失敗しました"
            job.delete_requested = False
            job.updated = time.time()
            return False
        with self._lock:
            self._jobs.pop(job.id, None)
            with contextlib.suppress(ValueError):
                self._order.remove(job.id)
        return True

    def prune(self) -> None:
        """完了済みジョブを件数と経過時間で間引く。実行中は絶対に消さない。"""
        now = time.time()
        with self._lock:
            finished = [self._jobs[i] for i in self._order if i in self._jobs]
            finished = [j for j in finished if j.finished]
            # 古い順 (= _order の先頭側) から落とす
            expired = [j for j in finished if now - j.updated > self.ttl_seconds]
            excess = finished[: max(0, len(finished) - self.keep_jobs)]
            victims = {j.id: j for j in [*expired, *excess]}
        for job in victims.values():
            # ファイルを消せてから登録を外す (消せないのに情報を失わない)
            if self.purge(job):
                logger.info("古いジョブを削除しました: %s (%s)", job.id, job.filename)

    # -- 投入 ----------------------------------------------------------

    def queue_size(self) -> int:
        with self._lock:
            return len(self._queue)

    def reserve_upload(self) -> None:
        """同時アップロードの枠を取る。取れなければ QueueFull。"""
        with self._lock:
            if self._uploads >= self.max_upload_slots:
                raise QueueFull(
                    f"同時アップロードが上限 ({self.max_upload_slots}) に達しています"
                )
            self._uploads += 1

    def release_upload(self) -> None:
        with self._lock:
            self._uploads = max(0, self._uploads - 1)

    def create(self, filename: str) -> Job:
        job_id = uuid.uuid4().hex[:12]
        workdir = self.root / job_id
        workdir.mkdir(parents=True, exist_ok=True)
        job = Job(id=job_id, filename=filename, workdir=workdir)
        with self._lock:
            self._jobs[job_id] = job
            self._order.append(job_id)
        return job

    def get(self, job_id: str) -> Job | None:
        job = self._jobs.get(job_id)
        if job is None or job.delete_requested:
            return None  # 削除要求済みは API から見せない
        return job

    def drop(self, job_id: str, *, remove_files: bool = True) -> None:
        """ジョブを登録から外す。既定で作業ディレクトリも削除する。"""
        with self._lock:
            job = self._jobs.pop(job_id, None)
            if job is not None:
                with contextlib.suppress(ValueError):
                    self._order.remove(job_id)
        if job is not None and remove_files:
            self.remove_dir(job.workdir)

    def list(self) -> list[Job]:
        with self._lock:
            return [
                self._jobs[i]
                for i in reversed(self._order)
                if i in self._jobs and not self._jobs[i].delete_requested
            ]

    def _check_enqueue_locked(self, job: Job) -> None:
        """投入してよいか (ロック内で呼ぶ)。"""
        # 同じジョブを二重に走らせない (状態確認と投入を同じロック内で行う)
        if job.status == RUNNING or any(item[0] == job.id for item in self._queue):
            raise JobActive("このジョブは既に実行中または待機中です")
        if len(self._queue) >= self.max_queue:
            raise QueueFull(
                f"待機中のジョブが上限 ({self.max_queue}) に達しています"
            )

    def _enqueue_locked(
        self, job: Job, opts: RunOptions, source: Path, mode: str
    ) -> None:
        """キューへ入れる (ロック内で呼ぶ。容量は確認済みの前提)。"""
        job.status = QUEUED
        job.message = "順番待ち"
        job.error = None
        job.created = job.updated = time.time()
        job.options = opts
        job.source = source
        job.mode = mode
        job.cancel = threading.Event()
        opts.cancel_event = job.cancel
        self._queue.append((job.id, opts, source, mode))

    def submit(
        self, job: Job, opts: RunOptions, source: Path, mode: str = "full"
    ) -> None:
        with self._lock:
            self._check_enqueue_locked(job)
            self._enqueue_locked(job, opts, source, mode)
        self._ensure_worker()
        self._wake.set()

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None or job.finished:
            return False
        job.cancel.set()
        with self._lock:
            for i, (qid, _, _, _) in enumerate(self._queue):
                if qid == job_id:
                    del self._queue[i]
                    job.status = CANCELLED
                    job.message = "中止しました"
                    job.updated = time.time()
                    return True
        job.message = "中断中…"
        return True

    def request_delete(self, job_id: str) -> str:
        """削除要求。実行中ならワーカーが止まってから消す。

        Returns:
            ``"deferred"`` (実行中で後片付けを待つ) / ``"now"`` (即削除した)
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.delete_requested:
                raise KeyError(job_id)
            if job.status == RUNNING:
                # ワーカーが同じディレクトリへ書いている最中に消してはいけない
                job.cancel.set()
                job.delete_requested = True
                job.message = "中断して削除します"
                job.updated = time.time()
                return "deferred"
            # 待機中ならキューから外す (取り出し済みなら RUNNING なのでここへ来ない)
            for i, (qid, _, _, _) in enumerate(self._queue):
                if qid == job_id:
                    del self._queue[i]
                    break
            job.status = CANCELLED
            job.updated = time.time()
        self.purge(job)
        return "now"

    def _clear_artifacts(self, job: Job) -> None:
        """再実行のために前回の生成物を消す (元ファイルは残す)。"""
        if job.mode == "burn":
            # 焼き直しのやり直し: 字幕と寸法は残したまま, 動画だけ作り直す
            stale = job.paths.pop("hardsub", None)
            if stale is not None:
                with contextlib.suppress(OSError):
                    stale.unlink(missing_ok=True)
            job.stats.pop("hardsub_stale", None)
            job.files = job.file_urls()
            return
        # 生成物だけ消して作り直す (アップロード済みの元ファイルは残す)
        for key, path in job.paths.items():
            if key == "source":
                continue
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        job.paths = {}
        job.files = {}
        job.cues = []
        job.stats = {}

    def retry(self, job_id: str) -> Job:
        """完了したジョブを再実行する。

        容量と状態を**ロック内で確定してから**生成物を消す。先に消してから
        submit すると, キュー満杯で拒否されたときに成果物だけ失われる。
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.delete_requested:
                raise KeyError(job_id)
            if job.options is None or job.source is None or not job.source.is_file():
                raise RuntimeError("元のファイルが残っていないため再実行できません")
            self._check_enqueue_locked(job)
            # ここから先は失敗しない (枠を確保済み)
            self._clear_artifacts(job)
            self._enqueue_locked(job, job.options, job.source, job.mode)
        self._ensure_worker()
        self._wake.set()
        return job

    # -- 実行 ----------------------------------------------------------

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker and self._worker.is_alive():
                return
            self._worker = threading.Thread(
                target=self._loop, name="jimaku-worker", daemon=True
            )
            self._worker.start()

    def _claim(self) -> tuple[tuple[str, RunOptions, Path, str] | None, bool]:
        """キューから1件取り出し, 同じロック内で RUNNING にする。

        取り出しと状態遷移を分けると, その隙間の削除要求が
        「まだ待機中」と誤判定してファイルを消してしまう。

        Returns:
            (取り出した項目 or None, 捨てたか)
        """
        with self._lock:
            if not self._queue:
                return None, False
            candidate = self._queue.popleft()
            job = self._jobs.get(candidate[0])
            if job is None or job.delete_requested:
                return None, True
            job.status = RUNNING
            job.message = "開始"
            job.updated = time.time()
            return candidate, False

    def _loop(self) -> None:
        while True:
            item, skipped = self._claim()
            if item is None:
                if skipped:
                    continue
                self._wake.wait(timeout=1.0)
                self._wake.clear()
                continue
            job_id, opts, source, mode = item
            job = self._jobs.get(job_id)
            if job is None:
                continue
            self._run(job, opts, source, mode)

    def _run(self, job: Job, opts: RunOptions, source: Path, mode: str = "full") -> None:
        """状態遷移と例外の隔離。実際の処理は runner に任せる。"""
        job.status = RUNNING
        job.message = "開始"
        job.updated = time.time()

        def progress(frac: float, msg: str) -> None:
            job.progress = max(0.0, min(1.0, frac))
            job.message = msg
            job.updated = time.time()

        try:
            self.runner.run(job, opts, source, mode, progress)
        except CancelledError:
            job.status = CANCELLED
            job.message = "中止しました"
            job.updated = time.time()
        except Exception as exc:  # ジョブ単位で失敗を隔離する
            logger.exception("ジョブ %s が失敗しました", job.id)
            job.status = ERROR
            job.error = str(exc)
            job.message = "失敗"
            job.updated = time.time()
        else:
            job.updated = time.time()
        finally:
            # 削除要求されていたら, ワーカーが止まってからファイルを消す
            if job.delete_requested:
                self.purge(job)
            self.prune()


__all__ = ["DONE", "JobActive", "JobStore", "QueueFull"]
