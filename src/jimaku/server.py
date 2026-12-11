"""ローカル Web UI (FastAPI)。

設計方針:

- **既定はループバックのみ**。``--token`` を指定したときだけ認証付きで
  外部公開できる (トークンなしの外部公開は CLI 側で拒否する)。
- **Host ヘッダを検証**して DNS リバインディングを防ぐ。
- GPU を使う処理は1本ずつ。キュー長・保持件数・保持期間に上限を設け,
  古いジョブはメタデータと生成物ごと削除する。
- アップロードは ``Content-Length`` の時点で弾き, 拡張子・空き容量も見る。
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import logging
import shutil
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from . import __version__
from .asr import DEFAULT_MODEL, MODEL_PRESETS, cuda_available, pick_device
from .audio import AUDIO_SUFFIXES, VIDEO_SUFFIXES, has_ffmpeg
from .cue import Cue, CueOptions
from .pipeline import (
    CancelledError,
    RunOptions,
    burn_target,
    reburn_video,
    run_video,
)
from .subtitle import (
    MEDIA_TYPES,
    REFERENCE_HEIGHT,
    STYLE_PRESETS,
    SubtitleStyle,
    style_from_preset,
    write_subtitle,
)

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"
ALLOWED_SUFFIXES = VIDEO_SUFFIXES | AUDIO_SUFFIXES
SUBTITLE_FORMATS = ("srt", "vtt", "txt", "ass")
# Host ヘッダ検証で許可するローカル名 (bind 先ではない)
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}

DEFAULT_MAX_UPLOAD_BYTES = 4 * 1024**3
DEFAULT_MAX_QUEUE = 8
DEFAULT_KEEP_JOBS = 20
DEFAULT_TTL_HOURS = 24.0
MIN_FREE_BYTES = 1 * 1024**3


# --- ジョブ管理 -----------------------------------------------------------


@dataclass
class Job:
    id: str
    filename: str
    workdir: Path
    status: str = "queued"  # queued / running / done / error / cancelled
    progress: float = 0.0
    message: str = "待機中"
    error: str | None = None
    files: dict[str, str] = field(default_factory=dict)
    paths: dict[str, Path] = field(default_factory=dict)
    cues: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    options: RunOptions | None = None
    source: Path | None = None
    mode: str = "full"  # full = 認識から / burn = 焼き込みのみ
    cancel: threading.Event = field(default_factory=threading.Event)

    @property
    def finished(self) -> bool:
        return self.status in ("done", "error", "cancelled")

    def style(self) -> SubtitleStyle | None:
        if self.options is None or self.options.style is None:
            return None
        return self.options.style.normalized()

    def public(self) -> dict[str, Any]:
        style = self.style()
        layout = None
        if style is not None:
            w = int(self.stats.get("width") or 0)
            h = int(self.stats.get("height") or 0)
            if w and h:
                layout = style.layout(w, h).to_dict()
        return {
            "id": self.id,
            "filename": self.filename,
            "status": self.status,
            "progress": round(self.progress, 4),
            "message": self.message,
            "error": self.error,
            "files": self.files,
            "cues": self.cues,
            "stats": self.stats,
            "style": style.to_dict() if style else None,
            "layout": layout,
            "mode": self.mode,
            "created": round(self.created, 3),
            "updated": round(self.updated, 3),
            "can_retry": bool(self.source and self.source.is_file()),
            "can_reburn": bool(self.cues)
            and self.source is not None
            and self.source.is_file(),
        }


class QueueFull(RuntimeError):
    """待機ジョブが上限に達している。"""


class JobStore:
    def __init__(
        self,
        root: Path,
        *,
        max_queue: int = DEFAULT_MAX_QUEUE,
        keep_jobs: int = DEFAULT_KEEP_JOBS,
        ttl_seconds: float = DEFAULT_TTL_HOURS * 3600,
    ) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_queue = max_queue
        self.keep_jobs = keep_jobs
        self.ttl_seconds = ttl_seconds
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

    def remove_dir(self, path: Path) -> None:
        try:
            shutil.rmtree(path)
        except OSError:
            logger.warning("作業ディレクトリを削除できませんでした: %s", path)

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
            for job_id in list(victims):
                self._jobs.pop(job_id, None)
                with contextlib.suppress(ValueError):
                    self._order.remove(job_id)
        for job in victims.values():
            self.remove_dir(job.workdir)
            logger.info("古いジョブを削除しました: %s (%s)", job.id, job.filename)

    # -- 投入 ----------------------------------------------------------

    def queue_size(self) -> int:
        with self._lock:
            return len(self._queue)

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
        return self._jobs.get(job_id)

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
            return [self._jobs[i] for i in reversed(self._order) if i in self._jobs]

    def submit(
        self, job: Job, opts: RunOptions, source: Path, mode: str = "full"
    ) -> None:
        with self._lock:
            if len(self._queue) >= self.max_queue:
                raise QueueFull(
                    f"待機中のジョブが上限 ({self.max_queue}) に達しています。"
                )
            job.status = "queued"
            job.message = "順番待ち"
            job.error = None
            job.created = job.updated = time.time()
            job.options = opts
            job.source = source
            job.mode = mode
            job.cancel = threading.Event()
            opts.cancel_event = job.cancel
            self._queue.append((job.id, opts, source, mode))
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
                    job.status = "cancelled"
                    job.message = "中止しました"
                    job.updated = time.time()
                    return True
        job.message = "中断中…"
        return True

    def retry(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.options is None or job.source is None or not job.source.is_file():
            raise RuntimeError("元のファイルが残っていないため再実行できません")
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
        self.submit(job, job.options, job.source, mode=job.mode)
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

    def _loop(self) -> None:
        while True:
            with self._lock:
                item = self._queue.popleft() if self._queue else None
            if item is None:
                self._wake.wait(timeout=1.0)
                self._wake.clear()
                continue
            job_id, opts, source, mode = item
            job = self._jobs.get(job_id)
            if job is None:
                continue
            self._run(job, opts, source, mode)

    def _run(self, job: Job, opts: RunOptions, source: Path, mode: str = "full") -> None:
        job.status = "running"
        job.message = "開始"
        job.updated = time.time()

        def progress(frac: float, msg: str) -> None:
            job.progress = max(0.0, min(1.0, frac))
            job.message = msg
            job.updated = time.time()

        try:
            if mode == "burn":
                self._reburn(job, opts, source, progress)
                return
            result = run_video(source, opts, progress=progress)
        except CancelledError:
            job.status = "cancelled"
            job.message = "中止しました"
            job.updated = time.time()
            self.prune()
            return
        except Exception as exc:  # ジョブ単位で失敗を隔離する
            logger.exception("ジョブ %s が失敗しました", job.id)
            job.status = "error"
            job.error = str(exc)
            job.message = "失敗"
            job.updated = time.time()
            self.prune()
            return

        job.paths = dict(result.files)
        # プレビュー用に元動画も配信できるようにする (トークン認証の内側)
        if source.is_file() and job.workdir.resolve() in source.resolve().parents:
            job.paths["source"] = source
        job.files = {key: f"/api/jobs/{job.id}/files/{key}" for key in job.paths}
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
            "width": result.width
            or (result.media.display_width if result.media else 0),
            "height": result.height
            or (result.media.display_height if result.media else 0),
            "too_short": result.issues.get("too_short", 0),
            "too_fast": result.issues.get("too_fast", 0),
        }
        job.status = "done"
        job.progress = 1.0
        job.message = "完了"
        job.updated = time.time()
        self.prune()

    def _reburn(
        self,
        job: Job,
        opts: RunOptions,
        source: Path,
        progress: Callable[[float, str], None],
    ) -> None:
        """認識をやり直さず, 字幕の焼き込みだけを更新する。"""
        width = int(job.stats.get("width") or 0) or 1920
        height = int(job.stats.get("height") or 0) or 1080
        cues = [
            Cue(start=float(c["start"]), end=float(c["end"]), lines=list(c["lines"]))
            for c in job.cues
        ]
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
        job.files = {key: f"/api/jobs/{job.id}/files/{key}" for key in job.paths}
        job.stats["hardsub_stale"] = False
        job.status = "done"
        job.progress = 1.0
        job.message = "焼き直し完了"
        job.updated = time.time()


# --- ヘルパ ---------------------------------------------------------------


_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}


def _as_bool(value: Any) -> bool:
    """真偽値を厳密に解釈する ("false" を True にしない)。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in _TRUE:
            return True
        if v in _FALSE:
            return False
    raise ValueError(f"真偽値として解釈できません: {value!r}")


def _apply_style(base: SubtitleStyle, data: dict[str, Any]) -> SubtitleStyle:
    """スタイルの上書きを適用する。

    サイズ系は **1080p 換算 px** を受け取り, 内部の比率へ変換する。
    ASS の数値と UI のスライダーを同じ単位で扱うため。
    """
    from dataclasses import replace

    changes: dict[str, Any] = {}
    if data.get("font"):
        changes["font"] = str(data["font"])
    if data.get("fontSizePx") is not None:
        changes["size_ratio"] = float(data["fontSizePx"]) / REFERENCE_HEIGHT
    if data.get("outlinePx") is not None:
        changes["outline"] = float(data["outlinePx"])
    if data.get("shadowPx") is not None:
        changes["shadow"] = float(data["shadowPx"])
    if data.get("marginPx") is not None:
        changes["margin_v_ratio"] = float(data["marginPx"]) / REFERENCE_HEIGHT
    if data.get("bold") is not None:
        changes["bold"] = _as_bool(data["bold"])
    if data.get("position"):
        changes["position"] = str(data["position"])
    if data.get("borderStyle") is not None:
        changes["border_style"] = int(data["borderStyle"])
    for key, field_name in (
        ("primary", "primary"),
        ("outlineColor", "outline_color"),
        ("backColor", "back_color"),
    ):
        if data.get(key):
            changes[field_name] = str(data[key])
    return replace(base, **changes).normalized()


def _style_from(name: str, style_json: str | None = None) -> SubtitleStyle:
    """プリセット名 + JSON 上書きからスタイルを作る。"""
    base = style_from_preset(name)
    if not style_json:
        return base.normalized()
    try:
        data = json.loads(style_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "style_json が不正な JSON です") from exc
    if not isinstance(data, dict):
        raise HTTPException(400, "style_json はオブジェクトで指定してください")
    try:
        return _apply_style(base, data)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"スタイルの値が不正です: {exc}") from exc


def _host_allowed(host: str, allowed: set[str]) -> bool:
    """Host ヘッダを検証する (DNS リバインディング対策)。

    ループバック名と許可リスト, および **IP 直指定** を許可する。
    DNS リバインディングは名前解決を悪用する攻撃なので,
    ホスト名は明示的に許可したものだけ通せば十分。
    """
    if not host:
        return True  # Host 無し (HTTP/1.0 など)。ローカル利用前提で許可
    h = host.strip("[]").lower()
    if h in allowed:
        return True
    with contextlib.suppress(ValueError):
        ipaddress.ip_address(h)
        return True
    return False


def _token_ok(request: Request, token: str) -> bool:
    """ヘッダ優先。ダウンロード用にクエリも許可する。"""
    got = request.headers.get("x-jimaku-token")
    if not got:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            got = auth[7:].strip()
    if not got:
        got = request.query_params.get("token")
    return bool(got) and got == token


def _safe_name(name: str) -> str:
    base = Path(name).name
    cleaned = "".join(
        c for c in base if c.isalnum() or c in " ._-()[]" or ord(c) > 0x2E80
    ).strip()
    return cleaned or "input.mp4"


def _check_upload_name(name: str) -> str:
    safe = _safe_name(name)
    if Path(safe).suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(415, "対応していないファイル形式です")
    return safe


# --- アプリ ---------------------------------------------------------------


def create_app(
    *,
    default_model: str = DEFAULT_MODEL,
    outdir: Path | None = None,
    default_language: str | None = "ja",
    burn: bool = False,
    device: str = "auto",
    token: str | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_queue: int = DEFAULT_MAX_QUEUE,
    keep_jobs: int = DEFAULT_KEEP_JOBS,
    ttl_hours: float = DEFAULT_TTL_HOURS,
    extra_hosts: list[str] | None = None,
) -> FastAPI:
    root = outdir or (Path.cwd() / "outputs")
    store = JobStore(
        root / "jobs",
        max_queue=max_queue,
        keep_jobs=keep_jobs,
        ttl_seconds=ttl_hours * 3600,
    )
    allowed_hosts = set(LOOPBACK_HOSTS) | {h.lower() for h in (extra_hosts or [])}

    app = FastAPI(title="jimaku", version=__version__)
    app.state.store = store
    app.state.token = token
    app.state.allowed_hosts = allowed_hosts
    app.state.defaults = {
        "model": default_model,
        "language": default_language,
        "burn": burn,
        "device": device,
        "max_upload_bytes": max_upload_bytes,
        "max_queue": max_queue,
        "auth_required": bool(token),
    }

    # -- 入口の防御 ----------------------------------------------------

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = (request.headers.get("host") or "").rsplit(":", 1)[0]
        if not _host_allowed(host, allowed_hosts):
            return JSONResponse(
                {"detail": "許可されていないホストからのアクセスです"}, status_code=403
            )
        # 認証は「データと操作」にだけ要求する。
        # 画面の器 (HTML/CSS/JS) は <script src> で読まれるためヘッダを付けられず,
        # ここを塞ぐと UI 自体が動かなくなる。秘密は /api 側にしか無い。
        if token and request.url.path.startswith("/api/") and not _token_ok(request, token):
            return JSONResponse({"detail": "認証が必要です"}, status_code=401)
        raw_len = request.headers.get("content-length")
        if raw_len and raw_len.isdigit() and int(raw_len) > max_upload_bytes + (1 << 20):
            return JSONResponse({"detail": "ファイルが大きすぎます"}, status_code=413)
        return await call_next(request)

    # -- 画面 ----------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(
            (WEB_DIR / "index.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/static/{name}")
    def static_file(name: str) -> FileResponse:
        path = (WEB_DIR / name).resolve()
        if not path.is_file() or WEB_DIR.resolve() not in path.parents:
            raise HTTPException(404)
        media = {
            ".css": "text/css; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".svg": "image/svg+xml",
        }.get(path.suffix, "application/octet-stream")
        return FileResponse(
            path, media_type=media, headers={"Cache-Control": "no-store"}
        )

    # -- API -----------------------------------------------------------

    @app.get("/api/health")
    def health() -> JSONResponse:
        device_name, compute = pick_device(device)
        return JSONResponse(
            {
                "version": __version__,
                "ffmpeg": has_ffmpeg(),
                "cuda": cuda_available(),
                "device": device_name,
                "compute_type": compute,
                "models": MODEL_PRESETS,
                "styles": sorted(STYLE_PRESETS),
                "defaults": app.state.defaults,
                "queue": {"pending": store.queue_size(), "max": store.max_queue},
            }
        )

    @app.get("/api/jobs")
    def list_jobs() -> JSONResponse:
        return JSONResponse([j.public() for j in store.list()])

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> JSONResponse:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "ジョブが見つかりません")
        return JSONResponse(job.public())

    @app.post("/api/jobs")
    async def create_job(
        file: UploadFile = File(...),  # noqa: B008 - FastAPI の定型
        model: str = Form(default_model),
        language: str = Form(default_language or "auto"),
        max_line_width: float = Form(16.0),
        max_lines: int = Form(2),
        max_cps: float = Form(14.0),
        min_duration: float = Form(1.0),
        tail: float = Form(0.2),
        lead_in: float = Form(0.0),
        style: str = Form("standard"),
        style_json: str = Form(""),
        burn_video: bool = Form(burn),
        formats: str = Form("srt,vtt,txt"),
    ) -> JSONResponse:
        if not file.filename:
            raise HTTPException(400, "ファイル名がありません")
        if store.queue_size() >= store.max_queue:
            raise HTTPException(429, "待機中のジョブが上限に達しています")

        safe = _check_upload_name(file.filename)

        free = shutil.disk_usage(store.root).free
        if free < MIN_FREE_BYTES:
            raise HTTPException(507, "空き容量が不足しています")

        job = store.create(file.filename)
        dest = job.workdir / safe
        size = 0
        try:
            with dest.open("wb") as out:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > max_upload_bytes:
                        raise HTTPException(413, "ファイルが大きすぎます")
                    out.write(chunk)
            if size == 0:
                raise HTTPException(400, "空のファイルです")
        except HTTPException:
            store.drop(job.id)
            store.remove_dir(job.workdir)
            raise
        except OSError as exc:
            store.drop(job.id)
            store.remove_dir(job.workdir)
            raise HTTPException(507, f"保存できませんでした: {exc}") from exc

        formats_list = [
            f.strip().lower().lstrip(".")
            for f in formats.split(",")
            if f.strip().lower().lstrip(".") in SUBTITLE_FORMATS
        ] or ["srt"]

        opts = RunOptions(
            model=model,
            device=device,
            language=None if language in ("auto", "") else language,
            cue=CueOptions(
                max_line_width=max_line_width,
                max_lines=max_lines,
                max_cps=max_cps,
                min_duration=min_duration,
                tail=tail,
                lead_in=lead_in,
            ).normalized(),
            formats=formats_list,
            burn=burn_video,
            style=_style_from(style, style_json),
        )
        if "ass" not in opts.formats:
            opts.formats.append("ass")
        try:
            store.submit(job, opts, dest)
        except QueueFull as exc:
            store.drop(job.id)
            store.remove_dir(job.workdir)
            raise HTTPException(429, str(exc)) from exc
        return JSONResponse({"id": job.id}, status_code=202)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> JSONResponse:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "ジョブが見つかりません")
        ok = store.cancel(job_id)
        return JSONResponse({"cancelled": ok, "status": job.status})

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str) -> JSONResponse:
        try:
            job = store.retry(job_id)
        except KeyError as exc:
            raise HTTPException(404, "ジョブが見つかりません") from exc
        except (RuntimeError, QueueFull) as exc:
            raise HTTPException(409, str(exc)) from exc
        return JSONResponse({"id": job.id}, status_code=202)

    @app.patch("/api/jobs/{job_id}/cues")
    async def update_cues(job_id: str, request: Request) -> JSONResponse:
        """字幕テキストとタイミングを修正して字幕ファイルを書き直す。"""
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "ジョブが見つかりません")
        if job.status != "done":
            raise HTTPException(409, "完了したジョブだけ編集できます")

        try:
            body = await request.json()
        except (UnicodeDecodeError, ValueError) as exc:
            raise HTTPException(400, "本文が不正な JSON です (UTF-8 で送ってください)") from exc
        raw = body.get("cues") if isinstance(body, dict) else None
        if not isinstance(raw, list) or not raw:
            raise HTTPException(400, "cues が不正です")

        cues: list[Cue] = []
        for i, item in enumerate(raw):
            try:
                start = float(item["start"])
                end = float(item["end"])
                lines = [str(x) for x in item["lines"]]
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(400, f"{i + 1}番目の字幕が不正です") from exc
            if start < 0 or end <= start:
                raise HTTPException(400, f"{i + 1}番目の時刻が不正です")
            if len(lines) > 3 or not lines:
                raise HTTPException(400, f"{i + 1}番目の行数が不正です")
            lines = [ln.strip() for ln in lines]
            if not any(lines) or max(len(ln) for ln in lines) > 200:
                raise HTTPException(400, f"{i + 1}番目のテキストが不正です")
            cues.append(Cue(start=start, end=end, lines=[ln for ln in lines if ln]))

        cues.sort(key=lambda c: c.start)
        width = int(job.stats.get("width") or 1920)
        height = int(job.stats.get("height") or 1080)

        for key, path in job.paths.items():
            if key not in SUBTITLE_FORMATS:
                continue
            write_subtitle(
                path, cues, key, width=width, height=height, style=job.options.style
                if job.options
                else None
            )

        job.cues = [
            {"start": round(c.start, 3), "end": round(c.end, 3), "lines": c.lines}
            for c in cues
        ]
        job.stats["cues"] = len(cues)
        job.stats["chars"] = sum(len(c.text) for c in cues)
        if "hardsub" in job.paths:
            job.stats["hardsub_stale"] = True
        job.updated = time.time()
        return JSONResponse(job.public())

    @app.patch("/api/jobs/{job_id}/style")
    async def update_style(job_id: str, request: Request) -> JSONResponse:
        """スタイルを変更する。プレビューはこの戻り値の layout を使う。"""
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "ジョブが見つかりません")
        if job.status == "running":
            raise HTTPException(409, "処理中はスタイルを変更できません")
        if job.options is None:
            raise HTTPException(409, "ジョブが初期化されていません")

        try:
            data = await request.json()
        except (UnicodeDecodeError, ValueError) as exc:
            raise HTTPException(400, "本文が不正な JSON です") from exc
        if not isinstance(data, dict):
            raise HTTPException(400, "オブジェクトで指定してください")

        base = job.style() or style_from_preset("standard")
        try:
            style = _apply_style(base, data)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, f"スタイルの値が不正です: {exc}") from exc

        job.options.style = style
        width = int(job.stats.get("width") or 0) or 1920
        height = int(job.stats.get("height") or 0) or 1080
        # ASS サイドカーがあれば即座に反映する (SRT/VTT はスタイル非依存)
        if "ass" in job.paths:
            write_subtitle(
                job.paths["ass"],
                [Cue(start=c["start"], end=c["end"], lines=list(c["lines"]))
                 for c in job.cues],
                "ass",
                width=width,
                height=height,
                style=style,
            )
        if "hardsub" in job.paths:
            job.stats["hardsub_stale"] = True
        job.updated = time.time()
        return JSONResponse(job.public())

    @app.post("/api/jobs/{job_id}/reburn")
    def reburn(job_id: str) -> JSONResponse:
        """現在の字幕とスタイルで焼き込み動画を作り直す (認識はしない)。"""
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "ジョブが見つかりません")
        if job.options is None or job.source is None or not job.cues:
            raise HTTPException(409, "先に認識を実行してください")
        if job.status == "running":
            raise HTTPException(409, "処理中です")
        try:
            store.submit(job, job.options, job.source, mode="burn")
        except QueueFull as exc:
            raise HTTPException(429, str(exc)) from exc
        return JSONResponse({"id": job.id}, status_code=202)

    @app.get("/api/jobs/{job_id}/files/{key}")
    def job_file(job_id: str, key: str) -> FileResponse:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "ジョブが見つかりません")
        if job.status != "done":
            raise HTTPException(409, "まだ完了していません")
        path = job.paths.get(key)
        if path is None or not path.is_file():
            raise HTTPException(404, "ファイルがありません")
        if job.workdir.resolve() not in path.resolve().parents:
            raise HTTPException(403, "許可されていないパスです")
        return FileResponse(
            path, filename=path.name, media_type=MEDIA_TYPES.get(key)
        )

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> JSONResponse:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "ジョブが見つかりません")
        if job.status == "running":
            store.cancel(job_id)
        store.drop(job_id)
        store.prune()
        return JSONResponse({"deleted": job_id})

    return app
