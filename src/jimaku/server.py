"""ローカル Web UI (FastAPI)。

GPU を使う処理は逐次実行したいので, ワーカースレッドを1本だけ持つ
ジョブキューとして実装している。
"""

from __future__ import annotations

import logging
import shutil
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from . import __version__
from .asr import DEFAULT_MODEL, MODEL_PRESETS, cuda_available, pick_device
from .audio import has_ffmpeg
from .cue import CueOptions
from .pipeline import RunOptions, run_video
from .subtitle import MEDIA_TYPES, STYLE_PRESETS, SubtitleStyle

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"
MAX_UPLOAD_BYTES = 8 * 1024 * 1024 * 1024  # 8GB


# --- ジョブ管理 -----------------------------------------------------------


@dataclass
class Job:
    id: str
    filename: str
    workdir: Path
    status: str = "queued"  # queued / running / done / error
    progress: float = 0.0
    message: str = "待機中"
    error: str | None = None
    files: dict[str, str] = field(default_factory=dict)
    paths: dict[str, Path] = field(default_factory=dict)
    cues: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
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
        }


class JobStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._order: deque[str] = deque(maxlen=200)
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._queue: deque[str] = deque()
        self._wake = threading.Event()

    # -- 投入 ----------------------------------------------------------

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

    def drop(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def list(self) -> list[Job]:
        with self._lock:
            return [self._jobs[i] for i in reversed(self._order) if i in self._jobs]

    # -- 実行 ----------------------------------------------------------

    def submit(self, job: Job, opts: RunOptions, source: Path) -> None:
        job.status = "queued"
        job.message = "順番待ち"
        with self._lock:
            self._queue.append((job.id, opts, source))  # type: ignore[arg-type]
        self._ensure_worker()
        self._wake.set()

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
            job_id, opts, source = item
            job = self._jobs.get(job_id)
            if job is None:
                continue
            self._run(job, opts, source)

    def _run(self, job: Job, opts: RunOptions, source: Path) -> None:
        job.status = "running"
        job.message = "開始"

        def progress(frac: float, msg: str) -> None:
            job.progress = max(0.0, min(1.0, frac))
            job.message = msg

        try:
            result = run_video(source, opts, progress=progress)
        except Exception as exc:
            logger.exception("ジョブ %s が失敗しました", job.id)
            job.status = "error"
            job.error = str(exc)
            job.message = "失敗"
            return

        job.paths = dict(result.files)
        job.files = {
            key: f"/api/jobs/{job.id}/files/{key}" for key in result.files
        }
        job.cues = [
            {
                "start": round(c.start, 3),
                "end": round(c.end, 3),
                "lines": c.lines,
            }
            for c in result.cues
        ]
        job.stats = {
            "cues": result.cue_count,
            "chars": result.chars,
            "cps": round(result.cps, 2),
            "words": result.words,
            "elapsed": round(result.elapsed, 2),
            "duration": round(result.media.duration, 2) if result.media else 0.0,
        }
        job.status = "done"
        job.progress = 1.0
        job.message = "完了"


# --- アプリ ---------------------------------------------------------------


def _style_from(name: str, font: str | None, scale: float | None) -> SubtitleStyle:
    base = STYLE_PRESETS.get(name, STYLE_PRESETS["standard"])
    if font or scale:
        from dataclasses import replace

        return replace(
            base,
            font=font or base.font,
            size_ratio=scale or base.size_ratio,
        )
    return base


def create_app(
    *,
    default_model: str = DEFAULT_MODEL,
    outdir: Path | None = None,
    default_language: str | None = "ja",
    burn: bool = False,
    device: str = "auto",
) -> FastAPI:
    root = outdir or (Path.cwd() / "outputs")
    store = JobStore(root / "jobs")
    app = FastAPI(title="jimaku", version=__version__)

    app.state.store = store
    app.state.defaults = {
        "model": default_model,
        "language": default_language,
        "burn": burn,
        "device": device,
    }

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
        font: str | None = Form(None),
        font_scale: float | None = Form(None),
        burn_video: bool = Form(burn),
        formats: str = Form("srt,vtt,txt"),
    ) -> JSONResponse:
        if not file.filename:
            raise HTTPException(400, "ファイル名がありません")

        job = store.create(file.filename)
        dest = job.workdir / _safe_name(file.filename)
        size = 0
        try:
            with dest.open("wb") as out:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, "ファイルが大きすぎます")
                    out.write(chunk)
        except HTTPException:
            shutil.rmtree(job.workdir, ignore_errors=True)
            raise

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
            formats=[f.strip() for f in formats.split(",") if f.strip()],
            burn=burn_video,
            style=_style_from(style, font, font_scale),
        )
        store.submit(job, opts, dest)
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
        # ジョブの作業ディレクトリの外は配信しない
        if job.workdir.resolve() not in path.resolve().parents:
            raise HTTPException(403, "許可されていないパスです")
        return FileResponse(
            path,
            filename=path.name,
            media_type=MEDIA_TYPES.get(key),
        )

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> JSONResponse:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "ジョブが見つかりません")
        try:
            shutil.rmtree(job.workdir)
        except OSError:
            logger.warning("作業ディレクトリを削除できませんでした: %s", job.workdir)
        store.drop(job_id)
        return JSONResponse({"deleted": job_id})

    return app


def _safe_name(name: str) -> str:
    base = Path(name).name
    cleaned = "".join(
        c for c in base if c.isalnum() or c in " ._-()[]" or ord(c) > 0x2E80
    ).strip()
    return cleaned or "input.mp4"
