"""ローカル Web UI (FastAPI) の組み立て。

ここは「アプリの構成」だけを行う。ルートは :mod:`jimaku.routes`,
業務ルールは :mod:`jimaku.services`, キューと実行は :mod:`jimaku.jobs`
に分かれている。

設計方針:

- **既定はループバックのみ**。``token`` を指定したときだけ認証付きで
  外部公開できる (トークンなしの外部公開は CLI 側で拒否する)。
- **Host ヘッダを検証**して DNS リバインディングを防ぐ (``webapp.security``)。
- GPU を使う処理は1本ずつ。キュー長・保持件数・保持期間に上限を設け,
  古いジョブはメタデータと生成物ごと削除する (``jobs.store``)。
- アップロードは ``Content-Length`` の時点で弾き, 拡張子・空き容量も見る
  (``webapp.security`` / ``services.media_service``)。
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import __version__
from . import config as settings_mod
from .asr import DEFAULT_MODEL
from .config import Settings
from .errors import AppError
from .jobs import Job, JobStore, QueueFull
from .routes import Context, build_routers
from .services import JobService, MediaService, StyleService, SubtitleService
from .webapp.http_errors import status_for
from .webapp.security import BodySizeLimitMiddleware, build_guard

logger = logging.getLogger(__name__)

#: 既存の import 経路を保つための再輸出 (実体は jimaku.jobs / jimaku.webapp)
__all__ = ["Job", "JobStore", "QueueFull", "create_app"]

WEB_DIR = Settings.web_dir
ALLOWED_SUFFIXES = settings_mod.ALLOWED_SUFFIXES
SUBTITLE_FORMATS = settings_mod.SUBTITLE_FORMATS
LOOPBACK_HOSTS = settings_mod.LOOPBACK_HOSTS
DEFAULT_MAX_UPLOAD_BYTES = settings_mod.DEFAULT_MAX_UPLOAD_BYTES
DEFAULT_MAX_QUEUE = settings_mod.DEFAULT_MAX_QUEUE
DEFAULT_KEEP_JOBS = settings_mod.DEFAULT_KEEP_JOBS
DEFAULT_TTL_HOURS = settings_mod.DEFAULT_TTL_HOURS
MIN_FREE_BYTES = settings_mod.MIN_FREE_BYTES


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
    settings = Settings(
        outdir=(outdir or (Path.cwd() / "outputs")),
        default_model=default_model,
        default_language=default_language,
        burn=burn,
        device=device,
        token=token,
        max_upload_bytes=max_upload_bytes,
        max_queue=max_queue,
        keep_jobs=keep_jobs,
        ttl_hours=ttl_hours,
        extra_hosts=tuple(extra_hosts or ()),
    )

    store = JobStore(
        settings.jobs_root,
        max_queue=settings.max_queue,
        keep_jobs=settings.keep_jobs,
        ttl_seconds=settings.ttl_hours * 3600,
    )
    styles = StyleService()
    media = MediaService(settings)
    subtitles = SubtitleService(settings)
    jobs = JobService(store, settings, media, subtitles, styles)
    ctx = Context(
        settings=settings,
        store=store,
        jobs=jobs,
        media=media,
        subtitles=subtitles,
        styles=styles,
    )

    app = FastAPI(title="jimaku", version=__version__)
    # Content-Length が無い (chunked) アップロードも受信バイト数で制限する
    app.add_middleware(
        BodySizeLimitMiddleware, max_bytes=settings.max_upload_bytes + (1 << 20)
    )
    app.state.settings = settings
    app.state.store = store
    app.state.services = ctx
    app.state.token = settings.token
    app.state.allowed_hosts = set(settings.allowed_hosts)
    app.state.defaults = settings.public_defaults()

    @app.exception_handler(AppError)
    async def on_app_error(_: Request, exc: AppError) -> JSONResponse:
        """ドメインのエラーを HTTP に変換する (形状は従来どおり)。"""
        return JSONResponse({"detail": exc.message}, status_code=status_for(exc))

    guard = build_guard(settings)

    @app.middleware("http")
    async def guard_middleware(request: Request, call_next):
        return await guard(request, call_next)

    for router in build_routers(ctx):
        app.include_router(router)

    return app
