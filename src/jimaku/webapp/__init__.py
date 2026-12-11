"""Web アプリ共通の土台 (設定・認証・例外)。

ルートやサービスが FastAPI に依存しすぎないよう, ドメインのエラーは
``AppError`` として表現し, HTTP への変換は 1 か所 (server.py) で行う。
"""

from __future__ import annotations

from .settings import (
    ALLOWED_SUFFIXES,
    DEFAULT_KEEP_JOBS,
    DEFAULT_MAX_QUEUE,
    DEFAULT_MAX_UPLOAD_BYTES,
    DEFAULT_TTL_HOURS,
    LOOPBACK_HOSTS,
    MIN_FREE_BYTES,
    SUBTITLE_FORMATS,
    Settings,
)

__all__ = [
    "ALLOWED_SUFFIXES",
    "DEFAULT_KEEP_JOBS",
    "DEFAULT_MAX_QUEUE",
    "DEFAULT_MAX_UPLOAD_BYTES",
    "DEFAULT_TTL_HOURS",
    "LOOPBACK_HOSTS",
    "MIN_FREE_BYTES",
    "SUBTITLE_FORMATS",
    "Settings",
]
