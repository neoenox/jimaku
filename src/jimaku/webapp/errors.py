"""ドメインのエラー。

サービス層は HTTP を知らない。HTTP ステータスへの変換は ``server.py`` の
例外ハンドラが一手に行う (レスポンスは従来どおり ``{"detail": ...}``)。
"""

from __future__ import annotations


class AppError(Exception):
    """アプリ共通のエラー。``status`` が HTTP ステータスになる。"""

    status: int = 400

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status is not None:
            self.status = status


class BadRequest(AppError):
    status = 400


class Unauthorized(AppError):
    status = 401


class Forbidden(AppError):
    status = 403


class NotFound(AppError):
    status = 404


class Conflict(AppError):
    """状態が合わない (実行中・未完成など)。"""

    status = 409


class TooLarge(AppError):
    status = 413


class UnsupportedMedia(AppError):
    status = 415


class QueueFullError(AppError):
    status = 429


class InsufficientStorage(AppError):
    status = 507
