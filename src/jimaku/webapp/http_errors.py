"""ドメインのエラーを HTTP ステータスへ写像する。

写像をここ 1 か所に閉じ込めることで, ``jimaku.errors`` とサービス層は
HTTP を知らずに済む。
"""

from __future__ import annotations

from ..errors import (
    AppError,
    BadRequest,
    Conflict,
    Forbidden,
    InsufficientStorage,
    NotFound,
    QueueFullError,
    TooLarge,
    Unauthorized,
    UnsupportedMedia,
)

#: 例外の型 → ステータスコード
HTTP_STATUS: dict[type[AppError], int] = {
    BadRequest: 400,
    Unauthorized: 401,
    Forbidden: 403,
    NotFound: 404,
    Conflict: 409,
    TooLarge: 413,
    UnsupportedMedia: 415,
    QueueFullError: 429,
    InsufficientStorage: 507,
}

DEFAULT_STATUS = 400
SERVER_ERROR = 500


def status_for(exc: AppError) -> int:
    """例外に対応する HTTP ステータス。未知の型は 400。"""
    for cls in type(exc).__mro__:
        status = HTTP_STATUS.get(cls)
        if status is not None:
            return status
    return DEFAULT_STATUS


__all__ = ["HTTP_STATUS", "status_for"]
