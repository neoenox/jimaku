"""アプリ共通のエラー (HTTP 非依存)。

サービス層はここだけを見る。どの HTTP ステータスにするかは
``webapp.http_errors`` が決める。つまり業務ロジックは HTTP を知らない。
"""

from __future__ import annotations


class AppError(Exception):
    """アプリ共通のエラー。"""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class BadRequest(AppError):
    """入力が不正。"""


class Unauthorized(AppError):
    """認証が必要。"""


class Forbidden(AppError):
    """許可されていない。"""


class NotFound(AppError):
    """対象が存在しない。"""


class Conflict(AppError):
    """状態が合わない (実行中・未完成など)。"""


class TooLarge(AppError):
    """サイズ超過。"""


class UnsupportedMedia(AppError):
    """対応していない形式。"""


class QueueFullError(AppError):
    """受け付けられない (混雑)。"""


class InsufficientStorage(AppError):
    """容量不足。"""


__all__ = [
    "AppError",
    "BadRequest",
    "Conflict",
    "Forbidden",
    "InsufficientStorage",
    "NotFound",
    "QueueFullError",
    "TooLarge",
    "Unauthorized",
    "UnsupportedMedia",
]
