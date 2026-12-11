"""アップロードと配信ファイルの扱い。

ファイル名の安全化・拡張子の許可・空き容量・保存時のサイズ制限など,
「ファイルに関する規則」をここに閉じ込める。HTTP には依存しない。
"""

from __future__ import annotations

import shutil
from collections.abc import AsyncIterator
from pathlib import Path

from ..jobs import Job
from ..subtitle import MEDIA_TYPES
from ..webapp.errors import (
    BadRequest,
    Forbidden,
    InsufficientStorage,
    NotFound,
    TooLarge,
    UnsupportedMedia,
)
from ..webapp.settings import ALLOWED_SUFFIXES, MIN_FREE_BYTES, Settings

DEFAULT_FALLBACK_NAME = "input.mp4"


class MediaService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    # -- 名前 ----------------------------------------------------------

    @staticmethod
    def safe_filename(name: str) -> str:
        """パス区切りや危険な文字を落としたファイル名。"""
        base = Path(name).name
        cleaned = "".join(
            c for c in base if c.isalnum() or c in " ._-()[]" or ord(c) > 0x2E80
        ).strip()
        return cleaned or DEFAULT_FALLBACK_NAME

    def validate_upload_name(self, name: str) -> str:
        safe = self.safe_filename(name)
        if Path(safe).suffix.lower() not in ALLOWED_SUFFIXES:
            raise UnsupportedMedia("対応していないファイル形式です")
        return safe

    # -- 容量 ----------------------------------------------------------

    def check_free_space(self) -> None:
        free = shutil.disk_usage(self.settings.jobs_root).free
        if free < MIN_FREE_BYTES:
            raise InsufficientStorage("空き容量が不足しています")

    # -- 保存 ----------------------------------------------------------

    async def save_stream(
        self, chunks: AsyncIterator[bytes], dest: Path, max_bytes: int
    ) -> int:
        """アップロードを保存する。上限超過・空ファイル・書き込み失敗を検査する。"""
        size = 0
        try:
            with dest.open("wb") as out:
                async for chunk in chunks:
                    size += len(chunk)
                    if size > max_bytes:
                        raise TooLarge("ファイルが大きすぎます")
                    out.write(chunk)
        except OSError as exc:
            raise InsufficientStorage(f"保存できませんでした: {exc}") from exc
        if size == 0:
            raise BadRequest("空のファイルです")
        return size

    # -- 配信 ----------------------------------------------------------

    @staticmethod
    def resolve(job: Job, key: str) -> Path:
        """ジョブの生成物のパス。作業ディレクトリの外は返さない。"""
        path = job.paths.get(key)
        if path is None or not path.is_file():
            raise NotFound("ファイルがありません")
        if job.workdir.resolve() not in path.resolve().parents:
            raise Forbidden("許可されていないパスです")
        return path

    @staticmethod
    def media_type(key: str) -> str | None:
        return MEDIA_TYPES.get(key)
