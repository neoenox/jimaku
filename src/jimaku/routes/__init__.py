"""ルートの組み立て。

各ルーターは :class:`.context.Context` (設定とサービス) を閉じ込めて作る。
依存は routes → services → jobs → pipeline の一方向で, 循環しない。
"""

from __future__ import annotations

from fastapi import APIRouter

from . import jobs as jobs_routes
from . import media as media_routes
from . import pages as pages_routes
from . import subtitles as subtitle_routes
from . import system as system_routes
from .context import Context

__all__ = ["Context", "build_routers"]


def build_routers(ctx: Context) -> list[APIRouter]:
    return [
        pages_routes.build_router(ctx),
        system_routes.build_router(ctx),
        jobs_routes.build_router(ctx),
        media_routes.build_router(ctx),
        subtitle_routes.build_router(ctx),
    ]
