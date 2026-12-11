"""生成物のダウンロード。"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import FileResponse

from .context import Context


def build_router(ctx: Context) -> APIRouter:
    router = APIRouter()

    @router.get("/api/jobs/{job_id}/files/{key}")
    def job_file(job_id: str, key: str) -> FileResponse:
        path = ctx.jobs.file_for(job_id, key)
        return FileResponse(
            path,
            filename=path.name,
            media_type=ctx.media.media_type(key),
        )

    return router
