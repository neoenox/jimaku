"""字幕の編集・スタイル変更・焼き直し。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from ..webapp.errors import BadRequest
from .context import Context


async def _json_body(request: Request) -> Any:
    """JSON 本文。不正なら 400 (UTF-8 以外も含む)。"""
    try:
        return await request.json()
    except (UnicodeDecodeError, ValueError) as exc:
        raise BadRequest("本文が不正な JSON です (UTF-8 で送ってください)") from exc


def build_router(ctx: Context) -> APIRouter:
    router = APIRouter()

    @router.patch("/api/jobs/{job_id}/cues")
    async def update_cues(job_id: str, request: Request) -> JSONResponse:
        """字幕テキストとタイミングを修正して字幕ファイルを書き直す。"""
        body = await _json_body(request)
        raw = body.get("cues") if isinstance(body, dict) else None
        return JSONResponse(ctx.jobs.update_cues(job_id, raw).public())

    @router.patch("/api/jobs/{job_id}/style")
    async def update_style(job_id: str, request: Request) -> JSONResponse:
        """スタイルを変更する。プレビューは戻り値の layout を使う。"""
        data = await _json_body(request)
        if not isinstance(data, dict):
            raise BadRequest("オブジェクトで指定してください")
        return JSONResponse(ctx.jobs.update_style(job_id, data).public())

    @router.post("/api/jobs/{job_id}/reburn")
    def reburn(job_id: str) -> JSONResponse:
        """現在の字幕とスタイルで焼き込み動画を作り直す (認識はしない)。"""
        return JSONResponse({"id": ctx.jobs.reburn(job_id).id}, status_code=202)

    return router
