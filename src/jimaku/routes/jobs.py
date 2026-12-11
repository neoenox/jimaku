"""ジョブの作成・一覧・状態・取消・再試行・削除。"""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

from ..services import CreateJobRequest
from .context import Context

_CHUNK = 1 << 20


async def _chunks(upload: UploadFile) -> AsyncIterator[bytes]:
    """アップロードを少しずつ読む (メモリに溜めない)。"""
    while chunk := await upload.read(_CHUNK):
        yield chunk


def build_router(ctx: Context) -> APIRouter:
    router = APIRouter()
    settings = ctx.settings

    @router.get("/api/jobs")
    def list_jobs() -> JSONResponse:
        return JSONResponse([job.public() for job in ctx.jobs.list_jobs()])

    @router.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> JSONResponse:
        return JSONResponse(ctx.jobs.get(job_id).public())

    @router.post("/api/jobs")
    async def create_job(
        file: UploadFile = File(...),  # noqa: B008 - FastAPI の定型
        model: str = Form(settings.default_model),
        language: str = Form(settings.default_language or "auto"),
        max_line_width: float = Form(16.0),
        max_lines: int = Form(2),
        max_cps: float = Form(14.0),
        min_duration: float = Form(1.0),
        tail: float = Form(0.2),
        lead_in: float = Form(0.0),
        style: str = Form("standard"),
        style_json: str = Form(""),
        burn_video: bool = Form(settings.burn),
        formats: str = Form("srt,vtt,txt"),
    ) -> JSONResponse:
        req = CreateJobRequest(
            model=model,
            language=language,
            max_line_width=max_line_width,
            max_lines=max_lines,
            max_cps=max_cps,
            min_duration=min_duration,
            tail=tail,
            lead_in=lead_in,
            style=style,
            style_json=style_json,
            burn_video=burn_video,
            formats=formats,
        )
        job = await ctx.jobs.create(file.filename or "", _chunks(file), req)
        return JSONResponse({"id": job.id}, status_code=202)

    @router.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> JSONResponse:
        cancelled, status = ctx.jobs.cancel(job_id)
        return JSONResponse({"cancelled": cancelled, "status": status})

    @router.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str) -> JSONResponse:
        return JSONResponse({"id": ctx.jobs.retry(job_id).id}, status_code=202)

    @router.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> JSONResponse:
        return JSONResponse({"deleted": ctx.jobs.delete(job_id)})

    return router
