"""システム情報 (/api/health)。"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from .. import __version__
from ..asr import MODEL_PRESETS, cuda_available, pick_device
from ..audio import has_ffmpeg
from ..subtitle import STYLE_PRESETS
from .context import Context


def build_router(ctx: Context) -> APIRouter:
    router = APIRouter()
    settings = ctx.settings

    @router.get("/api/health")
    def health() -> JSONResponse:
        device_name, compute = pick_device(settings.device)
        return JSONResponse(
            {
                "version": __version__,
                "ffmpeg": has_ffmpeg(),
                "cuda": cuda_available(),
                "device": device_name,
                "compute_type": compute,
                "models": MODEL_PRESETS,
                "styles": sorted(STYLE_PRESETS),
                "defaults": settings.public_defaults(),
                "queue": {
                    "pending": ctx.jobs.queue_size(),
                    "max": ctx.store.max_queue,
                },
            }
        )

    return router
