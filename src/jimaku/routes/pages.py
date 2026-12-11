"""画面 (HTML) と静的ファイル。"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse

from .context import Context

_MEDIA_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}


def build_router(ctx: Context) -> APIRouter:
    router = APIRouter()
    web_dir = ctx.settings.web_dir

    @router.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(
            (web_dir / "index.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/static/{name}")
    def static_file(name: str) -> Response:
        path = (web_dir / name).resolve()
        if not path.is_file() or web_dir.resolve() not in path.parents:
            raise HTTPException(404)
        media = _MEDIA_TYPES.get(path.suffix, "application/octet-stream")
        return FileResponse(
            path, media_type=media, headers={"Cache-Control": "no-store"}
        )

    return router
