"""Host 検証・トークン認証・リクエストサイズ制限。

``server.py`` のミドルウェアはここを呼ぶだけにして, ルート側から
認証の詳細を切り離す。
"""

from __future__ import annotations

import contextlib
import ipaddress
from collections.abc import Awaitable, Callable

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ..config import Settings

Handler = Callable[[Request], Awaitable[Response]]

#: 本文サイズの余裕 (multipart のヘッダ分)
_SIZE_SLACK_BYTES = 1 << 20


def host_allowed(host: str, allowed: frozenset[str] | set[str]) -> bool:
    """Host ヘッダを検証する (DNS リバインディング対策)。

    ループバック名と許可リスト, および **IP 直指定** を許可する。
    DNS リバインディングは名前解決を悪用する攻撃なので,
    ホスト名は明示的に許可したものだけ通せば十分。
    """
    if not host:
        return True  # Host 無し (HTTP/1.0 など)。ローカル利用前提で許可
    h = host.strip("[]").lower()
    if h in allowed:
        return True
    with contextlib.suppress(ValueError):
        ipaddress.ip_address(h)
        return True
    return False


def token_ok(request: Request, token: str) -> bool:
    """ヘッダ優先。ダウンロード用にクエリも許可する。"""
    got = request.headers.get("x-jimaku-token")
    if not got:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            got = auth[7:].strip()
    if not got:
        got = request.query_params.get("token")
    return bool(got) and got == token


def _client_host(request: Request) -> str:
    return (request.headers.get("host") or "").rsplit(":", 1)[0]


def build_guard(settings: Settings) -> Callable[[Request, Handler], Awaitable[Response]]:
    """入口の防御ミドルウェアを作る。

    - Host ヘッダ検証: 全パス
    - トークン認証: ``/api/`` のみ (HTML/CSS/JS は <script src> で読まれ
      ヘッダを付けられないため。秘密は /api 側にしか無い)
    - Content-Length による事前のサイズ制限
    """
    allowed = settings.allowed_hosts
    token = settings.token
    limit = settings.max_upload_bytes + _SIZE_SLACK_BYTES

    async def guard(request: Request, call_next: Handler) -> Response:
        if not host_allowed(_client_host(request), allowed):
            return JSONResponse(
                {"detail": "許可されていないホストからのアクセスです"}, status_code=403
            )
        if token and request.url.path.startswith("/api/") and not token_ok(request, token):
            return JSONResponse({"detail": "認証が必要です"}, status_code=401)
        raw_len = request.headers.get("content-length")
        # isdigit() は "²" など int() が解釈できない文字も True になるため,
        # ASCII 数字に限定してから変換する
        if raw_len and raw_len.isascii() and raw_len.isdigit() and int(raw_len) > limit:
            return JSONResponse({"detail": "ファイルが大きすぎます"}, status_code=413)
        return await call_next(request)

    return guard


def is_loopback_host(host: str) -> bool:
    return host.strip("[]").lower() in {"127.0.0.1", "localhost", "::1"}
