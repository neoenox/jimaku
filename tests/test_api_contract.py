"""API の契約 (URL・メソッド・ステータス・レスポンス形状) の回帰テスト。

リファクタリングで「うっかり仕様を変える」のを防ぐためのもの。
ルート表そのものを比較するので, 追加・削除・改名は必ずここで検出される。
"""

from __future__ import annotations

import secrets
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import jimaku.jobs.runner as runner_mod
from jimaku.server import create_app

from .conftest import fake_run_result

# 実行ごとに変わるダミー値 (実運用の秘密ではない)
TOKEN = secrets.token_urlsafe(12)
HOSTS = ["testserver"]

#: 期待するルート表。変更するときは意図的にここも更新する。
EXPECTED_ROUTES = {
    ("GET", "/"),
    ("GET", "/static/{name}"),
    ("GET", "/api/health"),
    ("GET", "/api/jobs"),
    ("POST", "/api/jobs"),
    ("GET", "/api/jobs/{job_id}"),
    ("DELETE", "/api/jobs/{job_id}"),
    ("POST", "/api/jobs/{job_id}/cancel"),
    ("POST", "/api/jobs/{job_id}/retry"),
    ("GET", "/api/jobs/{job_id}/files/{key}"),
    ("PATCH", "/api/jobs/{job_id}/cues"),
    ("PATCH", "/api/jobs/{job_id}/style"),
    ("POST", "/api/jobs/{job_id}/reburn"),
}

_HTTP_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}
_DOC_PATHS = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}


@pytest.fixture
def outdir(tmp_path: Path) -> Path:
    return tmp_path / "outputs"


@pytest.fixture
def app(tmp_path: Path, outdir: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        runner_mod,
        "run_video",
        lambda source, opts, progress=None: fake_run_result(
            source, (opts.formats if opts else ["srt"])
        ),
    )
    return create_app(outdir=outdir, token=TOKEN, extra_hosts=HOSTS)


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(app)


def auth() -> dict[str, str]:
    return {"X-Jimaku-Token": TOKEN}


def route_table(app) -> set[tuple[str, str]]:
    """公開しているエンドポイントの一覧。

    FastAPI は ``include_router`` したルートを ``app.routes`` に展開しない
    ことがあるため, 外部から見える仕様である OpenAPI を正とする。
    """
    return {
        (method.upper(), path)
        for path, item in app.openapi()["paths"].items()
        for method in item
        if method.upper() in _HTTP_METHODS
    }


def test_route_table_is_unchanged(app) -> None:
    assert route_table(app) == EXPECTED_ROUTES


def test_endpoint_count(app) -> None:
    """意図しないエンドポイントの増減を検出する。"""
    assert len(route_table(app)) == len(EXPECTED_ROUTES) == 13


# --- レスポンス形状 -------------------------------------------------------


def test_index_is_html(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert r.headers["cache-control"] == "no-store"
    assert "<title>" in r.text


@pytest.mark.parametrize(
    ("name", "content_type"),
    [
        ("app.js", "text/javascript"),
        ("app.css", "text/css"),
    ],
)
def test_static_assets(client: TestClient, name: str, content_type: str) -> None:
    r = client.get(f"/static/{name}")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith(content_type)
    assert r.headers["cache-control"] == "no-store"


def test_static_rejects_traversal(client: TestClient) -> None:
    for path in ("/static/..%2f..%2fserver.py", "/static/nope.js"):
        assert client.get(path).status_code == 404


def test_health_shape(client: TestClient) -> None:
    body = client.get("/api/health", headers=auth()).json()
    assert set(body) == {
        "version",
        "ffmpeg",
        "cuda",
        "device",
        "compute_type",
        "models",
        "styles",
        "defaults",
        "queue",
    }
    assert set(body["queue"]) == {"pending", "max"}
    assert set(body["defaults"]) >= {"model", "language", "burn", "device", "auth_required"}


def test_job_shape(client: TestClient, sample_mp4: Path) -> None:
    job = create_finished_job(client, sample_mp4)
    assert set(job) == {
        "id",
        "filename",
        "status",
        "progress",
        "message",
        "error",
        "files",
        "cues",
        "stats",
        "style",
        "layout",
        "mode",
        "created",
        "updated",
        "can_retry",
        "can_reburn",
    }
    assert job["status"] == "done"
    assert job["progress"] == 1.0


# --- 認証 ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/health"),
        ("GET", "/api/jobs"),
        ("GET", "/api/jobs/xxx"),
        ("POST", "/api/jobs"),
        ("POST", "/api/jobs/xxx/cancel"),
        ("POST", "/api/jobs/xxx/retry"),
        ("POST", "/api/jobs/xxx/reburn"),
        ("PATCH", "/api/jobs/xxx/cues"),
        ("PATCH", "/api/jobs/xxx/style"),
        ("GET", "/api/jobs/xxx/files/srt"),
        ("DELETE", "/api/jobs/xxx"),
    ],
)
def test_api_requires_token(client: TestClient, method: str, path: str) -> None:
    r = client.request(method, path)
    assert r.status_code == 401
    assert r.json() == {"detail": "認証が必要です"}


def test_pages_do_not_require_token(client: TestClient) -> None:
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_token_accepted_in_query_and_bearer(client: TestClient) -> None:
    assert client.get(f"/api/health?token={TOKEN}").status_code == 200
    r = client.get("/api/health", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200


def test_bad_host_is_rejected(client: TestClient) -> None:
    r = client.get("/api/health", headers={**auth(), "Host": "evil.example.com"})
    assert r.status_code == 403


# --- エラー形状 -----------------------------------------------------------


def test_error_shape_is_detail(client: TestClient) -> None:
    r = client.get("/api/jobs/unknown", headers=auth())
    assert r.status_code == 404
    assert r.json() == {"detail": "ジョブが見つかりません"}


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/jobs/unknown"),
        ("DELETE", "/api/jobs/unknown"),
        ("POST", "/api/jobs/unknown/cancel"),
        ("POST", "/api/jobs/unknown/retry"),
        ("POST", "/api/jobs/unknown/reburn"),
        ("PATCH", "/api/jobs/unknown/cues"),
        ("PATCH", "/api/jobs/unknown/style"),
        ("GET", "/api/jobs/unknown/files/srt"),
    ],
)
def test_unknown_job_is_404(
    client: TestClient, method: str, path: str
) -> None:
    r = client.request(method, path, json={} if method == "PATCH" else None, headers=auth())
    assert r.status_code == 404, r.text


def test_content_length_limit(client: TestClient, sample_mp4: Path) -> None:
    with sample_mp4.open("rb") as fh:
        r = client.post(
            "/api/jobs",
            files={"file": (sample_mp4.name, fh, "video/mp4")},
            headers={**auth(), "Content-Length": str(10**12)},
        )
    assert r.status_code == 413


def test_unsupported_suffix(client: TestClient, tmp_path: Path) -> None:
    bad = tmp_path / "x.txt"
    bad.write_text("hello", encoding="utf-8")
    with bad.open("rb") as fh:
        r = client.post(
            "/api/jobs",
            files={"file": (bad.name, fh, "text/plain")},
            headers=auth(),
        )
    assert r.status_code == 415


# --- 正常系 --------------------------------------------------------------


def create_finished_job(client: TestClient, sample_mp4: Path) -> dict:
    with sample_mp4.open("rb") as fh:
        r = client.post(
            "/api/jobs",
            files={"file": (sample_mp4.name, fh, "video/mp4")},
            data={"formats": "srt,vtt"},
            headers=auth(),
        )
    assert r.status_code == 202, r.text
    assert set(r.json()) == {"id"}
    job_id = r.json()["id"]

    deadline = time.time() + 10
    while time.time() < deadline:
        body = client.get(f"/api/jobs/{job_id}", headers=auth()).json()
        if body["status"] in ("done", "error", "cancelled"):
            return body
        time.sleep(0.05)
    raise AssertionError("ジョブが終わりません")


def test_files_are_downloadable(client: TestClient, sample_mp4: Path) -> None:
    job = create_finished_job(client, sample_mp4)
    for key in ("srt", "vtt", "ass", "source"):
        assert key in job["files"], f"{key} がありません"
        r = client.get(job["files"][key], headers=auth())
        assert r.status_code == 200
        assert "attachment" in r.headers.get("content-disposition", "")


def test_create_cancel_retry_delete_flow(client: TestClient, sample_mp4: Path) -> None:
    job = create_finished_job(client, sample_mp4)
    job_id = job["id"]

    r = client.post(f"/api/jobs/{job_id}/cancel", headers=auth())
    assert r.status_code == 200
    assert set(r.json()) == {"cancelled", "status"}

    r = client.post(f"/api/jobs/{job_id}/retry", headers=auth())
    assert r.status_code == 202
    assert set(r.json()) == {"id"}

    r = client.delete(f"/api/jobs/{job_id}", headers=auth())
    assert r.status_code == 200
    assert r.json() == {"deleted": job_id}


def test_edit_and_reburn_flow(client: TestClient, sample_mp4: Path) -> None:
    job = create_finished_job(client, sample_mp4)
    job_id = job["id"]

    r = client.patch(
        f"/api/jobs/{job_id}/cues",
        json={"cues": [{"start": 0.0, "end": 1.0, "lines": ["編集"]}]},
        headers=auth(),
    )
    assert r.status_code == 200
    assert r.json()["cues"][0]["lines"] == ["編集"]

    r = client.patch(
        f"/api/jobs/{job_id}/style", json={"position": "top"}, headers=auth()
    )
    assert r.status_code == 200
    assert r.json()["layout"]["alignment"] == 8

    r = client.post(f"/api/jobs/{job_id}/reburn", headers=auth())
    assert r.status_code == 202
    assert set(r.json()) == {"id"}
