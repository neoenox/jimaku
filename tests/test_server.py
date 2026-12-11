"""Web API / ジョブ管理のテスト。"""

from __future__ import annotations

import secrets
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response

import jimaku.jobs.runner as runner_mod
from jimaku.fonts import font_em_ratio, resolve_font
from jimaku.jobs import JobStore, QueueFull
from jimaku.pipeline import RunOptions
from jimaku.server import create_app

from .conftest import fake_run_result

# 実行ごとに変わるダミー値 (実運用の秘密ではない)
TOKEN = secrets.token_urlsafe(12)
HOSTS = ["testserver"]


@pytest.fixture
def outdir(tmp_path: Path) -> Path:
    return tmp_path / "outputs"


@pytest.fixture
def client(outdir: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """run_video を差し替えたクライアント (認証あり)。"""
    monkeypatch.setattr(
        runner_mod,
        "run_video",
        lambda source, opts, progress=None: fake_run_result(
            source, (opts.formats if opts else ["srt"])
        ),
    )
    app = create_app(outdir=outdir, token=TOKEN, extra_hosts=HOSTS, max_queue=4)
    return TestClient(app)


@pytest.fixture
def open_client(outdir: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """トークン無し (ループバック想定) のクライアント。"""
    monkeypatch.setattr(
        runner_mod,
        "run_video",
        lambda source, opts, progress=None: fake_run_result(
            source, (opts.formats if opts else ["srt"])
        ),
    )
    app = create_app(outdir=outdir, extra_hosts=HOSTS)
    return TestClient(app)


def auth() -> dict[str, str]:
    return {"X-Jimaku-Token": TOKEN}


def wait_done(client: TestClient, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/jobs/{job_id}", headers=auth()).json()
        if body["status"] in ("done", "error", "cancelled"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"ジョブが終わりません: {body}")


def upload(client: TestClient, path: Path, **fields) -> Response:
    data = {"model": "small", "formats": "srt,vtt"}
    data.update({k: str(v) for k, v in fields.items()})
    with path.open("rb") as fh:
        return client.post(
            "/api/jobs",
            files={"file": (path.name, fh, "video/mp4")},
            data=data,
            headers=auth(),
        )


# --- 認証 / Host ---------------------------------------------------------


def test_health_requires_token_when_configured(client: TestClient) -> None:
    assert client.get("/api/health").status_code == 401
    assert client.get("/api/health", headers=auth()).status_code == 200


def test_wrong_token_is_rejected(client: TestClient) -> None:
    r = client.get("/api/health", headers={"X-Jimaku-Token": "wrong"})
    assert r.status_code == 401


def test_token_can_be_passed_in_query(client: TestClient) -> None:
    assert client.get(f"/api/health?token={TOKEN}").status_code == 200


def test_unknown_host_is_rejected(open_client: TestClient) -> None:
    r = open_client.get("/api/health", headers={"Host": "evil.example.com"})
    assert r.status_code == 403


def test_allowed_host_passes(open_client: TestClient) -> None:
    assert open_client.get("/api/health", headers={"Host": "testserver"}).status_code == 200


def test_ip_literal_host_passes(open_client: TestClient) -> None:
    assert open_client.get("/api/health", headers={"Host": "192.168.1.20"}).status_code == 200


def test_no_token_mode_allows_local(open_client: TestClient) -> None:
    assert open_client.get("/api/health").status_code == 200


# --- アップロード --------------------------------------------------------


def test_upload_and_complete(client: TestClient, sample_mp4: Path) -> None:
    r = upload(client, sample_mp4)
    assert r.status_code == 202, r.text
    job = wait_done(client, r.json()["id"])
    assert job["status"] == "done"
    assert job["stats"]["cues"] == 2
    assert "source" in job["files"], "プレビュー用に元動画が配信されること"

    dl = client.get(job["files"]["srt"], headers=auth())
    assert dl.status_code == 200
    assert "ダミー" in dl.text


def test_upload_rejects_unknown_extension(
    client: TestClient, tmp_path: Path
) -> None:
    bad = tmp_path / "evil.exe"
    bad.write_bytes(b"MZ")
    r = upload(client, bad)
    assert r.status_code == 415


def test_upload_rejects_bad_content_length(
    client: TestClient, sample_mp4: Path
) -> None:
    with sample_mp4.open("rb") as fh:
        r = client.post(
            "/api/jobs",
            files={"file": (sample_mp4.name, fh, "video/mp4")},
            headers={**auth(), "Content-Length": str(10**12)},
        )
    assert r.status_code == 413


def test_queue_full_returns_429(outdir: Path, monkeypatch: pytest.MonkeyPatch, sample_mp4: Path) -> None:
    monkeypatch.setattr(
        runner_mod, "run_video", lambda *a, **k: fake_run_result(sample_mp4, ["srt"])
    )
    app = create_app(outdir=outdir, extra_hosts=HOSTS, max_queue=0)
    c = TestClient(app)
    r = upload(c, sample_mp4)
    assert r.status_code == 429


def test_cancel_running_job(client: TestClient, sample_mp4: Path) -> None:
    r = upload(client, sample_mp4)
    job_id = r.json()["id"]
    wait_done(client, job_id)
    # 完了後のキャンセルは false を返す (状態は変えない)
    c = client.post(f"/api/jobs/{job_id}/cancel", headers=auth())
    assert c.status_code == 200
    assert c.json()["cancelled"] is False


def test_retry_requires_source(client: TestClient, sample_mp4: Path) -> None:
    job_id = upload(client, sample_mp4).json()["id"]
    wait_done(client, job_id)
    r = client.post(f"/api/jobs/{job_id}/retry", headers=auth())
    assert r.status_code == 202
    assert wait_done(client, job_id)["status"] == "done"


def test_retry_unknown_job(client: TestClient) -> None:
    assert client.post("/api/jobs/nope/retry", headers=auth()).status_code == 404


# --- 字幕の修正 ----------------------------------------------------------


def test_patch_cues_rewrites_subtitle_files(
    client: TestClient, sample_mp4: Path
) -> None:
    job_id = upload(client, sample_mp4, formats="srt").json()["id"]
    job = wait_done(client, job_id)

    cues = [
        {"start": 0.0, "end": 1.0, "lines": ["修正しました。"]},
        {"start": 1.2, "end": 2.0, "lines": ["2行目", "です。"]},
    ]
    r = client.patch(f"/api/jobs/{job_id}/cues", json={"cues": cues}, headers=auth())
    assert r.status_code == 200, r.text

    body = r.json()
    assert body["cues"][0]["lines"] == ["修正しました。"]
    assert body["stats"]["cues"] == 2
    srt = client.get(job["files"]["srt"], headers=auth()).text
    assert "修正しました。" in srt
    assert "2行目" in srt


@pytest.mark.parametrize(
    "cues",
    [
        [],
        [{"start": 1.0, "end": 0.5, "lines": ["x"]}],
        [{"start": 0.0, "end": 1.0, "lines": []}],
        [{"start": -1.0, "end": 1.0, "lines": ["x"]}],
    ],
)
def test_patch_cues_rejects_invalid(
    client: TestClient, sample_mp4: Path, cues: list
) -> None:
    job_id = upload(client, sample_mp4).json()["id"]
    wait_done(client, job_id)
    r = client.patch(f"/api/jobs/{job_id}/cues", json={"cues": cues}, headers=auth())
    assert r.status_code == 400


# --- 削除 / 整理 ---------------------------------------------------------


def test_delete_job_removes_files(client: TestClient, sample_mp4: Path) -> None:
    job_id = upload(client, sample_mp4).json()["id"]
    wait_done(client, job_id)
    workdir = client.app.state.store.root / job_id
    assert workdir.is_dir()

    r = client.delete(f"/api/jobs/{job_id}", headers=auth())
    assert r.status_code == 200
    assert client.get(f"/api/jobs/{job_id}", headers=auth()).status_code == 404
    assert not workdir.exists(), "作業ディレクトリも削除されること"


def test_jobstore_prunes_finished_jobs(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs", keep_jobs=2, ttl_seconds=3600)
    ids = []
    for i in range(4):
        job = store.create(f"v{i}.mp4")
        (job.workdir / "x.txt").write_text("x", encoding="utf-8")
        job.status = "done"
        job.updated = time.time() - (10 - i)
        ids.append(job.id)

    store.prune()
    remaining = [j.id for j in store.list()]
    assert len(remaining) == 2
    assert remaining == list(reversed(ids[-2:]))
    for job_id in ids[:-2]:
        assert not (tmp_path / "jobs" / job_id).exists()


def test_jobstore_never_prunes_running_jobs(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs", keep_jobs=1, ttl_seconds=3600)
    running = store.create("running.mp4")
    old = store.create("old.mp4")
    new = store.create("new.mp4")
    running.status = "running"
    old.status = "done"
    new.status = "done"
    store.prune()
    assert store.get(running.id) is not None, "実行中は絶対に消さない"
    assert store.get(old.id) is None
    assert store.get(new.id) is not None


def test_jobstore_prunes_by_ttl(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs", keep_jobs=100, ttl_seconds=60)
    old = store.create("old.mp4")
    old.status = "done"
    old.updated = time.time() - 3600
    fresh = store.create("fresh.mp4")
    fresh.status = "done"
    store.prune()
    assert store.get(old.id) is None
    assert store.get(fresh.id) is not None


def test_jobstore_submit_rejects_when_full(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path / "jobs", max_queue=1)
    monkeypatch.setattr(store, "_ensure_worker", lambda: None)
    src = tmp_path / "s.mp4"
    src.write_bytes(b"x")

    job1 = store.create("1.mp4")
    store.submit(job1, RunOptions(), src)
    job2 = store.create("2.mp4")
    with pytest.raises(QueueFull):
        store.submit(job2, RunOptions(), src)


def test_download_rejects_unknown_key(client: TestClient, sample_mp4: Path) -> None:
    job_id = upload(client, sample_mp4).json()["id"]
    wait_done(client, job_id)
    r = client.get(f"/api/jobs/{job_id}/files/nope", headers=auth())
    assert r.status_code == 404


def test_patch_cues_rejects_malformed_json(
    client: TestClient, sample_mp4: Path
) -> None:
    job_id = upload(client, sample_mp4).json()["id"]
    wait_done(client, job_id)
    r = client.patch(
        f"/api/jobs/{job_id}/cues",
        content=b"not json",
        headers={**auth(), "Content-Type": "application/json"},
    )
    assert r.status_code == 400


def test_patch_cues_rejects_non_utf8(client: TestClient, sample_mp4: Path) -> None:
    job_id = upload(client, sample_mp4).json()["id"]
    wait_done(client, job_id)
    r = client.patch(
        f"/api/jobs/{job_id}/cues",
        content=b'{"cues":[{"start":0,"end":1,"lines":["\xff\xfe"]}]}',
        headers={**auth(), "Content-Type": "application/json"},
    )
    assert r.status_code == 400


def test_static_assets_are_reachable_without_token(client: TestClient) -> None:
    """<script src> はヘッダを付けられないので, 画面の器は認証不要にする。"""
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/app.css").status_code == 200


def test_api_still_requires_token(client: TestClient) -> None:
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/jobs", headers=auth()).status_code == 200


# --- スタイル ------------------------------------------------------------


def test_upload_accepts_style_json(client: TestClient, sample_mp4: Path) -> None:
    import json as _json

    style_json = _json.dumps(
        {
            "fontSizePx": 72,
            "primary": "#ff0000",
            "outlinePx": 4,
            "position": "top",
            "bold": True,
        }
    )
    r = upload(client, sample_mp4, style_json=style_json)
    assert r.status_code == 202, r.text
    job = wait_done(client, r.json()["id"])

    style = job["style"]
    assert style["fontSizePx"] == 72
    assert style["primary"].lower().startswith("#ff0000")
    assert style["position"] == "top"
    assert style["bold"] is True

    lay = job["layout"]
    # fontSizePx は「見える文字サイズ」。ASS の Fontsize は校正係数で割り戻す
    ratio = font_em_ratio(resolve_font(job["style"]["font"]))
    assert lay["fontSize"] == round(360 * 72 / ratio / 1080)
    assert lay["emSize"] == pytest.approx(72 * 360 / 1080, abs=0.5)
    assert lay["alignment"] == 8  # top


def test_upload_rejects_broken_style_json(client: TestClient, sample_mp4: Path) -> None:
    r = upload(client, sample_mp4, style_json="{not json")
    assert r.status_code == 400


def test_upload_rejects_bad_color(client: TestClient, sample_mp4: Path) -> None:
    r = upload(client, sample_mp4, style_json='{"primary": "red"}')
    assert r.status_code == 400


def test_patch_style_returns_new_layout(client: TestClient, sample_mp4: Path) -> None:
    job_id = upload(client, sample_mp4).json()["id"]
    wait_done(client, job_id)

    r = client.patch(
        f"/api/jobs/{job_id}/style",
        json={"position": "top", "outlinePx": 6, "fontSizePx": 40, "primary": "#00ff00"},
        headers=auth(),
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["style"]["position"] == "top"
    assert body["layout"]["alignment"] == 8
    assert body["layout"]["outline"] == pytest.approx(6 * 360 / 1080, abs=0.01)
    assert body["style"]["primary"].lower().startswith("#00ff00")


def test_patch_style_unknown_job(client: TestClient) -> None:
    r = client.patch("/api/jobs/nope/style", json={"position": "top"}, headers=auth())
    assert r.status_code == 404


def test_patch_style_rejects_invalid_color(client: TestClient, sample_mp4: Path) -> None:
    job_id = upload(client, sample_mp4).json()["id"]
    wait_done(client, job_id)
    r = client.patch(
        f"/api/jobs/{job_id}/style", json={"primary": "not-a-color"}, headers=auth()
    )
    assert r.status_code == 400


def test_reburn_uses_current_style(
    client: TestClient, sample_mp4: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """焼き直しは, 現在のスタイルと編集後の字幕を使う。"""
    job_id = upload(client, sample_mp4).json()["id"]
    wait_done(client, job_id)

    client.patch(
        f"/api/jobs/{job_id}/style", json={"position": "top"}, headers=auth()
    )
    client.patch(
        f"/api/jobs/{job_id}/cues",
        json={"cues": [{"start": 0.0, "end": 1.0, "lines": ["焼き直し"]}]},
        headers=auth(),
    )

    seen: dict = {}

    def fake_reburn(source, cues, *, out, width, height, style=None, **kw):
        seen.update(
            {
                "cues": [(c.start, c.end, c.lines) for c in cues],
                "style": style,
                "width": width,
                "height": height,
            }
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"fake")
        return out

    monkeypatch.setattr(runner_mod, "reburn_video", fake_reburn)

    r = client.post(f"/api/jobs/{job_id}/reburn", headers=auth())
    assert r.status_code == 202, r.text
    job = wait_done(client, job_id)

    assert job["mode"] == "burn"
    assert seen["cues"] == [(0.0, 1.0, ["焼き直し"])]
    assert seen["style"].position == "top"
    assert seen["width"] == 640 and seen["height"] == 360
    assert job["stats"]["hardsub_stale"] is False
    assert "hardsub" in job["files"]


def test_reburn_requires_previous_run(client: TestClient) -> None:
    assert client.post("/api/jobs/nope/reburn", headers=auth()).status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        {"fontSizePx": "abc"},
        {"marginPx": ["1"]},
        {"bold": "maybe"},
        {"borderStyle": "box"},
    ],
)
def test_patch_style_rejects_non_numeric(
    client: TestClient, sample_mp4: Path, payload: dict
) -> None:
    """数値でない値が来ても 500 にならず 400 になること。"""
    job_id = upload(client, sample_mp4).json()["id"]
    wait_done(client, job_id)
    r = client.patch(f"/api/jobs/{job_id}/style", json=payload, headers=auth())
    assert r.status_code == 400, r.text


def test_patch_style_null_means_unchanged(client: TestClient, sample_mp4: Path) -> None:
    """null は「変更しない」として扱う (部分更新のため)。"""
    job_id = upload(client, sample_mp4).json()["id"]
    before = wait_done(client, job_id)["style"]
    r = client.patch(
        f"/api/jobs/{job_id}/style",
        json={"outlinePx": None, "fontSizePx": 64},
        headers=auth(),
    )
    assert r.status_code == 200, r.text
    after = r.json()["style"]
    assert after["outlinePx"] == before["outlinePx"]
    assert after["fontSizePx"] == 64


def test_retry_after_reburn_keeps_cues(
    client: TestClient, sample_mp4: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """焼き直しの再試行でも字幕を失わないこと (以前は必ず失敗していた)。"""
    job_id = upload(client, sample_mp4).json()["id"]
    wait_done(client, job_id)
    client.patch(
        f"/api/jobs/{job_id}/cues",
        json={"cues": [{"start": 0.0, "end": 1.0, "lines": ["残ってほしい"]}]},
        headers=auth(),
    )

    def fake_reburn(source, cues, *, out, **kw):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"fake")
        return out

    monkeypatch.setattr(runner_mod, "reburn_video", fake_reburn)

    assert client.post(f"/api/jobs/{job_id}/reburn", headers=auth()).status_code == 202
    job = wait_done(client, job_id)
    assert job["mode"] == "burn"
    assert job["stats"]["hardsub_stale"] is False

    # 焼き直しをもう一度やり直す
    assert client.post(f"/api/jobs/{job_id}/retry", headers=auth()).status_code == 202
    job = wait_done(client, job_id)
    assert job["status"] == "done", job.get("error")
    assert job["cues"][0]["lines"] == ["残ってほしい"]
    assert "hardsub" in job["files"]
