"""ジョブの状態遷移と並行操作のテスト。

「どの状態でどの操作を受け付けるか」を表として固定する。
実行中の操作は, 実際に走っているジョブに対して検証する。
"""

from __future__ import annotations

import secrets
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import jimaku.jobs.runner as runner_mod
from jimaku.jobs import JobStore, QueueFull
from jimaku.pipeline import CancelledError, RunOptions
from jimaku.server import create_app

from .conftest import fake_run_result

TOKEN = secrets.token_urlsafe(12)
HOSTS = ["testserver"]


def auth() -> dict[str, str]:
    return {"X-Jimaku-Token": TOKEN}


@pytest.fixture
def gate() -> dict:
    """実行を止めておくためのゲート。"""
    return {"entered": threading.Event(), "release": threading.Event()}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate: dict) -> TestClient:
    def slow_run(source, opts, progress=None):
        # 実行中であることを観測できるようにする
        gate["entered"].set()
        gate["release"].wait(timeout=30)
        # 本物の run_video と同じく, 中断要求があれば CancelledError で抜ける
        if opts is not None and opts.cancel_event is not None and opts.cancel_event.is_set():
            raise CancelledError("中断しました")
        return fake_run_result(source, (opts.formats if opts else ["srt"]))

    monkeypatch.setattr(runner_mod, "run_video", slow_run)
    monkeypatch.setattr(
        runner_mod,
        "reburn_video",
        lambda source, cues, *, out, **kw: (
            gate["entered"].set(),
            gate["release"].wait(timeout=30),
            out.parent.mkdir(parents=True, exist_ok=True),
            out.write_bytes(b"x"),
            out,
        )[-1],
    )
    app = create_app(outdir=tmp_path / "outputs", token=TOKEN, extra_hosts=HOSTS)
    return TestClient(app)


def start_job(client: TestClient, sample_mp4: Path, gate: dict, **fields) -> str:
    data = {"formats": "srt"}
    data.update(fields)
    with sample_mp4.open("rb") as fh:
        r = client.post(
            "/api/jobs",
            files={"file": (sample_mp4.name, fh, "video/mp4")},
            data=data,
            headers=auth(),
        )
    assert r.status_code == 202, r.text
    job_id = r.json()["id"]
    # 実際に走り始めるまで待つ
    assert gate["entered"].wait(timeout=10), "ジョブが開始されませんでした"
    return job_id


def wait_status(client: TestClient, job_id: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}", headers=auth()).json()
        if job["status"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"状態が変わりません: {job}")


@pytest.fixture
def running_job(client: TestClient, sample_mp4: Path, gate: dict):
    job_id = start_job(client, sample_mp4, gate)
    yield job_id
    gate["release"].set()


# --- 実行中の操作 ---------------------------------------------------------


def test_retry_while_running_is_rejected(client: TestClient, running_job: str) -> None:
    """実行中の再試行は受け付けない (二重実行と状態破壊を防ぐ)。"""
    r = client.post(f"/api/jobs/{running_job}/retry", headers=auth())
    assert r.status_code == 409, r.text


def test_reburn_while_running_is_rejected(client: TestClient, running_job: str) -> None:
    r = client.post(f"/api/jobs/{running_job}/reburn", headers=auth())
    assert r.status_code == 409, r.text


def test_edit_cues_while_running_is_rejected(
    client: TestClient, running_job: str
) -> None:
    r = client.patch(
        f"/api/jobs/{running_job}/cues",
        json={"cues": [{"start": 0.0, "end": 1.0, "lines": ["x"]}]},
        headers=auth(),
    )
    assert r.status_code == 409, r.text


def test_edit_style_while_running_is_rejected(
    client: TestClient, running_job: str
) -> None:
    r = client.patch(
        f"/api/jobs/{running_job}/style", json={"position": "top"}, headers=auth()
    )
    assert r.status_code == 409, r.text


def test_download_while_running_is_rejected(client: TestClient, running_job: str) -> None:
    r = client.get(f"/api/jobs/{running_job}/files/srt", headers=auth())
    assert r.status_code == 409, r.text


def test_cancel_while_running_returns_true(
    client: TestClient, running_job: str, gate: dict
) -> None:
    r = client.post(f"/api/jobs/{running_job}/cancel", headers=auth())
    assert r.status_code == 200
    assert r.json()["cancelled"] is True
    gate["release"].set()
    job = wait_status(client, running_job)
    assert job["status"] == "cancelled", job


def test_cancel_queued_job_is_immediate(
    client: TestClient, sample_mp4: Path, gate: dict
) -> None:
    """先頭が実行中でも, 待機中のジョブは即座に取消できる。"""
    first = start_job(client, sample_mp4, gate)
    with sample_mp4.open("rb") as fh:
        r = client.post(
            "/api/jobs",
            files={"file": (sample_mp4.name, fh, "video/mp4")},
            data={"formats": "srt"},
            headers=auth(),
        )
    second = r.json()["id"]

    r = client.post(f"/api/jobs/{second}/cancel", headers=auth())
    assert r.status_code == 200
    assert r.json() == {"cancelled": True, "status": "cancelled"}

    gate["release"].set()
    wait_status(client, first)
    assert client.get(f"/api/jobs/{second}", headers=auth()).json()["status"] == "cancelled"


# --- 完了後の操作の組み合わせ ---------------------------------------------


def test_retry_after_cancel_runs_again(client: TestClient, sample_mp4: Path, gate: dict) -> None:
    job_id = start_job(client, sample_mp4, gate)
    client.post(f"/api/jobs/{job_id}/cancel", headers=auth())
    gate["release"].set()
    assert wait_status(client, job_id)["status"] == "cancelled"

    r = client.post(f"/api/jobs/{job_id}/retry", headers=auth())
    assert r.status_code == 202, r.text
    job = wait_status(client, job_id)
    assert job["status"] == "done", job.get("error")


def test_cannot_queue_the_same_job_twice(
    client: TestClient, sample_mp4: Path, gate: dict
) -> None:
    """同じジョブが同時に2回キューに入らないこと。"""
    job_id = start_job(client, sample_mp4, gate)
    gate["release"].set()
    assert wait_status(client, job_id)["status"] == "done"

    # ゲートを張り直して「実行中」の状態を確実に作る
    gate["entered"].clear()
    gate["release"].clear()

    first = client.post(f"/api/jobs/{job_id}/retry", headers=auth())
    assert first.status_code == 202, first.text
    assert gate["entered"].wait(timeout=10), "再実行が始まりませんでした"

    # 実行中にさらにもう一度 -> 二重にキューへ入れない
    second = client.post(f"/api/jobs/{job_id}/retry", headers=auth())
    assert second.status_code in (409, 429), second.text

    gate["release"].set()
    assert wait_status(client, job_id)["status"] == "done"


def test_delete_while_running_cancels_and_removes(
    client: TestClient, running_job: str, gate: dict
) -> None:
    r = client.delete(f"/api/jobs/{running_job}", headers=auth())
    assert r.status_code == 200
    assert client.get(f"/api/jobs/{running_job}", headers=auth()).status_code == 404
    gate["release"].set()


def test_delete_twice_is_404(client: TestClient, sample_mp4: Path, gate: dict) -> None:
    job_id = start_job(client, sample_mp4, gate)
    gate["release"].set()
    wait_status(client, job_id)
    assert client.delete(f"/api/jobs/{job_id}", headers=auth()).status_code == 200
    assert client.delete(f"/api/jobs/{job_id}", headers=auth()).status_code == 404


# --- 削除とワーカーの競合 (Issue #1) -------------------------------------


def test_delete_while_running_defers_file_removal(
    client: TestClient, sample_mp4: Path, gate: dict
) -> None:
    """実行中の DELETE は即座にファイルを消さない。

    ワーカーが同じ作業ディレクトリへ書き込んでいる最中に rmtree すると,
    入力の読み取り中に消えたり, 削除後に出力が作り直されたりする。
    """
    job_id = start_job(client, sample_mp4, gate)
    job = client.app.state.store.get(job_id)
    assert job is not None
    workdir = job.workdir
    assert workdir.is_dir()

    r = client.delete(f"/api/jobs/{job_id}", headers=auth())
    assert r.status_code == 200

    # API からは即座に見えなくなる
    assert client.get(f"/api/jobs/{job_id}", headers=auth()).status_code == 404
    # しかしワーカーが動いている間はディレクトリを消さない
    assert workdir.is_dir(), "実行中に作業ディレクトリが消されています"

    gate["release"].set()
    deadline = time.time() + 15
    while time.time() < deadline and workdir.exists():
        time.sleep(0.05)
    assert not workdir.exists(), "実行後に作業ディレクトリが残っています"


def test_delete_does_not_recreate_output_after_removal(
    client: TestClient, sample_mp4: Path, gate: dict
) -> None:
    """削除後に出力ディレクトリが再作成されないこと。"""
    job_id = start_job(client, sample_mp4, gate)
    root = client.app.state.store.root
    client.delete(f"/api/jobs/{job_id}", headers=auth())
    gate["release"].set()

    deadline = time.time() + 15
    while time.time() < deadline:
        job = client.app.state.store.get(job_id)
        if job is None:
            break
        time.sleep(0.05)
    time.sleep(0.3)
    assert not (root / job_id).exists(), "削除後に出力先が再作成されています"


def test_delete_queued_job_never_runs(
    client: TestClient, sample_mp4: Path, gate: dict
) -> None:
    """待機中に削除されたジョブはワーカーに実行されない。"""
    first = start_job(client, sample_mp4, gate)
    with sample_mp4.open("rb") as fh:
        r = client.post(
            "/api/jobs",
            files={"file": (sample_mp4.name, fh, "video/mp4")},
            data={"formats": "srt"},
            headers=auth(),
        )
    second = r.json()["id"]
    second_dir = client.app.state.store.root / second

    assert client.delete(f"/api/jobs/{second}", headers=auth()).status_code == 200
    gate["release"].set()
    wait_status(client, first)

    time.sleep(0.3)
    assert not second_dir.exists()


def test_delete_failure_keeps_job_state(
    client: TestClient, sample_mp4: Path, gate: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ファイル削除に失敗しても, ジョブの状態を失わない。"""
    job_id = start_job(client, sample_mp4, gate)
    gate["release"].set()
    wait_status(client, job_id)

    import jimaku.jobs.store as store_mod

    def boom(path):
        raise OSError("使用中です")

    monkeypatch.setattr(store_mod.shutil, "rmtree", boom)
    client.delete(f"/api/jobs/{job_id}", headers=auth())

    # 消せなかったのでジョブは残っている (状態を失わない)
    assert client.app.state.store.get(job_id) is not None


# --- Issue #10: キュー満杯時の retry が成果物を壊さない ---------------------


def _completed_job(store, *, mode: str = "full"):
    job = store.create("done.mp4")
    src = job.workdir / "done.mp4"
    src.write_text("source", encoding="utf-8")
    srt = job.workdir / "done.srt"
    srt.write_text("字幕データ", encoding="utf-8")
    job.options = RunOptions()
    job.source = src
    job.mode = mode
    job.status = "done"
    job.cues = [{"start": 0.0, "end": 1.0, "lines": ["字幕"]}]
    job.stats = {"cues": 1, "width": 640, "height": 360}
    job.paths = {"srt": srt, "source": src}
    if mode == "burn":
        hardsub = job.workdir / "done.hardsub.mp4"
        hardsub.write_bytes(b"video")
        job.paths = {"srt": srt, "hardsub": hardsub, "source": src}
        job.stats["hardsub_stale"] = False
    job.files = job.file_urls()
    return job


def _fill_queue(store, monkeypatch: pytest.MonkeyPatch, src: Path) -> None:
    # ワーカーを止めて, キューに溜まったままにする
    monkeypatch.setattr(store, "_ensure_worker", lambda: None)
    waiting = store.create("waiting.mp4")
    store.submit(waiting, RunOptions(), src)
    assert store.queue_size() == store.max_queue


def test_retry_when_queue_full_keeps_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """キュー満杯で retry が拒否されるとき, 成果物と状態を一切変更しない。"""
    store = JobStore(tmp_path / "jobs", max_queue=1)
    job = _completed_job(store)
    paths_before = dict(job.paths)
    files_before = dict(job.files)
    cues_before = list(job.cues)
    stats_before = dict(job.stats)

    _fill_queue(store, monkeypatch, job.source)
    with pytest.raises(QueueFull):
        store.retry(job.id)

    assert job.paths == paths_before
    assert job.files == files_before
    assert job.cues == cues_before
    assert job.stats == stats_before
    assert job.status == "done"
    assert (job.workdir / "done.srt").read_text(encoding="utf-8") == "字幕データ"


def test_retry_when_queue_full_keeps_hardsub_in_burn_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """焼き直しモードでも, 拒否時に hardsub を消さない。"""
    store = JobStore(tmp_path / "jobs", max_queue=1)
    job = _completed_job(store, mode="burn")
    hardsub = job.paths["hardsub"]
    _fill_queue(store, monkeypatch, job.source)

    with pytest.raises(QueueFull):
        store.retry(job.id)

    assert hardsub.is_file(), "hardsub が消えています"
    assert "hardsub" in job.paths
    assert job.status == "done"
