"""外部レビュー (2026-12) で指摘された不変条件の回帰テスト。

各テストは「レビューで破綻すると指摘された操作順序」をそのまま再現する。
"""

from __future__ import annotations

import secrets
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import jimaku.jobs.runner as runner_mod
from jimaku.cue import (
    Cue,
    CueOptions,
    Word,
    build_cues,
    clean_words,
    merge_short_cues,
)
from jimaku.server import create_app
from jimaku.services.subtitle_service import SubtitleService
from jimaku.subtitle import SubtitleStyle

from .conftest import fake_run_result

TOKEN = secrets.token_urlsafe(12)
HOSTS = ["testserver"]


def auth() -> dict[str, str]:
    return {"X-Jimaku-Token": TOKEN}


def w(text: str, start: float, end: float) -> Word:
    return Word(text=text, start=start, end=end)


# --- 1. 字幕の非重複 (最低表示の補正が重なりを作る) -----------------------


def test_minimum_display_never_breaks_non_overlap() -> None:
    """次がすぐ始まる場合, 0.12 秒の下限で重なってはいけない。

    結合で消えないよう, 幅の広いキューを直接 _apply_ends に渡して検証する。
    """
    from jimaku.cue import _apply_ends

    cues = [
        Cue(start=1.00, end=1.01, lines=["あ" * 20]),
        Cue(start=1.01, end=1.20, lines=["い" * 20]),
    ]
    _apply_ends(cues, CueOptions(min_duration=1.0).normalized())
    assert cues[0].end <= cues[1].start + 1e-9, (
        f"重なっています: {cues[0].start:.2f}-{cues[0].end:.2f} / "
        f"{cues[1].start:.2f}-{cues[1].end:.2f}"
    )
    assert cues[0].end >= cues[0].start


# --- 2. 正当な繰り返し発話を消さない --------------------------------------


def test_legit_repetition_is_kept() -> None:
    """「私は、私は」のような言い直しを hallucination として消さない。"""
    words = [
        w("私", 0.00, 0.15),
        w("は", 0.15, 0.20),
        w("、", 0.20, 0.25),
        w("私", 0.30, 0.45),
        w("は", 0.45, 0.50),
        w("、", 0.50, 0.55),
        w("反", 0.60, 0.75),
        w("対", 0.75, 0.90),
        w("で", 0.90, 0.95),
        w("す", 0.95, 1.00),
    ]
    cleaned = clean_words(words)
    text = "".join(x.text for x in cleaned)
    assert text.count("私は、") == 2, f"繰り返しが消えています: {text!r}"


def test_hallucination_loop_is_still_dropped() -> None:
    """同じ時刻で再生されるループは従来どおり落とす。"""
    block = [
        w("そ", 1.00, 1.10),
        w("う", 1.10, 1.20),
        w("で", 1.20, 1.30),
        w("す", 1.30, 1.40),
    ]
    repeated = [
        w("そ", 1.00, 1.10),
        w("う", 1.10, 1.20),
        w("で", 1.20, 1.30),
        w("す", 1.40, 1.50),
    ]
    cleaned = clean_words(block + repeated)
    assert "".join(x.text for x in cleaned) == "そうです"


# --- 3. tail / lead_in の下限 ---------------------------------------------


def test_negative_tail_is_clamped() -> None:
    assert CueOptions(tail=-1.0).normalized().tail >= 0.0


def test_negative_lead_in_is_clamped() -> None:
    assert CueOptions(lead_in=-1.0).normalized().lead_in >= 0.0


def test_cue_does_not_end_before_speech_with_negative_tail() -> None:
    words = [w("あ", 0.0, 2.0)]
    cues = build_cues(words, CueOptions(tail=-1.0, min_duration=1.0))
    assert cues[0].end >= 2.0 - 1e-6


# --- 4. 短字幕の結合が max_duration を超えない ----------------------------


def test_merge_short_cues_respects_max_duration() -> None:
    prev = Cue(start=0.0, end=7.0, lines=["あああああ"])
    tiny = Cue(start=7.05, end=7.30, lines=["い"])
    opts = CueOptions(max_duration=7.0, merge_short_width=3.0).normalized()
    merged = merge_short_cues([prev, tiny], opts)
    assert len(merged) == 2, "max_duration を超える結合が行われています"
    assert merged[0].duration <= 7.0 + 1e-6


# --- 5. 禁則はハード制約 --------------------------------------------------


def test_kinsoku_is_enforced_when_feasible() -> None:
    """禁則を破る分割より, 破らない分割を必ず選ぶ。"""
    from jimaku.bunsetsu import wrap_text
    from jimaku.text import NO_LINE_START, text_width

    text = "東京から大阪まで新幹線で移動する場合、だいたい二時間半かかります。"
    total = text_width(text)
    for width in (10, 12, 14, 16, 18, 20):
        lines = wrap_text(text, max_width=width, max_lines=2)
        for line in lines[1:]:
            assert line[0] not in NO_LINE_START, (
                f"幅{width}で行頭禁則違反: {lines}"
            )
        # 2行に物理的に収まる幅のときだけ, 幅の遵守も確認する
        if total <= width * 2:
            assert max(text_width(x) for x in lines) <= width + 0.5, lines


# --- 6. 文字サイズの上限が UI と一致 --------------------------------------


def test_font_size_120px_is_reachable() -> None:
    """UI の上限 120px がクランプで潰されないこと。"""
    style = SubtitleStyle(size_ratio=120 / 1080 / 0.616).normalized()
    from jimaku.fonts import font_em_ratio, resolve_font

    ratio = font_em_ratio(resolve_font(style.font))
    achieved = style.layout(1920, 1080).font_size * ratio
    assert achieved >= 119.0, f"120px を指定しても {achieved:.1f}px にしかなりません"


# --- 7. 未校正フォントを「校正済み」と扱わない ----------------------------


def test_uncalibrated_font_is_reported() -> None:
    from jimaku.fonts import is_calibrated

    # 実測して表に入れたものだけ True
    assert is_calibrated("Yu Gothic UI") is True
    assert is_calibrated("Yu Gothic") is True
    assert is_calibrated("Meiryo") is True
    assert is_calibrated("MS Gothic") is True
    assert is_calibrated("Noto Sans CJK JP") is True
    # 未測定 (実機で送りを測っていない) ものは False
    assert is_calibrated("Noto Sans JP") is False
    assert is_calibrated("BIZ UDPGothic") is False


# --- 8. 字幕編集で重複を作れない ------------------------------------------


def test_parse_cues_rejects_overlap() -> None:
    from jimaku.errors import BadRequest

    with pytest.raises(BadRequest, match="重な"):
        SubtitleService.parse_cues(
            [
                {"start": 0.0, "end": 10.0, "lines": ["前"]},
                {"start": 5.0, "end": 6.0, "lines": ["次"]},
            ]
        )


# --- 9. アップロード枠の予約 ----------------------------------------------


def test_upload_slots_are_reserved() -> None:
    from jimaku.jobs import JobStore

    store = JobStore(Path(__file__).parent / "_tmp_slots", max_upload_slots=1)
    try:
        store.reserve_upload()
        with pytest.raises(RuntimeError):
            store.reserve_upload()
        store.release_upload()
        store.reserve_upload()  # 解放後は再び取れる
        store.release_upload()
    finally:
        import shutil

        shutil.rmtree(store.root, ignore_errors=True)


# --- 10. ジョブ削除とワーカー起動の競合窓 ---------------------------------


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(
        runner_mod,
        "run_video",
        lambda source, opts, progress=None: fake_run_result(
            source, (opts.formats if opts else ["srt"])
        ),
    )
    app = create_app(outdir=tmp_path / "outputs", token=TOKEN, extra_hosts=HOSTS)
    return TestClient(app)


def test_delete_between_dequeue_and_running_is_deferred(
    client: TestClient, sample_mp4: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """キュー取り出し直後 (まだ RUNNING でない) の削除でもファイルを消さない。"""
    store = client.app.state.store
    original = store._run
    entered = threading.Event()
    release = threading.Event()

    def slow_run(job, opts, source, mode="full"):
        entered.set()
        release.wait(timeout=10)
        return original(job, opts, source, mode)

    monkeypatch.setattr(store, "_run", slow_run)

    with sample_mp4.open("rb") as fh:
        r = client.post(
            "/api/jobs",
            files={"file": (sample_mp4.name, fh, "video/mp4")},
            data={"formats": "srt"},
            headers=auth(),
        )
    job_id = r.json()["id"]
    assert entered.wait(timeout=10), "ワーカーがジョブを取り出しませんでした"

    workdir = store.root / job_id
    assert workdir.is_dir()

    assert client.delete(f"/api/jobs/{job_id}", headers=auth()).status_code == 200
    assert workdir.is_dir(), "取り出し直後の削除で作業ディレクトリが消えました"

    release.set()
    deadline = time.time() + 15
    while time.time() < deadline and workdir.exists():
        time.sleep(0.05)
    assert not workdir.exists(), "実行後に作業ディレクトリが残っています"


# --- 11. prune は削除成功後に登録を外す -----------------------------------


def test_prune_keeps_job_when_removal_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jimaku.jobs.store as store_mod
    from jimaku.jobs import JobStore

    store = JobStore(tmp_path / "jobs", keep_jobs=0, ttl_seconds=0.01)
    job = store.create("a.mp4")
    job.status = "done"
    job.updated = time.time() - 10

    monkeypatch.setattr(
        store_mod.shutil, "rmtree", lambda p: (_ for _ in ()).throw(OSError("使用中"))
    )
    store.prune()
    assert store.get(job.id) is not None, "削除に失敗したのにジョブ情報が消えています"


# --- 12. chunked アップロードでも受信量で打ち切る -------------------------


def test_body_size_limit_stops_chunked_upload() -> None:
    """Content-Length が無い (chunked) でも受信バイト数で 413 になること。"""
    import asyncio

    from jimaku.webapp.security import BodySizeLimitMiddleware

    async def app(scope, receive, send):
        # 本文を読み切ろうとする (multipart 解析に相当)
        while True:
            message = await receive()
            if message["type"] != "http.request" or not message.get("body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    sent: list[dict] = []
    chunks = [b"x" * 1024] * 20  # 20KB (上限 8KB)

    async def receive():
        if chunks:
            return {"type": "http.request", "body": chunks.pop(0), "more_body": True}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    middleware = BodySizeLimitMiddleware(app, max_bytes=8 * 1024)
    scope = {"type": "http", "method": "POST", "path": "/api/jobs", "headers": []}
    asyncio.run(middleware(scope, receive, send))

    start = next(m for m in sent if m["type"] == "http.response.start")
    assert start["status"] == 413
