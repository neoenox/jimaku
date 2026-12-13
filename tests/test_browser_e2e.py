"""ブラウザ実操作の E2E (Playwright)。

API レベルのテストでは検証できない「画面の配線」を見る。
  - アップロード → 進捗 → 結果表示
  - 字幕エディタでの修正 → 保存 → ダウンロードに反映
  - スタイル変更 → プレビューの計算値が変わる
  - BOX プリセットでプレビューに背景が描かれる

ASR は差し替えるので, モデルも ffmpeg も不要 (サーバはプロセス内で実 HTTP を立てる)。
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import uvicorn

import jimaku.jobs.runner as runner_mod
from jimaku.server import create_app

from .conftest import fake_run_result

# playwright が無い環境ではこのモジュールごとスキップする
playwright_sync = pytest.importorskip(
    "playwright.sync_api", reason="playwright が必要です"
)


@pytest.fixture(scope="module")
def browser():
    with playwright_sync.sync_playwright() as p:
        try:
            instance = p.chromium.launch()
        except (playwright_sync.Error, OSError) as exc:
            # ブラウザ未導入の環境ではスキップ
            pytest.skip(f"chromium を起動できません: {exc}")
        yield instance
        instance.close()


@pytest.fixture
def live_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """実 HTTP を立てる (ASR だけ差し替え)。"""
    monkeypatch.setattr(
        runner_mod,
        "run_video",
        lambda source, opts, progress=None: fake_run_result(
            source,
            (opts.formats if opts else ["srt"]),
            burn=bool(opts and opts.burn),
        ),
    )
    app = create_app(outdir=tmp_path / "outputs", extra_hosts=["127.0.0.1"])

    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(300):
        if server.started:
            break
        time.sleep(0.05)
    assert server.started, "サーバが起動しませんでした"
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
def page(browser):
    context = browser.new_context(viewport={"width": 1100, "height": 900})
    page = context.new_page()
    yield page
    context.close()


def upload(page, url: str, sample_mp4: Path, style: str = "standard") -> None:
    page.goto(url)
    page.wait_for_function(
        "() => document.querySelectorAll('#model option').length >= 5", timeout=15000
    )
    page.select_option("#style", style)
    page.set_input_files("#file", str(sample_mp4))
    page.wait_for_selector("#job-result:not([hidden])", timeout=20000)


# --- 画面の基本 -----------------------------------------------------------


def test_page_shows_environment_and_controls(page, live_server: str, sample_mp4: Path) -> None:
    page.goto(live_server)
    page.wait_for_function(
        "() => document.querySelectorAll('#model option').length >= 5", timeout=15000
    )
    env = page.inner_text("#env")
    assert "処理:" in env and "ffmpeg" in env
    # モデルの選択肢が入っている (JS が動いている証拠)
    assert page.locator("#model option").count() >= 5
    assert page.locator("#style option").count() >= 4


def test_upload_shows_result_and_preview(page, live_server: str, sample_mp4: Path) -> None:
    upload(page, live_server, sample_mp4)

    assert page.locator("#stats").inner_text().strip() != ""
    # プレビューに動画が読み込まれている
    assert page.eval_on_selector("#player", "el => el.getAttribute('src')") is not None
    # エディタに字幕が並ぶ
    assert page.locator(".cue-row").count() >= 1
    assert page.locator("#downloads a").count() >= 1


def test_overlay_has_computed_size(page, live_server: str, sample_mp4: Path) -> None:
    upload(page, live_server, sample_mp4)
    page.wait_for_selector("#sub-overlay span", timeout=10000)
    size = page.eval_on_selector(
        "#sub-overlay", "el => parseFloat(getComputedStyle(el).fontSize)"
    )
    assert size > 0, "プレビューの文字サイズが 0 です"


# --- 編集 → 保存 → ダウンロード -------------------------------------------


def test_edit_and_save_updates_download(page, live_server: str, sample_mp4: Path) -> None:
    upload(page, live_server, sample_mp4)

    textarea = page.locator(".cue-row .cue-text").first
    textarea.fill("ブラウザから直した字幕")
    page.click("#btn-save")
    page.wait_for_function(
        "() => document.querySelector('#save-msg').textContent.includes('保存')",
        timeout=15000,
    )

    # ダウンロード URL から SRT を取得して反映を確認する
    srt_url = page.eval_on_selector(
        "#downloads a[href*='files/srt']", "el => el.getAttribute('href')"
    )
    body = page.evaluate(
        "async (u) => (await fetch(u)).text()", srt_url
    )
    assert "ブラウザから直した字幕" in body


def test_edit_shows_up_in_preview(page, live_server: str, sample_mp4: Path) -> None:
    upload(page, live_server, sample_mp4)
    page.locator(".cue-row .cue-text").first.fill("プレビュー確認用")
    page.click("#btn-save")
    page.wait_for_function(
        "() => document.querySelector('#save-msg').textContent.includes('保存')",
        timeout=15000,
    )
    # 先頭の字幕の時刻に合わせて再生し, オーバーレイに反映されること
    page.eval_on_selector(
        "#player",
        "el => { el.currentTime = 0.2; el.dispatchEvent(new Event('timeupdate')); }",
    )
    page.wait_for_function(
        "() => document.querySelector('#sub-overlay').textContent.includes('プレビュー確認用')",
        timeout=10000,
    )


# --- スタイル -------------------------------------------------------------


def test_style_change_updates_layout_numbers(page, live_server: str, sample_mp4: Path) -> None:
    upload(page, live_server, sample_mp4)
    before = page.inner_text("#st-numbers")
    page.select_option("#st-position", "top")
    page.wait_for_function(
        "(prev) => document.querySelector('#st-numbers').textContent !== prev",
        arg=before,
        timeout=15000,
    )
    after = page.inner_text("#st-numbers")
    assert "位置 top" in after


def test_box_preset_draws_background(page, live_server: str, sample_mp4: Path) -> None:
    upload(page, live_server, sample_mp4, style="box")
    page.wait_for_selector("#sub-overlay span", timeout=10000)
    background = page.eval_on_selector(
        "#sub-overlay span", "el => getComputedStyle(el).backgroundColor"
    )
    assert background not in ("rgba(0, 0, 0, 0)", "transparent"), (
        f"BOX の背景が描かれていません: {background}"
    )
