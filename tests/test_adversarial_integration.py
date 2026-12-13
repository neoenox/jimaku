"""リリース前の敵対的な統合テスト。

「単体では通るが, 組み合わせると壊れる」ケースを狙う。
失敗したものは不具合として修正する。
"""

from __future__ import annotations

import itertools
import secrets
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import jimaku.jobs.runner as runner_mod
from jimaku.bunsetsu import chunk_bunsetsu, wrap_text
from jimaku.burn import BurnOptions, burn_in
from jimaku.cue import (
    Cue,
    CueOptions,
    Word,
    build_cues,
    clean_words,
)
from jimaku.fonts import font_em_ratio, is_calibrated, resolve_font
from jimaku.server import create_app
from jimaku.subtitle import SubtitleStyle
from jimaku.text import text_width

from .conftest import fake_run_result, requires_ffmpeg

TOKEN = secrets.token_urlsafe(12)
HOSTS = ["testserver"]
W, H = 64, 36  # 小さな動画で高速に


def auth() -> dict[str, str]:
    return {"X-Jimaku-Token": TOKEN}


def w(text: str, start: float, end: float) -> Word:
    return Word(text=text, start=start, end=end)


def per_char(text: str, start: float = 0.0, step: float = 0.12) -> list[Word]:
    return [
        w(ch, round(start + i * step, 4), round(start + (i + 1) * step, 4))
        for i, ch in enumerate(text)
    ]


# --- A. DP 分割の質 -------------------------------------------------------


def test_dp_keeps_all_characters_without_punctuation() -> None:
    """句読点なしの長文でも文字を落とさない (早口+連続同文字)。"""
    text = "ああああああああああああああああああああああああああああああああああああああ"
    words = per_char(text, step=0.02)  # 1文字 20ms の早口
    cues = build_cues(words, CueOptions(max_cue_width=24, max_line_width=12))
    assert "".join(c.text for c in cues) == text


def test_dp_does_not_alternate_long_and_short() -> None:
    """極端に長い字幕と短い字幕が交互に出ないこと。"""
    text = "この動画では字幕を自動で作る方法をわかりやすく紹介していきますので最後までご覧ください"
    words = per_char(text, step=0.1)
    cues = build_cues(words, CueOptions(max_cue_width=28, max_line_width=14))
    widths = [c.width for c in cues if c.width]
    assert len(widths) >= 2
    assert min(widths) >= 8, f"短すぎる字幕があります: {widths}"
    assert max(widths) <= 28.5, f"幅超過があります: {widths}"


def test_dp_prefers_one_cue_when_it_fits() -> None:
    text = "今日はいい天気ですね。"
    cues = build_cues(per_char(text), CueOptions(max_cue_width=28))
    assert len(cues) == 1


@pytest.mark.parametrize(
    "text",
    [
        "東京から大阪まで新幹線で移動する場合、だいたい二時間半かかります。",
        "彼女が突然「もう無理かもしれない」と言い出したので、みんな驚いてしまった。",
        "令和六年四月一日より、新しい制度が開始されることになりました。",
    ],
)
def test_no_fragment_and_no_overlap_for_realistic_sentences(text: str) -> None:
    cues = build_cues(per_char(text), CueOptions())
    widths = [c.width for c in cues]
    assert min(widths) >= 8, f"断片があります: {[c.lines for c in cues]}"
    for a, b in itertools.pairwise(cues):
        assert a.end <= b.start + 1e-6


# --- B. 混在文字・複合語 --------------------------------------------------


def test_mixed_script_line_width_and_kinsoku() -> None:
    """日本語 + 英数字 + 記号が混ざっても幅と禁則を守る。"""
    text = "jimaku は SRT/VTT/ASS を出力します（v0.1.0）。"
    for width in (12, 16, 20):
        lines = wrap_text(text, max_width=width, max_lines=2)
        total = text_width(text)
        assert "".join(lines).replace("\n", "") == text
        if total <= width * 2:
            assert max(text_width(x) for x in lines) <= width + 1.0, lines


def test_long_compound_and_short_bunsetsu_together() -> None:
    """長い複合語と短い文節が混ざっても破綻しない。"""
    text = "国際情報通信研究開発機構の、新の"
    chunks = [c.text for c in chunk_bunsetsu(text)]
    assert "".join(chunks) == text
    lines = wrap_text(text, max_width=10, max_lines=3)
    assert "".join(lines) == text


def test_very_long_single_bunsetsu_is_split_but_kept() -> None:
    """1行に収まらない長い文節でも文字を落とさない (収まる行数なら幅も守る)。"""
    text = "あ" * 40
    lines = wrap_text(text, max_width=10, max_lines=2)
    assert "".join(lines) == text, "文字が欠落しています"
    # 2行に物理的に収まらないので幅超過は許容 (4行なら守る)
    four = wrap_text(text, max_width=10, max_lines=4)
    assert "".join(four) == text
    assert all(text_width(x) <= 10 for x in four)


# --- C. フォント ----------------------------------------------------------


@pytest.mark.parametrize(
    ("family", "expected"),
    [
        ("Yu Gothic UI", 0.616),
        ("Yu Gothic", 0.775),
        ("Meiryo UI", 0.643),
        ("Meiryo", 0.667),
        ("MS Gothic", 1.000),
    ],
)
def test_font_alias_lookup_is_exact(family: str, expected: float) -> None:
    """部分一致で別フォントの係数を拾わないこと (Meiryo / Meiryo UI など)。"""
    assert font_em_ratio(family) == pytest.approx(expected)
    assert is_calibrated(family) is True


def test_uncalibrated_font_is_flagged_in_layout() -> None:
    """未校正フォントがそのまま使われる場合は calibrated=False になること。"""
    import jimaku.subtitle as subtitle_mod

    orig = subtitle_mod.resolve_font
    try:
        subtitle_mod.resolve_font = lambda name: name  # 差し替えを無効化
        lay = SubtitleStyle(font="BIZ UDPGothic").layout(1920, 1080)
        assert is_calibrated("BIZ UDPGothic") is False
        assert lay.calibrated is False
        assert lay.font == "BIZ UDPGothic"
    finally:
        subtitle_mod.resolve_font = orig


def test_layout_reports_resolved_font() -> None:
    """要求フォントが無い環境では, layout は差し替え後のフォントを返すこと。

    プレビューがこの名前で描くので, ここが要求名のままだと
    プレビューと焼き込みで別のフォントになる。
    """
    lay = SubtitleStyle(font="存在しないフォント").layout(1920, 1080)
    assert lay.font == resolve_font("存在しないフォント")
    assert lay.font != "存在しないフォント"


def test_resolve_font_without_any_font_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """フォントが判定できない環境では要求名をそのまま返す (libass に任せる)。"""
    import jimaku.fonts as fonts_mod

    monkeypatch.setattr(fonts_mod, "WINDOWS_FONT_DIR", tmp_path / "none")
    monkeypatch.setattr(fonts_mod, "fontconfig_families", lambda: set())
    assert resolve_font("Yu Gothic UI") == "Yu Gothic UI"


# --- D. 重複判定 ----------------------------------------------------------


def test_high_density_speech_keeps_every_char() -> None:
    """1文字 10ms の高密度発話でも文字を落とさない。"""
    text = "あいうえおかきくけこさしすせそたちつてと"
    words = per_char(text, step=0.01)
    assert "".join(x.text for x in clean_words(words)) == text


def test_identical_text_at_same_time_is_still_deduped() -> None:
    block = per_char("そうです。", 0.0)
    words = block + block
    assert "".join(x.text for x in clean_words(words)) == "そうです。"


def test_repetition_with_small_gap_is_kept() -> None:
    """20ms ずつ進む繰り返しは正当な発話として残す。"""
    first = per_char("はい。", 0.0)
    second = per_char("はい。", 0.5)
    assert "".join(x.text for x in clean_words(first + second)) == "はい。はい。"


# --- E. 低解像度 + 大きなフォント -----------------------------------------


@requires_ffmpeg
@pytest.mark.parametrize(("w", "h", "ratio"), [(320, 240, 0.10), (640, 360, 0.10), (1920, 1080, 0.10)])
def test_box_rect_at_multiple_resolutions(
    tmp_path: Path, w: int, h: int, ratio: float
) -> None:
    """BOX の矩形モデルが解像度・フォントサイズによらず成立すること。"""
    src = tmp_path / f"b{w}.mp4"
    import subprocess

    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", f"color=c=black:s={w}x{h}:d=1:r=10",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)],
        check=True,
    )
    style = SubtitleStyle(
        position="bottom", primary="#ff0000", back_color="#00ff0080",
        border_style=3, size_ratio=ratio, shadow=0.0,
    )
    lay = style.layout(w, h)
    out = tmp_path / f"o{w}.mp4"
    burn_in(src, [Cue(0.0, 1.0, ["テスト"])], out, width=w, height=h,
            opts=BurnOptions(style=style))

    import numpy as np

    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", "0.5", "-i", str(out), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True, check=True,
    )
    frame = np.frombuffer(p.stdout, np.uint8).reshape(h, w, 3).astype(int)
    green = (frame[:, :, 1] > 60) & (frame[:, :, 0] < 60) & (frame[:, :, 2] < 60)
    ys, xs = np.nonzero(green)
    assert xs.size > 0, f"{w}x{h} で箱が描画されません"
    height = int(ys.max() - ys.min() + 1)
    assert height == pytest.approx(lay.box_line_height, abs=2.0), (
        f"{w}x{h}: 箱の高さ {height} がモデル {lay.box_line_height} と違います"
    )


# --- F. ユーザー操作の連続 ------------------------------------------------


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(
        runner_mod,
        "run_video",
        lambda source, opts, progress=None: fake_run_result(
            source,
            (opts.formats if opts else ["srt"]),
            burn=bool(opts and opts.burn),
        ),
    )
    app = create_app(outdir=tmp_path / "outputs", token=TOKEN, extra_hosts=HOSTS)
    return TestClient(app)


def wait_done(client: TestClient, job_id: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/jobs/{job_id}", headers=auth()).json()
        if body["status"] in ("done", "error", "cancelled"):
            return body
        time.sleep(0.05)
    raise AssertionError("ジョブが終わりません")


def test_edit_style_reburn_sequence_keeps_consistency(
    client: TestClient, sample_mp4: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """字幕修正 → スタイル変更 → 焼き直し の順で整合性が保たれること。"""
    with sample_mp4.open("rb") as fh:
        r = client.post(
            "/api/jobs",
            files={"file": (sample_mp4.name, fh, "video/mp4")},
            data={"formats": "srt,ass"},
            headers=auth(),
        )
    job_id = r.json()["id"]
    wait_done(client, job_id)

    # 1. 字幕を修正
    client.patch(
        f"/api/jobs/{job_id}/cues",
        json={"cues": [{"start": 0.0, "end": 1.0, "lines": ["修正済み"]}]},
        headers=auth(),
    )
    # 2. スタイルを変更
    body = client.patch(
        f"/api/jobs/{job_id}/style",
        json={"position": "top", "primary": "#00ff00"},
        headers=auth(),
    ).json()
    assert body["layout"]["alignment"] == 8

    # 3. 焼き直し
    seen: dict = {}

    def fake_reburn(source, cues, *, out, style=None, **kw):
        seen["cues"] = [(c.start, c.end, c.lines) for c in cues]
        seen["style"] = style
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")
        return out

    monkeypatch.setattr(runner_mod, "reburn_video", fake_reburn)
    assert client.post(f"/api/jobs/{job_id}/reburn", headers=auth()).status_code == 202
    job = wait_done(client, job_id)

    assert seen["cues"] == [(0.0, 1.0, ["修正済み"])], "編集内容が焼き直しに渡っていません"
    assert seen["style"].position == "top", "スタイルが焼き直しに渡っていません"
    assert job["stats"]["hardsub_stale"] is False

    # 4. ASS も修正後の字幕 + 新スタイルになっている
    ass = client.get(job["files"]["ass"], headers=auth()).text
    assert "修正済み" in ass
    assert "&H00FF0000" in ass or "&H0000FF00" in ass  # 緑系


def test_style_change_after_reburn_marks_stale(
    client: TestClient, sample_mp4: Path
) -> None:
    with sample_mp4.open("rb") as fh:
        r = client.post(
            "/api/jobs",
            files={"file": (sample_mp4.name, fh, "video/mp4")},
            data={"formats": "srt", "burn_video": "true"},
            headers=auth(),
        )
    job_id = r.json()["id"]
    job = wait_done(client, job_id)
    assert "hardsub" in job["files"], "焼き込みが作られていません"
    body = client.patch(
        f"/api/jobs/{job_id}/style", json={"position": "top"}, headers=auth()
    ).json()
    assert body["stats"].get("hardsub_stale") is True


def test_repeated_edit_save_is_stable(client: TestClient, sample_mp4: Path) -> None:
    """同じ字幕を何度保存しても結果が変わらないこと。"""
    with sample_mp4.open("rb") as fh:
        r = client.post(
            "/api/jobs",
            files={"file": (sample_mp4.name, fh, "video/mp4")},
            data={"formats": "srt"},
            headers=auth(),
        )
    job_id = r.json()["id"]
    wait_done(client, job_id)
    payload = {"cues": [{"start": 0.0, "end": 1.0, "lines": ["固定"]}]}
    first = client.patch(f"/api/jobs/{job_id}/cues", json=payload, headers=auth()).json()
    second = client.patch(f"/api/jobs/{job_id}/cues", json=payload, headers=auth()).json()
    assert first["cues"] == second["cues"]
    assert first["stats"]["cues"] == second["stats"]["cues"]
