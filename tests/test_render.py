"""描画の一致テスト。

ここが本ツールの要: **プレビューの数値と焼き込み結果が一致すること**を検証する。

1. 数値の一致 (ffmpeg 不要)
   ``SubtitleStyle.layout()`` が返す値と, 生成した ASS の Style 行が同じであること。
   Web プレビューはこの layout に「表示高さ / 動画高さ」を掛けるだけなので,
   ここが一致していれば幾何は一致する。

2. 実際の焼き込み結果 (ffmpeg 必要)
   出力フレームをデコードして, 文字の位置・色・縁取りが指定どおりかを見る。
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from jimaku.burn import burn_in, has_japanese_font
from jimaku.cue import Cue
from jimaku.fonts import FONT_CANDIDATES, font_em_ratio, resolve_font
from jimaku.subtitle import (
    REFERENCE_HEIGHT,
    SubtitleStyle,
    style_from_preset,
    to_ass,
    to_ass_color,
)

from .conftest import requires_ffmpeg

# --- 1. 数値の一致 --------------------------------------------------------


def parse_ass_style(text: str) -> dict[str, str]:
    """ASS の Style 行を辞書にする。"""
    names = [
        "Name", "Fontname", "Fontsize", "PrimaryColour", "SecondaryColour",
        "OutlineColour", "BackColour", "Bold", "Italic", "Underline", "StrikeOut",
        "ScaleX", "ScaleY", "Spacing", "Angle", "BorderStyle", "Outline", "Shadow",
        "Alignment", "MarginL", "MarginR", "MarginV", "Encoding",
    ]
    m = re.search(r"^Style: (.*)$", text, re.MULTILINE)
    assert m, "Style 行がありません"
    values = m.group(1).split(",")
    return dict(zip(names, values, strict=False))


@pytest.mark.parametrize("width,height", [(1920, 1080), (1280, 720), (3840, 2160)])
def test_ass_style_matches_layout(width: int, height: int) -> None:
    """ASS に書かれる値が layout() と完全に一致すること。"""
    style = style_from_preset("standard")
    lay = style.layout(width, height)
    fields = parse_ass_style(to_ass([], width=width, height=height, style=style))

    assert int(fields["Fontsize"]) == lay.font_size
    assert float(fields["Outline"]) == pytest.approx(lay.outline)
    assert float(fields["Shadow"]) == pytest.approx(lay.shadow)
    assert int(fields["Alignment"]) == lay.alignment
    assert int(fields["MarginV"]) == lay.margin_v
    assert int(fields["MarginL"]) == lay.margin_lr
    assert int(fields["MarginR"]) == lay.margin_lr
    assert int(fields["BorderStyle"]) == lay.border_style
    assert fields["Fontname"] == lay.font
    assert fields["PrimaryColour"] == to_ass_color(lay.primary)
    assert fields["OutlineColour"] == to_ass_color(lay.outline_color)
    assert fields["Bold"] == ("-1" if lay.bold else "0")


def test_preview_scale_formula() -> None:
    """プレビューは layout に比率を掛けるだけ, という約束を固定する。

    JS 側の ``表示px = 動画px * (ステージ上の動画高さ / 動画の高さ)`` と同じ計算。
    文字サイズは ASS の Fontsize ではなく **実寸 (emSize)** を使う
    (libass は Fontsize を ascent+descent として解釈するため)。
    """
    style = style_from_preset("standard")
    lay = style.layout(1920, 1080)
    # 1080p 動画を 540px の高さで表示 → 0.5 倍
    scale = 540 / 1080
    ratio = font_em_ratio(resolve_font(style.font))
    assert lay.em_size * scale == pytest.approx(lay.font_size * ratio * 0.5, abs=0.01)
    assert lay.margin_v * scale == pytest.approx(24.5)
    assert lay.outline * scale == pytest.approx(1.3)


def test_layout_contract_for_ui() -> None:
    """UI が依存するキーが揃っていること (改名でプレビューが壊れるのを防ぐ)。"""
    lay = style_from_preset("standard").layout(1920, 1080).to_dict()
    for key in (
        "font", "fontSize", "emSize", "bold", "primary", "outlineColor", "backColor",
        "outline", "shadow", "alignment", "position", "marginV", "marginLR",
        "borderStyle",
    ):
        assert key in lay, f"UI が必要とするキー {key} がありません"
    assert lay["fontSize"] > 0
    assert lay["position"] in {"bottom", "middle", "top"}


@pytest.mark.parametrize(
    ("position", "alignment"),
    [("bottom", 2), ("middle", 5), ("top", 8)],
)
def test_position_maps_to_alignment(position: str, alignment: int) -> None:
    style = SubtitleStyle(position=position)
    assert style.layout(1920, 1080).alignment == alignment


def test_outline_scales_with_video_height() -> None:
    """縁取りは 1080p 基準で指定し, 解像度に比例させる。"""
    style = SubtitleStyle(outline=4.0)
    # 小数第3位で丸めるので 0.002px の許容で比較する
    assert style.layout(1920, 1080).outline == pytest.approx(4.0, abs=0.002)
    assert style.layout(1280, 720).outline == pytest.approx(
        4.0 * 720 / REFERENCE_HEIGHT, abs=0.002
    )
    assert style.layout(640, 360).outline == pytest.approx(
        4.0 * 360 / REFERENCE_HEIGHT, abs=0.002
    )


def test_style_normalized_clamps_values() -> None:
    style = SubtitleStyle(
        size_ratio=99.0, outline=-5.0, margin_v_ratio=9.0, position="nonsense"
    ).normalized()
    # UI の上限 120px を表現できるだけの範囲 (0.25) まで許す
    assert 0.0 < style.size_ratio <= 0.25
    assert style.outline >= 0.0
    assert style.margin_v_ratio <= 0.4
    assert style.position == "bottom"


def test_style_dict_roundtrip() -> None:
    """to_dict の px 表現から元の比率に戻せること。"""
    style = SubtitleStyle(size_ratio=0.05, outline=3.0, shadow=1.5, margin_v_ratio=0.08)
    data = style.to_dict()
    # fontSizePx は実寸 (em) なので ASS の Fontsize より小さい
    ratio = font_em_ratio(resolve_font(style.font))
    assert data["fontSizePx"] == round(0.05 * REFERENCE_HEIGHT * ratio)
    assert data["outlinePx"] == pytest.approx(3.0)
    assert data["marginPx"] == round(0.08 * REFERENCE_HEIGHT)


# --- 2. 焼き込み結果 ------------------------------------------------------


# 画素検証は「日本語フォントが描画できること」に依存する。Windows の
# システムフォントも Linux の fontconfig (fonts-noto-cjk 等) も, どちらかが
# あれば実行する (数値一致の検証はフォント無しでも全環境で行う)。
requires_render = pytest.mark.skipif(
    not has_japanese_font(),
    reason="日本語フォントが見つからない環境では描画結果を検証できない",
)

BLACK_MP4_W, BLACK_MP4_H = 640, 360
BLACK_MP4_SECONDS = 2


@pytest.fixture
def black_video(tmp_path: Path) -> Path:
    out = tmp_path / "black.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi",
            "-i", f"color=c=black:s={BLACK_MP4_W}x{BLACK_MP4_H}:d={BLACK_MP4_SECONDS}:r=10",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(out),
        ],
        check=True,
    )
    return out


def grab_frame(video: Path, t: float = 1.0) -> np.ndarray:
    """1フレームを RGB の numpy 配列で取り出す。"""
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-ss", str(t), "-i", str(video),
            "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    data = np.frombuffer(proc.stdout, dtype=np.uint8)
    assert data.size == BLACK_MP4_W * BLACK_MP4_H * 3, "フレームを取得できませんでした"
    return data.reshape(BLACK_MP4_H, BLACK_MP4_W, 3)



def burn_with_style(tmp_path: Path, video: Path, style: SubtitleStyle) -> Path:
    from jimaku.burn import BurnOptions

    out = tmp_path / f"styled_{style.position}_{style.outline:.0f}.mp4"
    burn_in(
        video,
        [Cue(0.0, BLACK_MP4_SECONDS, ["テスト"])],
        out,
        width=BLACK_MP4_W,
        height=BLACK_MP4_H,
        opts=BurnOptions(style=style),
    )
    return out


def ink_bbox(frame: np.ndarray, threshold: int = 120) -> tuple[int, int, int, int]:
    """明るい画素の外接矩形 (x0, y0, x1, y1)。"""
    mask = frame.max(axis=2) > threshold
    ys, xs = np.nonzero(mask)
    assert xs.size > 0, "字幕が描画されていません"
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


@requires_ffmpeg
@requires_render
@pytest.mark.parametrize("position", ["bottom", "top"])
def test_burn_places_text_where_specified(
    tmp_path: Path, black_video: Path, position: str
) -> None:
    style = SubtitleStyle(position=position, primary="#ffffff")
    out = burn_with_style(tmp_path, black_video, style)
    _, y0, _, y1 = ink_bbox(grab_frame(out))

    if position == "bottom":
        assert y0 > BLACK_MP4_H * 0.5, "下端指定なのに上半分に出ています"
    else:
        assert y1 < BLACK_MP4_H * 0.5, "上端指定なのに下半分に出ています"


@requires_ffmpeg
@requires_render
def test_burn_middle_is_centered(tmp_path: Path, black_video: Path) -> None:
    style = SubtitleStyle(position="middle", primary="#ffffff")
    out = burn_with_style(tmp_path, black_video, style)
    _, y0, _, y1 = ink_bbox(grab_frame(out))
    center = (y0 + y1) / 2
    assert abs(center - BLACK_MP4_H / 2) < BLACK_MP4_H * 0.12


@requires_ffmpeg
@requires_render
def test_burn_margin_moves_text_by_the_right_amount(
    tmp_path: Path, black_video: Path
) -> None:
    """余白の差が, 実際の画面上の移動量として現れること (単位の取り違え検出)。"""
    small = SubtitleStyle(position="bottom", margin_v_ratio=0.02, primary="#ffffff")
    large = SubtitleStyle(position="bottom", margin_v_ratio=0.15, primary="#ffffff")

    _, _, _, y1_small = ink_bbox(grab_frame(burn_with_style(tmp_path, black_video, small)))
    _, _, _, y1_large = ink_bbox(grab_frame(burn_with_style(tmp_path, black_video, large)))

    expected = (0.15 - 0.02) * BLACK_MP4_H  # 約 47px
    assert (y1_small - y1_large) == pytest.approx(expected, abs=expected * 0.35)


@requires_ffmpeg
@requires_render
def test_burn_uses_primary_color(tmp_path: Path, black_video: Path) -> None:
    style = SubtitleStyle(position="bottom", primary="#ff0000", outline=0.0, shadow=0.0)
    frame = grab_frame(burn_with_style(tmp_path, black_video, style))
    bright = frame[frame.max(axis=2) > 120]
    assert bright.size > 0
    mean = bright.mean(axis=0)
    assert mean[0] > mean[1] + 40 and mean[0] > mean[2] + 40, (
        f"文字色が赤になっていません: {mean}"
    )


@requires_ffmpeg
@requires_render
def test_burn_uses_outline_color_and_width(tmp_path: Path, black_video: Path) -> None:
    """縁取りの色と太さが実際に効いていること。"""
    # 360p では 1080p 基準値の 1/3 になるので, 実効 2px 以上になる値を選ぶ
    thin = SubtitleStyle(
        position="bottom", primary="#ff0000", outline_color="#00ff00",
        outline=6.0, shadow=0.0,
    )
    thick = SubtitleStyle(
        position="bottom", primary="#ff0000", outline_color="#00ff00",
        outline=16.0, shadow=0.0,
    )

    def green_count(style: SubtitleStyle) -> int:
        frame = grab_frame(burn_with_style(tmp_path, black_video, style))
        g = frame[:, :, 1].astype(int)
        r = frame[:, :, 0].astype(int)
        return int(((g > 120) & (r < 100)).sum())

    assert green_count(thin) > 0, "縁取り色が描画されていません"
    assert green_count(thick) > green_count(thin) * 1.4, (
        "縁取りを太くしても緑の画素が増えていません"
    )


@requires_ffmpeg
def test_burn_rejects_unknown_output_and_cleans_up(tmp_path: Path) -> None:
    """焼き込みが失敗したら中途半端なファイルを残さない。"""
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError):
        burn_in(
            broken,
            [Cue(0.0, 1.0, ["テスト"])],
            out,
            width=BLACK_MP4_W,
            height=BLACK_MP4_H,
        )
    assert not out.exists()


@requires_ffmpeg
@requires_render
def test_burn_box_style_draws_background_box(
    tmp_path: Path, black_video: Path
) -> None:
    """BOX スタイル (border_style=3) は文字の背後に背景色を敷く。

    半透明の緑を背景に, 赤い文字を描いて両方が出ることを確かめる。
    """
    style = SubtitleStyle(
        position="bottom",
        primary="#ff0000",
        back_color="#00ff0080",  # 半透明の緑 (BOX の色)
        border_style=3,
        outline=4.0,  # BOX の余白
        shadow=0.0,
    )
    frame = grab_frame(burn_with_style(tmp_path, black_video, style))
    r = frame[:, :, 0].astype(int)
    g = frame[:, :, 1].astype(int)
    b = frame[:, :, 2].astype(int)

    red_mask = (r > 150) & (g < 80) & (b < 80)
    box_mask = (g > 60) & (r < 60) & (b < 60)

    assert red_mask.sum() > 0, "文字が描画されていません"
    assert box_mask.sum() > 0, "BOX の背景が描画されていません"
    assert box_mask.sum() > red_mask.sum(), "背景が文字より小さいのは不自然です"

    red_y = np.nonzero(red_mask)[0]
    box_y = np.nonzero(box_mask)[0]
    # 背景は文字を含む範囲に敷かれる
    assert box_y.min() <= red_y.min() and box_y.max() >= red_y.max()


# --- 校正 (FONT_EM_RATIO) と BOX の扱い ----------------------------------


def test_layout_em_size_uses_calibration() -> None:
    """プレビュー用の実寸は Fontsize × 校正係数であること。

    係数はフォント依存なので「実際に使われるフォント」の値で比較する
    (Windows は Yu Gothic UI, Linux は Noto Sans CJK JP になる)。
    """
    style = style_from_preset("standard")
    lay = style.layout(1920, 1080)
    ratio = font_em_ratio(resolve_font(style.font))
    assert lay.em_size == pytest.approx(lay.font_size * ratio, abs=0.01)


# --- 校正 (FONT_EM_RATIO) と BOX の扱い ----------------------------------


def test_normal_style_keeps_outline_as_specified() -> None:
    """通常スタイルでは余白の下限を掛けないこと。"""
    lay = SubtitleStyle(border_style=1, outline=0.0).layout(1920, 1080)
    assert lay.outline == 0.0


@requires_ffmpeg
@requires_render
@pytest.mark.parametrize("family", [f for f, _ in FONT_CANDIDATES])
def test_each_installed_font_ratio_matches_table(
    tmp_path: Path, black_video: Path, family: str
) -> None:
    """表の係数が, 実機の各フォントで実測と一致すること。

    表の値が実装から乖離する (コピペミスなど) のを防ぐ。
    """
    from jimaku.fonts import installed_fonts

    if not installed_fonts().get(family):
        pytest.skip(f"{family} がインストールされていません")

    style = SubtitleStyle(
        font=family,
        position="top",
        primary="#ffffff",
        outline=0.0,
        shadow=0.0,
        size_ratio=64 / 1080,
    )
    lay = style.layout(BLACK_MP4_W, BLACK_MP4_H)

    def bbox_width(text: str) -> int:
        out = tmp_path / f"{family}-{len(text)}.mp4"
        burn_in(
            black_video,
            [Cue(0.0, BLACK_MP4_SECONDS, [text])],
            out,
            width=BLACK_MP4_W,
            height=BLACK_MP4_H,
            opts=__import__("jimaku.burn", fromlist=["BurnOptions"]).BurnOptions(style=style),
        )
        frame = grab_frame(out)
        xs = np.nonzero(frame.max(axis=2) > 120)[1]
        assert xs.size > 0, f"{family} で描画できませんでした"
        return int(xs.max() - xs.min() + 1)

    advance = (bbox_width("あ" * 8) - bbox_width("あ" * 2)) / 6
    assert advance == pytest.approx(lay.font_size * font_em_ratio(family), rel=0.06), (
        f"{family}: 実測 {advance:.2f} が表の係数と一致しません"
    )


@requires_ffmpeg
@requires_render
def test_rendered_glyph_size_matches_calibration(
    tmp_path: Path, black_video: Path
) -> None:
    """実測の全角送りが FONT_EM_RATIO と一致すること。

    これが崩れると「プレビューの文字サイズ = 焼き込みの文字サイズ」が崩れる。
    """
    style = SubtitleStyle(
        position="top", primary="#ffffff", outline=0.0, shadow=0.0, size_ratio=64 / 1080
    )
    lay = style.layout(BLACK_MP4_W, BLACK_MP4_H)

    def bbox_width(text: str) -> int:
        out = tmp_path / f"w{len(text)}.mp4"
        burn_in(
            black_video, [Cue(0.0, BLACK_MP4_SECONDS, [text])], out,
            width=BLACK_MP4_W, height=BLACK_MP4_H,
            opts=__import__("jimaku.burn", fromlist=["BurnOptions"]).BurnOptions(style=style),
        )
        frame = grab_frame(out)
        mask = frame.max(axis=2) > 120
        xs = np.nonzero(mask)[1]
        assert xs.size > 0
        return int(xs.max() - xs.min() + 1)

    advance = (bbox_width("あ" * 8) - bbox_width("あ" * 2)) / 6
    ratio = font_em_ratio(resolve_font(style.font))
    assert advance == pytest.approx(lay.font_size * ratio, rel=0.08)


def test_box_style_paints_with_outline_colour() -> None:
    """BOX は libass の仕様に合わせ, 箱の色を OutlineColour に入れること。"""
    style = SubtitleStyle(
        border_style=3, back_color="#00ff0080", outline=4.0, outline_color="#0000ffff"
    )
    fields = parse_ass_style(to_ass([], width=1280, height=720, style=style))
    layout = style.layout(1280, 720)
    assert fields["OutlineColour"] == to_ass_color(layout.back_color)
    assert fields["BorderStyle"] == "3"
    assert float(fields["Outline"]) > 0


def test_box_layout_exposes_line_height() -> None:
    """BOX の箱の総高さ (= Fontsize + 2×Outline) を layout が返すこと。"""
    lay = SubtitleStyle(border_style=3, size_ratio=64 / 1080).layout(1920, 1080)
    assert lay.box_line_height == pytest.approx(lay.font_size + 2 * lay.outline, abs=0.01)


@requires_ffmpeg
@requires_render
def test_box_rect_matches_layout_model(tmp_path: Path, black_video: Path) -> None:
    """箱の矩形がモデル (高さ = Fontsize + 2×Outline) と一致し,
    幅が outline の増分の 2 倍だけ広がること。
    """
    def measure(outline: float):
        style = SubtitleStyle(
            position="bottom",
            primary="#ff0000",
            back_color="#00ff0080",
            border_style=3,
            outline=outline,
            shadow=0.0,
        )
        lay = style.layout(BLACK_MP4_W, BLACK_MP4_H)
        frame = grab_frame(burn_with_style(tmp_path, black_video, style))
        green = (frame[:, :, 1] > 60) & (frame[:, :, 0] < 60) & (frame[:, :, 2] < 60)
        ys, xs = np.nonzero(green)
        assert xs.size > 0, "箱が描画されていません"
        return int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1), lay

    w1, h1, lay1 = measure(2.0)
    w2, h2, lay2 = measure(8.0)

    assert h1 == pytest.approx(lay1.box_line_height, abs=2.0)
    assert h2 == pytest.approx(lay2.box_line_height, abs=2.0)
    delta = 2 * (lay2.outline - lay1.outline)
    assert (w2 - w1) == pytest.approx(delta, abs=3.0)

