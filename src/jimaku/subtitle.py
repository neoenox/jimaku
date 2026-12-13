"""字幕ファイルの書き出し (SRT / WebVTT / ASS / プレーンテキスト)。

スタイルの扱いについて
----------------------
**プレビューと焼き込み結果を一致させるため、数値の出所を1か所に集約する。**
``SubtitleStyle.layout()`` が返す ``StyleLayout`` を ASS 生成と Web UI の
両方が使い、UI 側は ``ステージ高さ / 動画高さ`` の比率だけを掛ける。

- 色は ``#RRGGBB`` / ``#RRGGBBAA`` で保持し, ASS の ``&HAABBGGRR`` へ変換する
- ``outline`` / ``shadow`` は **1080p 基準の px** として持ち, 動画の高さに比例させる
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .cue import Cue
from .fonts import (
    DEFAULT_FONT_EM_RATIO,
    font_em_ratio,
    is_calibrated,
    resolve_font,
)

# --- 時刻フォーマット -----------------------------------------------------


def _hms(seconds: float, *, sep: str = ",", millis: bool = True) -> str:
    seconds = max(0.0, seconds)
    if millis:
        total_ms = round(seconds * 1000)
        ms = total_ms % 1000
        total_s = total_ms // 1000
    else:
        total_s = round(seconds)
        ms = 0
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    if millis:
        return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"
    return f"{h:02d}:{m:02d}:{s:02d}"


def srt_time(seconds: float) -> str:
    return _hms(seconds, sep=",", millis=True)


def vtt_time(seconds: float) -> str:
    return _hms(seconds, sep=".", millis=True)


def ass_time(seconds: float) -> str:
    """ASS は 1/100 秒精度。"""
    cs = round(max(0.0, seconds) * 100)
    s = cs // 100
    h = s // 3600
    m = (s // 60) % 60
    sec = s % 60
    return f"{h:d}:{m:02d}:{sec:02d}.{cs % 100:02d}"


# --- SRT / VTT ------------------------------------------------------------


def to_srt(cues: list[Cue]) -> str:
    blocks: list[str] = []
    for i, cue in enumerate(cues, 1):
        body = "\n".join(cue.lines)
        blocks.append(f"{i}\n{srt_time(cue.start)} --> {srt_time(cue.end)}\n{body}\n")
    return "\n".join(blocks)


def to_vtt(cues: list[Cue]) -> str:
    blocks = ["WEBVTT", ""]
    for cue in cues:
        body = "\n".join(cue.lines)
        blocks.append(f"{vtt_time(cue.start)} --> {vtt_time(cue.end)}\n{body}\n")
    return "\n".join(blocks)


def to_txt(cues: list[Cue], *, timestamps: bool = True) -> str:
    lines: list[str] = []
    for cue in cues:
        text = "".join(cue.lines)
        if timestamps:
            lines.append(f"[{srt_time(cue.start)}] {text}")
        else:
            lines.append(text)
    return "\n".join(lines) + ("\n" if lines else "")


# --- 色 -------------------------------------------------------------------

#: 垂直位置 → ASS の Alignment
POSITION_ALIGNMENT = {"bottom": 2, "middle": 5, "top": 8}
ALIGNMENT_POSITION = {v: k for k, v in POSITION_ALIGNMENT.items()}

#: outline / shadow の基準動画高さ (この高さの px として指定する)
REFERENCE_HEIGHT = 1080

#: BOX スタイル (BorderStyle=3) の箱は「文字の枠 + 2×Outline」。
#: 高さ = Fontsize + 2×Outline であることを, 4 解像度 / 3 フォントサイズ /
#: outline 0〜10 で実測して確認した (誤差 1〜2px)。
#: 幅も「文字のインク幅 + 2×Outline」(プレビューは送り幅を使うため僅かに広い)。

#: libass の ``Fontsize`` と実際の全角送りの比 (既定フォントでの値)。
#:
#: ASS の Fontsize はフォントの ascent+descent を 1 とするため, 全角1文字の
#: 送りは Fontsize より小さくなる。係数はフォント依存なので実体は
#: :mod:`jimaku.fonts` の表にあり, ここは既定値の別名。
FONT_EM_RATIO = DEFAULT_FONT_EM_RATIO


def parse_color(value: str) -> tuple[int, int, int, int]:
    """``#RGB`` / ``#RRGGBB`` / ``#RRGGBBAA`` を (r, g, b, a) に変換する。

    ``a`` は 0=透明, 255=不透明。
    """
    if not value:
        return (255, 255, 255, 255)
    v = value.strip().lstrip("#")
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    if len(v) == 6:
        v += "ff"
    if len(v) != 8:
        raise ValueError(f"色の指定が不正です: {value!r}")
    try:
        r, g, b, a = (int(v[i : i + 2], 16) for i in (0, 2, 4, 6))
    except ValueError as exc:
        raise ValueError(f"色の指定が不正です: {value!r}") from exc
    return (r, g, b, a)


def to_ass_color(value: str) -> str:
    """``#RRGGBB[AA]`` → ASS の ``&HAABBGGRR``。"""
    r, g, b, a = parse_color(value)
    return f"&H{255 - a:02X}{b:02X}{g:02X}{r:02X}"


def normalize_color(value: str) -> str:
    """``#RRGGBBAA`` 形式に正規化する (UI とのやり取り用)。"""
    r, g, b, a = parse_color(value)
    return f"#{r:02x}{g:02x}{b:02x}{a:02x}"


# --- スタイル -------------------------------------------------------------


@dataclass
class StyleLayout:
    """動画サイズが決まったときの実際の描画値。

    ASS の各フィールドと, Web プレビューの CSS px がここから導かれる。
    """

    font: str
    font_size: int
    em_size: float
    #: BOX スタイルの箱の高さ (動画座標 px)
    box_line_height: float
    bold: bool
    primary: str
    outline_color: str
    back_color: str
    outline: float
    shadow: float
    alignment: int
    position: str
    margin_v: int
    margin_lr: int
    border_style: int
    #: このフォントの校正係数が実測値か (False ならプレビューの文字サイズは近似)
    calibrated: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "font": self.font,
            "fontSize": self.font_size,
            "emSize": self.em_size,
            "boxLineHeight": self.box_line_height,
            "bold": self.bold,
            "primary": self.primary,
            "outlineColor": self.outline_color,
            "backColor": self.back_color,
            "outline": self.outline,
            "shadow": self.shadow,
            "alignment": self.alignment,
            "position": self.position,
            "marginV": self.margin_v,
            "marginLR": self.margin_lr,
            "borderStyle": self.border_style,
            "calibrated": self.calibrated,
        }


@dataclass
class SubtitleStyle:
    """ASS スタイル。サイズは動画の高さに対する比率で解釈する。"""

    font: str = "Yu Gothic UI"
    size_ratio: float = 0.052
    bold: bool = False
    primary: str = "#ffffff"
    outline_color: str = "#000000"
    back_color: str = "#00000099"
    outline: float = 2.6
    shadow: float = 0.8
    position: str = "bottom"
    margin_v_ratio: float = 0.045
    margin_lr_ratio: float = 0.04
    border_style: int = 1  # 1=縁取り+影, 3=不透明BOX
    encoding: int = 1  # 1=既定 (日本語)

    # -- 派生値 --------------------------------------------------------

    @property
    def alignment(self) -> int:
        return POSITION_ALIGNMENT.get(self.position, 2)

    def font_size(self, height: int) -> int:
        return max(12, round(height * self.size_ratio))

    def layout(self, width: int, height: int) -> StyleLayout:
        """動画サイズに対する実際の描画値を返す (ASS とプレビューの共通元)。"""
        scale = height / REFERENCE_HEIGHT
        font_size = self.font_size(height)
        # 実際に使われるフォント (差し替え後) を layout にも載せる。
        # プレビューと焼き込みで同じファミリを使うため。
        family = resolve_font(self.font)
        ratio = font_em_ratio(family)
        outline = round(self.outline * scale, 3)
        return StyleLayout(
            font=family,
            font_size=font_size,
            em_size=round(font_size * ratio, 2),
            # 箱の総高さ = Fontsize + 2×Outline (実測)
            box_line_height=round(font_size + 2 * outline, 2),
            bold=self.bold,
            primary=normalize_color(self.primary),
            outline_color=normalize_color(self.outline_color),
            back_color=normalize_color(self.back_color),
            outline=outline,
            shadow=round(self.shadow * scale, 3),
            alignment=self.alignment,
            position=self.position,
            margin_v=round(height * self.margin_v_ratio),
            margin_lr=round(width * self.margin_lr_ratio),
            border_style=self.border_style,
            calibrated=is_calibrated(family),
        )

    def normalized(self) -> SubtitleStyle:
        """UI から来た値を安全な範囲に丸める。"""
        pos = self.position if self.position in POSITION_ALIGNMENT else "bottom"
        return replace(
            self,
            # UI の上限 120px (1080p 換算) を表現できる範囲にする。
            # 120 / 0.616 / 1080 ≈ 0.180 なので 0.25 まで許す。
            size_ratio=min(0.25, max(0.015, float(self.size_ratio))),
            outline=min(20.0, max(0.0, float(self.outline))),
            shadow=min(20.0, max(0.0, float(self.shadow))),
            margin_v_ratio=min(0.4, max(0.0, float(self.margin_v_ratio))),
            margin_lr_ratio=min(0.3, max(0.0, float(self.margin_lr_ratio))),
            primary=normalize_color(self.primary),
            outline_color=normalize_color(self.outline_color),
            back_color=normalize_color(self.back_color),
            position=pos,
            border_style=3 if int(self.border_style) == 3 else 1,
        )

    def to_dict(self) -> dict[str, object]:
        """UI とやり取りする表現。

        サイズ系は **1080p 換算の px** で返す。UI のスライダーもこの単位なので,
        「画面の何 %」より直感的で, ASS の数値とも直接見比べられる。
        """
        return {
            "font": self.font,
            # 画面に見える文字サイズ (1080p 換算)。ASS の Fontsize とは
            # FONT_EM_RATIO の分だけ違うため, ここでは実寸を返す。
            "fontSizePx": round(
                self.size_ratio
                * REFERENCE_HEIGHT
                * font_em_ratio(resolve_font(self.font))
            ),
            "bold": self.bold,
            "primary": normalize_color(self.primary),
            "outlineColor": normalize_color(self.outline_color),
            "backColor": normalize_color(self.back_color),
            "outlinePx": self.outline,
            "shadowPx": self.shadow,
            "position": self.position,
            "marginPx": round(self.margin_v_ratio * REFERENCE_HEIGHT),
            "borderStyle": self.border_style,
        }


STYLE_PRESETS: dict[str, SubtitleStyle] = {
    "standard": SubtitleStyle(),
    "bold": SubtitleStyle(
        bold=True, size_ratio=0.056, outline=3.2, margin_v_ratio=0.05
    ),
    "cinema": SubtitleStyle(
        size_ratio=0.048, outline=1.8, shadow=1.6, margin_v_ratio=0.07
    ),
    # BOX は libass では OutlineColour で塗られ, Outline が余白になる。
    # back_color が「箱の色」として to_ass で使われる。
    "box": SubtitleStyle(
        size_ratio=0.05,
        border_style=3,
        back_color="#000000b3",
        outline=4.5,
        shadow=0.0,
    ),
}


def style_from_preset(name: str) -> SubtitleStyle:
    return replace(STYLE_PRESETS.get(name, STYLE_PRESETS["standard"]))


# --- ASS ------------------------------------------------------------------


def _ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def to_ass(
    cues: list[Cue],
    *,
    width: int,
    height: int,
    style: SubtitleStyle | None = None,
) -> str:
    style = (style or SubtitleStyle()).normalized()
    lay = style.layout(width, height)
    # libass の BorderStyle=3 (BOX) は OutlineColour で塗られる。
    # 利用者から見た「箱の色」は back_color なので, ここで差し替える。
    outline_colour = (
        to_ass_color(lay.back_color)
        if lay.border_style == 3
        else to_ass_color(lay.outline_color)
    )

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{lay.font},{lay.font_size},{to_ass_color(lay.primary)},&H000000FF,{outline_colour},{to_ass_color(lay.back_color)},{-1 if lay.bold else 0},0,0,0,100,100,0,0,{lay.border_style},{lay.outline},{lay.shadow},{lay.alignment},{lay.margin_lr},{lay.margin_lr},{lay.margin_v},{style.encoding}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for cue in cues:
        text = "\\N".join(_ass_escape(line) for line in cue.lines)
        if not text:
            continue
        events.append(
            "Dialogue: 0,"
            f"{ass_time(cue.start)},{ass_time(cue.end)},Default,,0,0,0,,{text}"
        )
    return header + "\n".join(events) + "\n"


# --- 書き出し -------------------------------------------------------------


_SERIALIZERS = {
    "srt": lambda cues, **_: to_srt(cues),
    "vtt": lambda cues, **_: to_vtt(cues),
    "txt": lambda cues, **_: to_txt(cues),
    "ass": lambda cues, width, height, style: to_ass(
        cues, width=width, height=height, style=style
    ),
}

MEDIA_TYPES = {
    "srt": "application/x-subrip; charset=utf-8",
    "vtt": "text/vtt; charset=utf-8",
    "ass": "text/x-ssa; charset=utf-8",
    "txt": "text/plain; charset=utf-8",
}


def write_subtitle(
    path: Path,
    cues: list[Cue],
    fmt: str,
    *,
    width: int = 1920,
    height: int = 1080,
    style: SubtitleStyle | None = None,
) -> Path:
    """字幕をファイルに書く。UTF-8 (BOM なし)。"""
    fmt = fmt.lower().lstrip(".")
    if fmt not in _SERIALIZERS:
        raise ValueError(f"未対応の字幕形式です: {fmt}")
    path.parent.mkdir(parents=True, exist_ok=True)
    content = _SERIALIZERS[fmt](cues, width=width, height=height, style=style)
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def total_chars(cues: list[Cue]) -> int:
    return sum(len(c.text) for c in cues)


def reading_speed(cues: list[Cue]) -> float:
    """全キューの平均読み速度 (全角文字/秒)。"""
    if not cues:
        return 0.0
    widths = sum(c.width for c in cues)
    dur = sum(c.duration for c in cues)
    return widths / dur if dur else 0.0
