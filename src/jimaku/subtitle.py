"""字幕ファイルの書き出し (SRT / WebVTT / ASS / プレーンテキスト)。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .cue import Cue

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
        blocks.append(
            f"{i}\n{srt_time(cue.start)} --> {srt_time(cue.end)}\n{body}\n"
        )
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


# --- ASS ------------------------------------------------------------------


@dataclass
class SubtitleStyle:
    """ASS スタイル。サイズは動画の高さに対する比率で解釈する。"""

    font: str = "Yu Gothic UI"
    size_ratio: float = 0.052
    bold: bool = False
    primary: str = "&H00FFFFFF"  # 白
    outline_color: str = "&H00000000"  # 黒
    back_color: str = "&H80000000"
    outline: float = 2.6
    shadow: float = 0.8
    alignment: int = 2  # 下中央
    margin_v_ratio: float = 0.045
    margin_lr_ratio: float = 0.04
    border_style: int = 1  # 1=縁取り+影, 3=不透明BOX
    encoding: int = 1  # 1=既定 (日本語)

    def font_size(self, height: int) -> int:
        return max(12, round(height * self.size_ratio))


STYLE_PRESETS: dict[str, SubtitleStyle] = {
    "standard": SubtitleStyle(),
    "bold": SubtitleStyle(
        font="Yu Gothic UI", bold=True, size_ratio=0.056, outline=3.2
    ),
    "cinema": SubtitleStyle(
        font="Yu Gothic UI",
        size_ratio=0.048,
        outline=1.8,
        shadow=1.6,
        margin_v_ratio=0.07,
    ),
    "box": SubtitleStyle(
        font="Yu Gothic UI",
        size_ratio=0.05,
        border_style=3,
        back_color="&H99000000",
        outline=0.0,
        shadow=0.0,
    ),
}


def _ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def to_ass(
    cues: list[Cue],
    *,
    width: int,
    height: int,
    style: SubtitleStyle | None = None,
) -> str:
    style = style or SubtitleStyle()
    font_size = style.font_size(height)
    margin_lr = round(width * style.margin_lr_ratio)
    margin_v = round(height * style.margin_v_ratio)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{style.font},{font_size},{style.primary},&H000000FF,{style.outline_color},{style.back_color},{-1 if style.bold else 0},0,0,0,100,100,0,0,{style.border_style},{style.outline},{style.shadow},{style.alignment},{margin_lr},{margin_lr},{margin_v},{style.encoding}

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
