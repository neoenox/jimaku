"""スタイルの組み立てと検証。

サイズ系は **1080p 換算 px** を受け取り, 内部の比率へ変換する。
ASS の数値と UI のスライダーを同じ単位で扱うため。
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from ..errors import BadRequest
from ..fonts import font_em_ratio, resolve_font
from ..subtitle import REFERENCE_HEIGHT, SubtitleStyle, style_from_preset

_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}


def as_bool(value: Any) -> bool:
    """真偽値を厳密に解釈する ("false" を True にしない)。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in _TRUE:
            return True
        if v in _FALSE:
            return False
    raise BadRequest(f"真偽値として解釈できません: {value!r}")


class StyleService:
    """プリセットと上書き指定から ``SubtitleStyle`` を作る。"""

    def from_preset(self, name: str, style_json: str | None = None) -> SubtitleStyle:
        base = style_from_preset(name)
        if not style_json:
            return base.normalized()
        try:
            data = json.loads(style_json)
        except json.JSONDecodeError as exc:
            raise BadRequest("style_json が不正な JSON です") from exc
        if not isinstance(data, dict):
            raise BadRequest("style_json はオブジェクトで指定してください")
        return self.apply(base, data)

    def apply(self, base: SubtitleStyle, data: dict[str, Any]) -> SubtitleStyle:
        """上書きを適用する。``None`` は「変更しない」として扱う。"""
        changes: dict[str, Any] = {}
        try:
            if data.get("font"):
                changes["font"] = str(data["font"])
            # 文字サイズの換算は「実際に使われるフォント」の係数で行う。
            # 出力側 (layout / to_dict) と同じ係数でないと往復で値がずれる。
            ratio = font_em_ratio(resolve_font(changes.get("font", base.font)))
            if data.get("fontSizePx") is not None:
                # UI の値は「画面に見える文字サイズ」。ASS の Fontsize は
                # フォントの ascent+descent 基準なので, 校正係数で割り戻す。
                changes["size_ratio"] = (
                    float(data["fontSizePx"]) / ratio / REFERENCE_HEIGHT
                )
            if data.get("outlinePx") is not None:
                changes["outline"] = float(data["outlinePx"])
            if data.get("shadowPx") is not None:
                changes["shadow"] = float(data["shadowPx"])
            if data.get("marginPx") is not None:
                changes["margin_v_ratio"] = float(data["marginPx"]) / REFERENCE_HEIGHT
            if data.get("bold") is not None:
                changes["bold"] = as_bool(data["bold"])
            if data.get("position"):
                changes["position"] = str(data["position"])
            if data.get("borderStyle") is not None:
                changes["border_style"] = int(data["borderStyle"])
            for key, field_name in (
                ("primary", "primary"),
                ("outlineColor", "outline_color"),
                ("backColor", "back_color"),
            ):
                if data.get(key):
                    changes[field_name] = str(data[key])
            return replace(base, **changes).normalized()
        except BadRequest:
            raise
        except (TypeError, ValueError) as exc:
            raise BadRequest(f"スタイルの値が不正です: {exc}") from exc
