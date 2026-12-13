"""日本語フォントの検出・選択と, 文字サイズの校正。

- **選択**: 要求されたフォントが無ければ, 環境にある日本語フォントへ差し替える。
  Windows は ``C:/Windows/Fonts`` を, それ以外は fontconfig (``fc-list``) を見る。
- **校正**: ASS の ``Fontsize`` はフォントの ascent+descent を 1 とするため,
  実際の全角送りはそれより小さい。係数はフォント依存なので表で持つ。
  この係数を外すと「プレビューの文字サイズ」と「焼き込みの文字サイズ」が
  食い違うため, 両者が同じ値を見るようにここへ集約している。
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

WINDOWS_FONT_DIR = Path("C:/Windows/Fonts")

#: 日本語字幕で使えるフォントの候補 (優先順)
FONT_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Yu Gothic UI", ("YuGothR.ttc", "YuGothM.ttc", "YuGothB.ttc")),
    ("Yu Gothic", ("YuGothR.ttc", "YuGothM.ttc")),
    ("Meiryo UI", ("meiryo.ttc", "meiryoUI.ttc")),
    ("Meiryo", ("meiryo.ttc",)),
    ("BIZ UDPGothic", ("BIZ-UDGothicR.ttf", "BIZ-UDGothicB.ttf")),
    ("Noto Sans JP", ("NotoSansJP-Regular.ttf", "NotoSansCJKjp-Regular.otf")),
    ("MS Gothic", ("msgothic.ttc",)),
)

#: fontconfig で日本語対応として拾えたファミリのうち, 優先して使う名前
FC_PREFERRED: tuple[str, ...] = (
    "Noto Sans CJK JP",
    "Noto Sans JP",
    "Source Han Sans",
    "IPAexGothic",
    "IPAGothic",
    "TakaoGothic",
    "VL Gothic",
)

#: fontconfig に任せる場合の最終フォールバック
GENERIC_FALLBACK = "sans-serif"

#: フォントごとの「全角送り / Fontsize」の実測値。
#: 係数はフォントの ascender+descender と units_per_em の比で決まる。
#: 実測値 (1280x720, 全角「あ」2文字と8文字の差分から送りを求めた)。
#: 未測定のフォントはここに入れない (is_calibrated() が False になる)。
FONT_EM_RATIOS: dict[str, float] = {
    "Yu Gothic UI": 0.616,
    "Yu Gothic": 0.775,
    "Meiryo UI": 0.643,
    "Meiryo": 0.667,
    "MS Gothic": 1.000,
    "Noto Sans CJK JP": 0.690,
}
DEFAULT_FONT_EM_RATIO = 0.616


def installed_fonts() -> dict[str, bool]:
    """既知の日本語フォントが Windows に存在するか。"""
    if not WINDOWS_FONT_DIR.is_dir():
        return {}
    names = {p.name.lower() for p in WINDOWS_FONT_DIR.iterdir() if p.is_file()}
    return {
        family: any(f.lower() in names for f in files)
        for family, files in FONT_CANDIDATES
    }


@lru_cache(maxsize=1)
def fontconfig_families() -> set[str]:
    """fontconfig が日本語対応と認識しているファミリ名 (Linux 等)。

    ``fc-list`` が無い環境 (Windows / 素の Docker) では空集合。
    外部プロセスを呼ぶので結果をキャッシュする。
    """
    exe = shutil.which("fc-list")
    if not exe:
        return set()
    try:
        res = subprocess.run(
            [exe, ":lang=ja", "family"],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if res.returncode != 0:
        return set()
    families: set[str] = set()
    for line in (res.stdout or "").splitlines():
        for name in line.split(","):
            cleaned = name.strip()
            if cleaned:
                families.add(cleaned)
    return families


def has_japanese_font() -> bool:
    """描画に使える日本語フォントがあるか。"""
    if any(installed_fonts().values()):
        return True
    return bool(fontconfig_families())


def _preferred_family(families: set[str]) -> str | None:
    for family, _ in FONT_CANDIDATES:
        if family in families:
            return family
    for needle in FC_PREFERRED:
        for family in sorted(families):
            if needle.lower() in family.lower():
                return family
    return min(families) if families else None


def resolve_font(requested: str) -> str:
    """要求されたフォントが無ければ, 入っている日本語フォントへ差し替える。

    Windows は ``C:/Windows/Fonts`` を直接見る。それ以外は fontconfig
    (``fc-list``) に問い合わせ, 何も分からなければ libass に任せる。
    """
    found = installed_fonts()
    if found:
        if found.get(requested):
            return requested
        for family, ok in found.items():
            if ok:
                logger.warning(
                    "フォント %r が見つからないため %r で描画します", requested, family
                )
                return family
        logger.warning("日本語フォントが見つかりません。libass の既定フォントを使います")
        return GENERIC_FALLBACK

    families = fontconfig_families()
    if not families:
        return requested  # 判定できないので libass に任せる
    if requested in families:
        return requested
    pick = _preferred_family(families)
    if pick:
        logger.warning(
            "フォント %r が見つからないため %r で描画します", requested, pick
        )
        return pick
    return requested


def is_calibrated(family: str) -> bool:
    """そのフォントの校正係数が実測値かどうか。"""
    return any(key.lower() in family.lower() for key in FONT_EM_RATIOS)


def font_em_ratio(family: str) -> float:
    """そのフォントの「全角送り / ASS Fontsize」の比。

    未測定のフォントは既定値を使う。プレビューの一致は保証されないため,
    :func:`is_calibrated` で区別できるようにしている。
    """
    for key, ratio in FONT_EM_RATIOS.items():
        if key.lower() in family.lower():
            return ratio
    return DEFAULT_FONT_EM_RATIO


__all__ = [
    "DEFAULT_FONT_EM_RATIO",
    "FC_PREFERRED",
    "FONT_CANDIDATES",
    "FONT_EM_RATIOS",
    "GENERIC_FALLBACK",
    "WINDOWS_FONT_DIR",
    "font_em_ratio",
    "fontconfig_families",
    "has_japanese_font",
    "installed_fonts",
    "is_calibrated",
    "resolve_font",
]
