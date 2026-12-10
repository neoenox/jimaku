"""日本語字幕向けのテキストユーティリティ.

ここでの「幅」は全角=1.0 / 半角=0.5 の字幕慣習に合わせた値で,
``max_line_width=16`` は「全角16文字」を意味する。
"""

from __future__ import annotations

import re
import unicodedata

# --- 禁則処理 -------------------------------------------------------------

# 行頭に置いてはいけない文字 (句読点・閉じ括弧・小書き仮名・長音など)
NO_LINE_START: frozenset[str] = frozenset(
    "、。，．・：；！？!?,.‥…ー～〜"
    "」』）】〉》〕〗〙〛｝”’»"
    "ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ々ゝゞヽヾ"
    "ぁぃぅぇぉ"
)

# 行末に置いてはいけない文字 (開き括弧)
NO_LINE_END: frozenset[str] = frozenset("「『（【〈《〔〖〘〚｛“‘«")

# 文末とみなす記号
SENTENCE_END: frozenset[str] = frozenset("。！？!?…‥")

# 読点 (区切りの優先度が高い位置)
COMMA: frozenset[str] = frozenset("、，,")

# 直後に付く閉じ括弧 (文末記号のあとに来ても同じ文)
CLOSERS: frozenset[str] = frozenset("」』）】〉》〕〗〙〛｝”’")

_WS_RE = re.compile(r"[\s\u3000]+")

def char_width(ch: str) -> float:
    """1文字の表示幅。全角=1.0, 半角=0.5。"""
    if unicodedata.east_asian_width(ch) in ("W", "F", "A"):
        return 1.0
    return 0.5

def text_width(text: str) -> float:
    """文字列の表示幅 (全角換算)。"""
    return sum(char_width(c) for c in text)

def normalize_space(text: str) -> str:
    """連続空白を1つにまとめ, 前後の空白を落とす。"""
    return _WS_RE.sub(" ", text).strip()

def is_sentence_end(text: str) -> bool:
    """文末記号で終わっているか (閉じ括弧は読み飛ばす)。"""
    t = text.rstrip()
    i = len(t) - 1
    while i >= 0 and t[i] in CLOSERS:
        i -= 1
    return i >= 0 and t[i] in SENTENCE_END

def _is_kana(ch: str) -> bool:
    return "ぁ" <= ch <= "ゖ" or "ァ" <= ch <= "ヺ"

def _is_kanji(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff" or ch in "々〆ヶ"

def looks_japanese(text: str) -> bool:
    """日本語 (かな・漢字) を一定以上含むか。"""
    if not text:
        return False
    hits = sum(1 for c in text if _is_kana(c) or _is_kanji(c))
    return hits / len(text) > 0.2

def break_long_token(token: str, width: float) -> list[str]:
    """1つの語が幅上限を超える場合の文字単位分割 (禁則を尊重)。"""
    out: list[str] = []
    cur = ""
    cur_w = 0.0
    for ch in token:
        w = char_width(ch)
        if cur and cur_w + w > width:
            # 行頭禁則: 次行の先頭に句読点が来るなら1文字だけ持ち越す
            if ch in NO_LINE_START and len(cur) > 1:
                out.append(cur)
                cur = ch
                cur_w = w
                continue
            out.append(cur)
            cur = ch
            cur_w = w
        else:
            cur += ch
            cur_w += w
    if cur:
        out.append(cur)
    return out
