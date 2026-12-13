"""文節分割と, 文節を考慮した自然な改行.

字幕の改行は「文字数で折り返す」と不自然になる。日本語では
文節 (自立語 + 付属語) の境界で切るのが自然なので,
SudachiPy の形態素解析結果を文節にまとめ, その境界だけを改行候補にする。

SudachiPy が無い環境でも動くよう, かな/漢字/助詞の文字種から
近似するフォールバックを用意している。
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from functools import lru_cache

from .text import (
    COMMA,
    NO_LINE_END,
    NO_LINE_START,
    break_long_token,
    text_width,
)

logger = logging.getLogger(__name__)

# 自立語 (文節の先頭になりうる品詞)
_CONTENT_POS1 = {
    "名詞",
    "動詞",
    "形容詞",
    "形状詞",
    "副詞",
    "連体詞",
    "接続詞",
    "感動詞",
    "接頭詞",
    "接頭辞",
}
# 付属語 (直前の文節にぶら下がる品詞)
_FUNC_POS1 = {"助詞", "助動詞", "接尾辞", "補助記号", "空白"}

_SENTENCE_PUNCT = frozenset("。．.！？!?")
_OPEN_BRACKETS = frozenset("「『（【〈《〔〖〘〚｛“‘«")


@dataclass(frozen=True)
class Chunk:
    """文節。``start`` / ``end`` は元テキストの文字オフセット。"""

    text: str
    start: int
    end: int

    @property
    def width(self) -> float:
        return text_width(self.text)


@dataclass(frozen=True)
class _Tok:
    surface: str
    pos1: str
    pos2: str
    start: int
    end: int


# --- SudachiPy ------------------------------------------------------------


@lru_cache(maxsize=1)
def _tokenizer():  # pragma: no cover - 環境依存
    """SudachiPy のトークナイザを遅延初期化する。無ければ None。"""
    try:
        from sudachipy import dictionary, tokenizer
    except ImportError:  # SudachiPy 未インストール時は近似分割に切り替える
        return None
    with contextlib.suppress(ImportError):
        import sudachidict_core  # noqa: F401  (辞書の存在確認)
    try:
        dic = dictionary.Dictionary(dict="core")
        tokenizer_factory = getattr(dic, "tokenizer", None)
        if tokenizer_factory is not None:
            return tokenizer_factory(tokenizer.Tokenizer.SplitMode.B)
        # 古い SudachiPy 向け
        return dic.create(mode=tokenizer.Tokenizer.SplitMode.B)
    except Exception:  # 初期化失敗の要因が多様なため広く拾う
        logger.debug("SudachiPy を初期化できませんでした", exc_info=True)
        return None


def _analyze(text: str) -> list[_Tok]:
    tok = _tokenizer()
    out: list[_Tok] = []
    if tok is None:
        return _fallback_tokens(text)
    try:
        offset = 0
        for m in tok.tokenize(text):
            surface = m.surface()
            pos = m.part_of_speech()
            out.append(
                _Tok(
                    surface=surface,
                    pos1=pos[0],
                    pos2=pos[1] if len(pos) > 1 else "*",
                    start=offset,
                    end=offset + len(surface),
                )
            )
            offset += len(surface)
    except Exception:
        logger.debug("SudachiPy の解析に失敗したため近似分割に切り替えます", exc_info=True)
        return _fallback_tokens(text)
    return out


def _fallback_tokens(text: str) -> list[_Tok]:
    """SudachiPy が使えないときの近似トークナイザ。

    句読点・空白・文字種の切り替わりで分割し, 助詞は前の語に付ける。
    """
    parts: list[str] = []
    buf = ""
    prev_kind = ""
    for ch in text:
        kind = (
            "punct"
            if ch in _SENTENCE_PUNCT or ch in COMMA
            else "space"
            if ch.isspace()
            else "kana"
            if "ぁ" <= ch <= "ゖ" or "ァ" <= ch <= "ヺ"
            else "kanji"
            if "\u4e00" <= ch <= "\u9fff"
            else "other"
        )
        if buf and (kind != prev_kind or kind in ("punct", "space")):
            parts.append(buf)
            buf = ""
        buf += ch
        prev_kind = kind
    if buf:
        parts.append(buf)

    out: list[_Tok] = []
    offset = 0
    for p in parts:
        pos1 = (
            "補助記号"
            if p[0] in _SENTENCE_PUNCT or p[0] in COMMA
            else "空白"
            if p.isspace()
            else "名詞"
        )
        out.append(_Tok(p, pos1, "*", offset, offset + len(p)))
        offset += len(p)
    return out


# --- 文節へのまとめ上げ ---------------------------------------------------


def _is_katakana(text: str) -> bool:
    """カタカナ（と長音符）だけの語か。"""
    return bool(text) and all("ァ" <= ch <= "ヺ" or ch == "ー" for ch in text)


def _starts_new_bunsetsu(prev: _Tok, cur: _Tok) -> bool:
    """``cur`` の直前で文節を切るか。"""
    # 句読点・記号は直前の文節に付ける
    if cur.pos1 in ("補助記号", "空白"):
        return False
    # 接頭辞は次の語と一体 ("お" + "茶")
    if prev.pos1 in ("接頭詞", "接頭辞"):
        return False
    # 接尾辞は前の語と一体 ("田中" + "さん")
    if cur.pos1 == "接尾辞":
        return False
    if prev.pos1 == "接尾辞":
        return False
    # 非自立名詞 ("こと" "もの" "ん") は前の文節に付く
    if prev.pos1 == "名詞" and prev.pos2.startswith("非自立"):
        return False
    if cur.pos1 == "名詞" and cur.pos2.startswith("非自立"):
        return False
    # 非自立可能な動詞は, 名詞直後 (「認識して」の "し") か
    # て/で の後 (「食べている」の "いる") のときだけ前と一体。
    # 「田中さんが来た」の "来た" は自立語なので切る。
    if cur.pos1 == "動詞" and cur.pos2.startswith("非自立"):
        return not (prev.pos1 == "名詞" or prev.surface in ("て", "で"))
    # 形式名詞・様態 ("ように" "そう" の "よう") は前と一体
    if cur.pos1 == "形状詞" and cur.pos2 == "助動詞語幹":
        return False
    # 数詞 + 助数詞 ("数" + "秒", "三" + "時間") は一体
    if prev.pos1 == "名詞" and prev.pos2 == "数詞":
        return False
    # 名詞 + カタカナ語 ("字幕" + "ファイル") は複合語として一体
    if prev.pos1 == "名詞" and cur.pos1 == "名詞" and _is_katakana(cur.surface):
        return False
    # 形容詞 + 名詞 は連体修飾なので一体にする ("いい" + "天気")
    if prev.pos1 in ("形容詞", "連体詞") and cur.pos1 in ("名詞", "形状詞"):
        return False
    # 助詞・助動詞が続くだけなら切らない
    if prev.pos1 in _FUNC_POS1 and cur.pos1 in _FUNC_POS1:
        return False
    # 直前に付属語があれば, そこが文節末 → 次の自立語で切る
    if prev.pos1 in _FUNC_POS1:
        return cur.pos1 in _CONTENT_POS1
    # 自立語の直後に自立語 → 切る
    return cur.pos1 in _CONTENT_POS1


def chunk_bunsetsu(text: str) -> list[Chunk]:
    """テキストを文節単位に分割する。"""
    if not text:
        return []
    toks = _analyze(text)
    if not toks:
        return [Chunk(text, 0, len(text))]

    groups: list[list[_Tok]] = []
    for t in toks:
        if not groups or _starts_new_bunsetsu(groups[-1][-1], t):
            groups.append([t])
        else:
            groups[-1].append(t)

    chunks: list[Chunk] = []
    for g in groups:
        s, e = g[0].start, g[-1].end
        chunks.append(Chunk(text[s:e], s, e))
    return _merge_punct(chunks)


def _merge_punct(chunks: list[Chunk]) -> list[Chunk]:
    """句読点だけの文節を前後に吸収する。"""
    out: list[Chunk] = []
    for c in chunks:
        if not c.text:
            continue
        if out and all(ch in "、。，．！？!?…‥" for ch in c.text):
            prev = out[-1]
            out[-1] = Chunk(prev.text + c.text, prev.start, c.end)
        else:
            out.append(c)
    return out


# --- 改行 -----------------------------------------------------------------


def _line_cost(width: float, ideal: float, max_width: float) -> float:
    cost = (width - ideal) ** 2
    if width > max_width:
        cost += (width - max_width) ** 2 * 60.0
    return cost


def _line_allowed(chunks: list[Chunk], start: int, end: int) -> bool:
    """禁則を破らない行か。

    - 行末に開き括弧 (``「（`` など) を置かない
    - 行頭に句読点・閉じ括弧 (``、。」`` など) を置かない
    """
    if start >= end:
        return False
    ends_with_open = chunks[end - 1].text[-1:] in NO_LINE_END
    starts_with_punct = (
        end < len(chunks) and chunks[end].text[:1] in NO_LINE_START
    )
    return not (ends_with_open or starts_with_punct)


def _split_costs(lines: list[str]) -> float:
    """行末・行頭の禁則ペナルティ。"""
    cost = 0.0
    for i, line in enumerate(lines):
        if not line:
            continue
        last = line[-1]
        if last in NO_LINE_END:
            cost += 100.0
        if i > 0 and line[0] in NO_LINE_START:
            cost += 100.0
        if i < len(lines) - 1 and last in COMMA:
            cost -= 0.8
    return cost


def wrap_text(
    text: str,
    max_width: float = 16.0,
    max_lines: int = 2,
) -> list[str]:
    """文節境界を優先して, バランスよく改行する。

    Args:
        text: 改行対象。改行文字は事前に除去してある前提。
        max_width: 1行の最大幅 (全角換算)。
        max_lines: 最大行数。

    Returns:
        行のリスト。
    """
    text = text.replace("\n", "").strip()
    if not text:
        return []

    chunks = chunk_bunsetsu(text)
    if not chunks:
        return [text]

    # 幅上限を超える文節は文字単位に割る
    expanded: list[Chunk] = []
    for c in chunks:
        if c.width <= max_width or len(c.text) <= 1:
            expanded.append(c)
            continue
        pos = c.start
        for piece in break_long_token(c.text, max_width):
            expanded.append(Chunk(piece, pos, pos + len(piece)))
            pos += len(piece)
    chunks = expanded

    n = len(chunks)
    widths = [c.width for c in chunks]
    total = sum(widths)
    if total <= max_width and "\n" not in text:
        return [text]

    max_lines = max(1, min(max_lines, n))
    # 必要な行数 (幅だけから見た下限)
    need = max(1, min(max_lines, int(-(-total // max_width))))

    def solve(n_lines: int, *, strict: bool) -> tuple[float, list[str]] | None:
        """n_lines 行に分割する。strict なら禁則違反の遷移を捨てる。"""
        ideal = total / n_lines
        INF = float("inf")
        dp = [[INF] * (n + 1) for _ in range(n_lines + 1)]
        back: list[list[int]] = [[-1] * (n + 1) for _ in range(n_lines + 1)]
        dp[0][0] = 0.0
        for k in range(1, n_lines + 1):
            for i in range(1, n + 1):
                w = 0.0
                for j in range(i - 1, -1, -1):
                    w += widths[j]
                    if dp[k - 1][j] == INF:
                        continue
                    if strict and not _line_allowed(chunks, j, i):
                        continue
                    cost = dp[k - 1][j] + _line_cost(w, ideal, max_width)
                    if cost < dp[k][i]:
                        dp[k][i] = cost
                        back[k][i] = j
        if dp[n_lines][n] == INF:
            return None
        lines: list[str] = []
        i = n
        for k in range(n_lines, 0, -1):
            j = back[k][i]
            if j < 0:
                return None
            lines.append("".join(c.text for c in chunks[j:i]))
            i = j
        lines.reverse()
        if len(lines) != n_lines:
            return None
        return dp[n_lines][n], lines

    best: tuple[float, list[str]] | None = None
    for n_lines in range(need, max_lines + 1):
        # まず禁則を守る分割だけを探し, 不可能なときだけペナルティ方式に落とす
        solution = solve(n_lines, strict=True)
        if solution is None:
            solution = solve(n_lines, strict=False)
        if solution is None:
            continue
        cost, lines = solution
        cost += _split_costs(lines)
        # 行数が少ない方をわずかに優遇
        cost += n_lines * 1.5
        if best is None or cost < best[0]:
            best = (cost, lines)

    if best is None:
        return [text]
    return [ln for ln in best[1] if ln]
