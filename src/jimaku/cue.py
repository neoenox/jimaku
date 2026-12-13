"""単語タイムスタンプから字幕キューを組み立てる.

品質の要点は2つ。

1. **前出しの防止** — Whisper のセグメント丸ごとではなく *単語の開始時刻* を
   使ってキューを作る。長い無音や読点のポーズで必ずキューを切るので,
   「まだ喋っていない言葉」が先に表示されない。
2. **自然な改行** — 文節境界を優先する (:mod:`jimaku.bunsetsu`)。

処理の流れ::

    Word[] → clean → 文分割 → キュー分割 → タイミング補正 → 改行
"""

from __future__ import annotations

import unicodedata  # noqa: F401  (下流のコードが使う場合に備えた再輸出は行わない)
from dataclasses import dataclass, field, replace

from .bunsetsu import chunk_bunsetsu, wrap_text
from .text import (
    COMMA,
    is_sentence_end,
    looks_japanese,
    text_width,
)


@dataclass
class Word:
    """音声認識が返す単語 (日本語ではほぼ1文字単位)。"""

    start: float
    end: float
    text: str
    prob: float = 1.0


@dataclass
class Cue:
    """1枚の字幕。"""

    start: float
    end: float
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(self.lines)

    @property
    def width(self) -> float:
        return text_width(self.text)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def cps(self) -> float:
        """1秒あたりの全角文字数。"""
        return self.width / self.duration if self.duration > 0 else 0.0


@dataclass
class CueOptions:
    """字幕生成のチューニングパラメータ。"""

    # 見た目
    max_line_width: float = 16.0
    max_lines: int = 2
    max_cue_width: float = 28.0

    # 時間
    min_duration: float = 1.0
    max_duration: float = 7.0
    lead_in: float = 0.0
    tail: float = 0.20
    min_gap: float = 0.05
    max_cps: float = 14.0
    # これ未満の表示秒数になるくらいなら, 隣のキューと結合する
    min_readable: float = 0.7

    # 分割のしきい値
    sentence_gap: float = 0.55
    comma_gap: float = 0.28
    max_sentence_duration: float = 12.0
    max_sentence_width: float = 60.0

    # 断片化の防止
    # 読点のあとで切るのは, それなりの長さがたまってからにする
    comma_break_min: float = 12.0
    # これ未満の幅のキューは隣と併合する
    min_cue_width: float = 8.0

    # 後処理
    merge_short_width: float = 3.0

    def normalized(self) -> CueOptions:
        opts = replace(self)
        opts.max_line_width = max(6.0, float(opts.max_line_width))
        opts.max_lines = max(1, int(opts.max_lines))
        opts.max_cue_width = max(
            opts.max_line_width, float(opts.max_cue_width)
        )
        opts.max_cue_width = min(
            opts.max_cue_width, opts.max_line_width * opts.max_lines
        )
        opts.min_duration = max(0.1, float(opts.min_duration))
        opts.max_duration = max(opts.min_duration, float(opts.max_duration))
        # 負値を許すと「発話が終わる前に字幕が消える」「開始が遅れる」ため,
        # 0 以上に丸める。
        opts.tail = min(2.0, max(0.0, float(opts.tail)))
        opts.lead_in = min(2.0, max(0.0, float(opts.lead_in)))
        opts.min_gap = min(1.0, max(0.0, float(opts.min_gap)))
        opts.max_cps = max(0.0, float(opts.max_cps))
        return opts


# --- 1. 正規化 ------------------------------------------------------------


def _is_dup(prev: Word, cur: Word) -> bool:
    """Whisper のループ hallucination かどうかを判定する。

    同じ語が連続して現れるだけでは不十分 (「いい」「ますます」は正当)。
    ・複数文字の語がすき間なく繰り返す → ループ
    ・1文字の語が *同じ開始時刻* で繰り返す → ループ
    の両方を対象にする。
    """
    if cur.text != prev.text:
        return False
    # ループは「同じ時刻で再生される」または「前の語と重なる」。
    # 時間が進んでいる場合は正当な繰り返し (「いい」「ますます」,
    # 速い発話の連続同文字) なので消してはいけない。
    return abs(cur.start - prev.start) <= 0.005 or cur.start < prev.end - 0.01


def _drop_repeated_blocks(words: list[Word], max_block: int = 12) -> list[Word]:
    """同じ語句ブロックが即座に繰り返されたら, 2回目以降を捨てる。"""
    out: list[Word] = []
    for w in words:
        out.append(w)
        n = len(out)
        for size in range(2, min(max_block, n // 2) + 1):
            first = out[n - 2 * size : n - size]
            second = out[n - size :]
            if [x.text for x in first] != [x.text for x in second]:
                continue
            # 全部同じ文字の繰り返し (「あああ…」) は正当な発話なので残す
            if len({x.text for x in first}) < 2:
                continue
            # ループ hallucination は「同じ時刻で再生される」か
            # 「1ブロック目と重なる」のが特徴。正当な言い直しは時間が
            # 進むので消してはいけない。
            replay = (
                abs(second[0].start - first[0].start) <= 0.005
                or second[0].start < first[-1].end - 0.01
            )
            if replay:
                del out[n - size :]
                break
    return out


def _prepare(words: list[Word]) -> list[Word]:
    """空白を整え, 空の語を落とす。"""
    out: list[Word] = []
    for w in words:
        text = w.text
        if not text:
            continue
        if looks_japanese(text):
            text = text.replace(" ", "").replace("\u3000", "")
        else:
            text = " ".join(text.split())
        if not text:
            continue
        start = max(0.0, float(w.start))
        out.append(
            Word(start=start, end=max(start, float(w.end)), text=text, prob=w.prob)
        )
    return out


def _drop_duplicate_words(words: list[Word]) -> list[Word]:
    """同じ語が同じ時刻で重複したら1つにまとめる (ループ hallucination)。"""
    out: list[Word] = []
    for w in words:
        if out and _is_dup(out[-1], w):
            out[-1].end = max(out[-1].end, w.end)
            continue
        out.append(w)
    return out


def _clamp_monotonic(words: list[Word]) -> list[Word]:
    """時刻の逆行をならす。"""
    out: list[Word] = []
    for w in words:
        start, end = w.start, w.end
        if out and start < out[-1].end - 0.02:
            start = out[-1].end
            end = max(start, end)
        out.append(Word(start=start, end=end, text=w.text, prob=w.prob))
    return out


def clean_words(words: list[Word]) -> list[Word]:
    """空白・重複・時刻の逆行をならす。

    重複の判定は「同じ時刻で再生されたこと」を条件にするため, 時刻の
    逆行補正より **前** に行う。補正するとリプレイの署名が壊れ,
    ループを取りこぼす / 正当な繰り返しを消す のどちらも起きる。
    """
    prepared = _prepare(words)
    deduped = _drop_duplicate_words(prepared)
    blocks = _drop_repeated_blocks(deduped)
    return _clamp_monotonic(blocks)


# --- 2. 文分割 ------------------------------------------------------------


def split_sentences(words: list[Word], opts: CueOptions) -> list[list[Word]]:
    """文末記号・無音・長さで文に切る。"""
    sentences: list[list[Word]] = []
    cur: list[Word] = []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = (nxt.start - w.end) if nxt else float("inf")
        width = sum(text_width(x.text) for x in cur)
        dur = cur[-1].end - cur[0].start

        ended = is_sentence_end(w.text)
        # 「〜。」の直後に閉じ括弧が続く場合はまだ文末ではない
        if ended and nxt is not None and nxt.text[:1] in "」』）】〉》〕｝”’":
            ended = False

        # 短い断片では切らない ("まず、" だけの字幕を作らない)。
        # ただし長い無音なら, 短くても文の区切りとみなす。
        gap_split = gap >= opts.sentence_gap and (
            width >= opts.min_cue_width or gap >= opts.sentence_gap * 2
        )

        if (
            ended
            or gap_split
            or width >= opts.max_sentence_width
            or dur >= opts.max_sentence_duration
        ):
            sentences.append(cur)
            cur = []
    if cur:
        sentences.append(cur)
    return sentences


# --- 3. キュー分割 --------------------------------------------------------


@dataclass
class _Piece:
    """文節1つと, それが占める単語の範囲。"""

    text: str
    width: float
    word_from: int
    word_to: int


def _pieces(sentence: list[Word]) -> list[_Piece]:
    """文を文節に分け, 各文節を単語インデックスに対応づける。"""
    joined = "".join(w.text for w in sentence)
    if not joined:
        return []

    # 文字位置 → 単語インデックス
    char_to_word: list[int] = []
    for idx, w in enumerate(sentence):
        char_to_word.extend([idx] * len(w.text))
    if len(char_to_word) != len(joined):
        return [
            _Piece(
                text=joined,
                width=text_width(joined),
                word_from=0,
                word_to=len(sentence) - 1,
            )
        ]

    out: list[_Piece] = []
    for c in chunk_bunsetsu(joined):
        if c.start >= len(char_to_word) or c.end <= c.start:
            continue
        out.append(
            _Piece(
                text=c.text,
                width=c.width,
                word_from=char_to_word[c.start],
                word_to=char_to_word[min(c.end, len(joined)) - 1],
            )
        )
    return out


#: 字幕1枚あたりの固定コスト (枚数が増えるほど不利)
_CUE_COST = 6.0
#: 断片 (min_cue_width 未満) を作るペナルティ
_FRAGMENT_COST = 60.0
#: 目標とする埋まり具合
_FILL_TARGET = 0.9


def _group_cost(width: float, capacity: float, opts: CueOptions) -> float:
    """1枚ぶんのコスト。断片を作らず, 枚数を抑え, ほどよく埋める。"""
    cost = _CUE_COST
    if width < opts.min_cue_width:
        cost += _FRAGMENT_COST
    fill = width / capacity if capacity > 0 else 1.0
    cost += (fill - _FILL_TARGET) ** 2 * 12.0
    if width > capacity:
        cost += (width - capacity) ** 2 * 50.0
    return cost


def _pause_segments(
    pieces: list[_Piece], sentence: list[Word], opts: CueOptions
) -> list[list[_Piece]]:
    """読点のあとに十分なポーズがある位置で, まず大きく区切る。

    ここで切るのは「長い無音の間に字幕を出し続けない」ため。
    区切った中で DP により詰め直す。
    """
    segments: list[list[_Piece]] = []
    cur: list[_Piece] = []
    width = 0.0
    for i, p in enumerate(pieces):
        cur.append(p)
        width += p.width
        if i + 1 >= len(pieces):
            break
        nxt = pieces[i + 1]
        gap = sentence[nxt.word_from].start - sentence[p.word_to].end
        if (
            p.text[-1:] in COMMA
            and gap >= opts.comma_gap
            and width >= opts.comma_break_min
            and (width + nxt.width) > opts.comma_break_min
        ):
            segments.append(cur)
            cur, width = [], 0.0
    if cur:
        segments.append(cur)
    return segments


def _dp_groups(
    segment: list[_Piece], sentence: list[Word], opts: CueOptions
) -> list[list[_Piece]]:
    """区間分割の DP。

    幅・時間の制約を満たす切り方のうち, 「断片が少ない・枚数が少ない・
    ほどよく埋まる」ものを選ぶ。貪欲だと, 幅上限まで埋めた最後に
    短い断片が残る。
    """
    n = len(segment)
    if n <= 1:
        return [segment]

    capacity = merge_capacity(opts)
    INF = float("inf")
    best = [INF] * (n + 1)
    back = [-1] * (n + 1)
    best[0] = 0.0

    for i in range(1, n + 1):
        width = 0.0
        for j in range(i - 1, -1, -1):
            width += segment[j].width
            single = j == i - 1
            # 1文節だけなら幅超過も許す (それ以上は分割できない)
            if not single and width > capacity:
                break
            start_t = sentence[segment[j].word_from].start
            end_t = sentence[segment[i - 1].word_to].end
            if not single and (end_t - start_t) > opts.max_duration:
                break
            if best[j] == INF:
                continue
            cost = best[j] + _group_cost(width, capacity, opts)
            if cost < best[i]:
                best[i] = cost
                back[i] = j

    if back[n] < 0:
        return [segment]
    groups: list[list[_Piece]] = []
    i = n
    while i > 0:
        j = back[i]
        groups.append(segment[j:i])
        i = j
    groups.reverse()
    return groups


def split_into_cues(sentence: list[Word], opts: CueOptions) -> list[list[Word]]:
    """1文を字幕1枚に収まる単位へ分割する。

    読点後のポーズで大きく区切ったうえで, 各区間を DP で詰め直す。
    幅と時間の制約を守りつつ, 末尾に短い断片が残らないようにする。
    """
    if not sentence:
        return []
    pieces = _pieces(sentence)
    if not pieces:
        return [sentence]

    groups: list[list[_Piece]] = []
    for segment in _pause_segments(pieces, sentence, opts):
        groups.extend(_dp_groups(segment, sentence, opts))

    groups = _repair_fragments(groups, sentence, opts)

    out: list[list[Word]] = []
    for g in groups:
        i = g[0].word_from
        j = g[-1].word_to
        out.append(sentence[i : j + 1])
    return [s for s in out if s]


def _group_width(group: list[_Piece]) -> float:
    return sum(p.width for p in group)


def merge_capacity(opts: CueOptions) -> float:
    """結合してよい上限幅。

    ``max_cue_width`` は目安で, 実際に表示できるのは
    ``max_line_width × max_lines`` まで。断片字幕を作るくらいなら
    その範囲で結合したほうが読みやすい。
    """
    return max(opts.max_cue_width, opts.max_line_width * opts.max_lines)


def _repair_fragments(
    groups: list[list[_Piece]], sentence: list[Word], opts: CueOptions
) -> list[list[_Piece]]:
    """短すぎる断片 ("まず、" "すると、" など) を隣のキューに吸収する。"""
    if len(groups) < 2:
        return groups

    capacity = merge_capacity(opts)

    def fits(a: list[_Piece], b: list[_Piece]) -> bool:
        if _group_width(a) + _group_width(b) > capacity:
            return False
        span = sentence[b[-1].word_to].end - sentence[a[0].word_from].start
        return span <= opts.max_duration

    merged: list[list[_Piece]] = []
    for g in groups:
        if merged and _group_width(g) < opts.min_cue_width and fits(merged[-1], g):
            merged[-1] = merged[-1] + g
            continue
        merged.append(g)

    # 先頭が短い場合は次と結合する
    if (
        len(merged) >= 2
        and _group_width(merged[0]) < opts.min_cue_width
        and fits(merged[0], merged[1])
    ):
        merged[0] = merged[0] + merged[1]
        merged.pop(1)
    return merged


# --- 4. タイミング補正 ----------------------------------------------------


def _apply_ends(cues: list[Cue], opts: CueOptions) -> None:
    """発話時刻を動かさずに, 各キューの終端だけを決める。

    終端は「発話終了 + tail」を基本に, 最低表示時間と最大読み速度を
    満たす長さまで伸ばす。ただし次のキューとは重ならず,
    max_duration も超えない。**次のキューの開始時刻は一切動かさない。**
    """
    n = len(cues)
    for i, cue in enumerate(cues):
        start = cue.start
        speech_end = cue.end

        need = cue.width / opts.max_cps if opts.max_cps > 0 else 0.0
        target = max(speech_end + opts.tail, start + max(opts.min_duration, need))
        # 次の字幕と重ならない上限
        limit = (
            cues[i + 1].start - opts.min_gap if i + 1 < n else float("inf")
        )
        # 上限は tail 込みで max_duration に収め, 次とも重ねない
        end = min(target, start + opts.max_duration, limit)
        # 下限は「重ならない範囲でだけ」持ち上げる。
        # ここで limit を無視すると, 次の字幕が近いときに重なりができる。
        cue.end = max(end, min(start + 0.12, limit))
        # どうしても詰まっている場合はゼロ長にする (報告対象)。
        # 次のキューは必ず start 以降なので, これで重なりは生じない。
        cue.end = max(cue.end, start)


def _merge_too_fast(cues: list[Cue], opts: CueOptions) -> list[Cue]:
    """読む時間が取れないほど詰まったキューを結合する。

    短い発話が連続する会話では, 「1枚ずつ出して次の開始を遅らせる」と
    字幕が発話からずれる。発話時刻を守る代わりに, ここで1枚にまとめる。
    """
    changed = True
    while changed and len(cues) > 1:
        changed = False
        out: list[Cue] = []
        for cue in cues:
            if out:
                prev = out[-1]
                crowded = (cue.start - prev.start) < opts.min_readable
                short_prev = prev.end - prev.start < opts.min_readable
                span = max(prev.end, cue.end) - prev.start
                if (
                    short_prev
                    and crowded
                    and prev.width + cue.width <= merge_capacity(opts)
                    and span <= opts.max_duration
                ):
                    out[-1] = Cue(
                        start=prev.start,
                        end=max(prev.end, cue.end),
                        lines=wrap_text(
                            prev.text + cue.text,
                            opts.max_line_width,
                            opts.max_lines,
                        ),
                    )
                    changed = True
                    continue
            out.append(cue)
        cues = out
    return cues


def timing_issues(cues: list[Cue], opts: CueOptions) -> dict[str, int]:
    """制約を満たせなかったキューの件数を返す。

    「どうしても読めない / 短すぎる」場合に黙って劣化させず,
    呼び出し側で警告できるようにするためのもの。
    """
    too_short = 0
    too_fast = 0
    for cue in cues:
        dur = cue.end - cue.start
        if dur + 1e-6 < opts.min_duration:
            too_short += 1
        if opts.max_cps > 0 and cue.cps > opts.max_cps + 1e-6:
            too_fast += 1
    return {"too_short": too_short, "too_fast": too_fast}


def refine_timing(cues: list[Cue], opts: CueOptions) -> list[Cue]:
    """表示開始・終了時刻を決める。

    設計方針:
      1. **開始時刻は発話のまま** — 前の字幕の都合で後ろへずらさない。
         ずらすと「遅出し」になり, 前出しを避けた意味がなくなる。
      2. **終了時刻を前から詰める** — 重なりは常に手前側で解消する。
      3. **読めないほど詰まったら結合する** — 速度制約を発話時刻より
         優先しない (:func:`_merge_too_fast`)。
    """
    if not cues:
        return cues

    # 1. 開始時刻を発話にアンカーする
    for cue in cues:
        cue.start = max(0.0, cue.start - max(0.0, opts.lead_in))

    # 2. 終端を決める (開始は動かさない)
    _apply_ends(cues, opts)

    # 3. 読めないほど詰まっていたら結合して作り直す
    merged = _merge_too_fast(cues, opts)
    if len(merged) != len(cues):
        _apply_ends(merged, opts)
    return merged


def merge_short_cues(cues: list[Cue], opts: CueOptions) -> list[Cue]:
    """極端に短い字幕を隣に吸収してちらつきを減らす。"""
    out: list[Cue] = []
    for cue in cues:
        if (
            out
            and cue.width <= opts.merge_short_width
            and out[-1].width + cue.width <= opts.max_cue_width
            and cue.start - out[-1].end <= 0.6
            and max(out[-1].end, cue.end) - out[-1].start <= opts.max_duration
        ):
            prev = out[-1]
            merged = prev.text + cue.text
            prev.end = max(prev.end, cue.end)
            prev.lines = wrap_text(merged, opts.max_line_width, opts.max_lines)
            continue
        out.append(cue)
    return out


# --- 5. まとめ ------------------------------------------------------------


def _merge_fragment_cues(cues: list[Cue], opts: CueOptions) -> list[Cue]:
    """文単位で切った結果できた短い断片を, 隣のキューと結合する。

    "まず、" "また、" のような短い導入句が単独で1枚の字幕になると
    ちらつきの原因になるため, 直後のキューに吸収する。
    """
    if len(cues) < 2:
        return cues

    capacity = merge_capacity(opts)

    def can_merge(a: Cue, b: Cue, max_gap: float = 0.35) -> bool:
        return (
            a.width + b.width <= capacity
            and b.start - a.end <= max_gap
            and max(a.end, b.end) - a.start <= opts.max_duration
        )

    def merged(a: Cue, b: Cue) -> Cue:
        return Cue(
            start=a.start,
            end=max(a.end, b.end),
            lines=wrap_text(a.text + b.text, opts.max_line_width, opts.max_lines),
        )

    out: list[Cue] = []
    for cue in cues:
        # 直前のキューが短い断片なら, こちらに吸収する (前方結合)
        if out and out[-1].width < opts.min_cue_width and can_merge(out[-1], cue):
            out[-1] = merged(out[-1], cue)
            continue
        out.append(cue)

    # 末尾に残った断片は直前と結合する (後方結合)
    if len(out) >= 2 and out[-1].width < opts.min_cue_width:
        tail = out.pop()
        if can_merge(out[-1], tail, max_gap=0.6):
            out[-1] = merged(out[-1], tail)
        else:
            out.append(tail)
    return out


def build_cues(words: list[Word], opts: CueOptions | None = None) -> list[Cue]:
    """単語列から最終的な字幕キュー列を作る。"""
    opts = (opts or CueOptions()).normalized()
    words = clean_words(words)
    if not words:
        return []

    cues: list[Cue] = []
    for sentence in split_sentences(words, opts):
        for group in split_into_cues(sentence, opts):
            text = "".join(w.text for w in group)
            cues.append(
                Cue(
                    start=group[0].start,
                    end=max(w.end for w in group),
                    lines=wrap_text(text, opts.max_line_width, opts.max_lines),
                )
            )

    cues = _merge_fragment_cues(cues, opts)
    cues = refine_timing(cues, opts)
    cues = merge_short_cues(cues, opts)
    return [c for c in cues if c.lines]
