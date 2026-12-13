from __future__ import annotations

import itertools

import pytest

from jimaku.cue import (
    CueOptions,
    Word,
    build_cues,
    clean_words,
    split_sentences,
    timing_issues,
)


def w(text: str, start: float, end: float) -> Word:
    return Word(text=text, start=start, end=end)


def mimic(text: str, t0: float, per_char: float = 0.16, gaps: dict[int, float] | None = None) -> list[Word]:
    """1文字ずつ等間隔で並べた擬似単語列。``gaps`` は「その文字の前に空ける秒数」。"""
    gaps = gaps or {}
    words: list[Word] = []
    t = t0
    for i, ch in enumerate(text):
        t += gaps.get(i, 0.0)
        words.append(w(ch, round(t, 3), round(t + per_char, 3)))
        t += per_char
    return words


# --- 前出し防止 (最重要) --------------------------------------------------


def test_cue_does_not_show_text_before_it_is_spoken() -> None:
    """無音を挟んだ後半が, 前半と同時に表示されないこと。"""
    # 「今日はいい天気ですね。」(0.0-1.3) → 0.9s 無音 → 「散歩でもしませんか。」
    first = mimic("今日はいい天気ですね。", 0.0)
    second = mimic("散歩でもしませんか。", 2.16)
    words = first + second

    cues = build_cues(words, CueOptions())
    assert len(cues) >= 2

    # 2枚目の字幕が 1枚目と同時に出ていないこと
    assert cues[1].start >= 2.0
    assert all(c.start <= 2.0 for c in cues[:1])


def test_cue_start_matches_first_spoken_word() -> None:
    words = mimic("今日はいい天気ですね。", 0.0)
    cues = build_cues(words, CueOptions())
    assert cues[0].start == pytest.approx(words[0].start, abs=0.01)


def test_long_pause_forces_new_cue() -> None:
    words = mimic("はい", 0.0) + mimic("そうです", 3.0)
    cues = build_cues(words, CueOptions(sentence_gap=0.55))
    assert len(cues) == 2
    assert cues[1].start >= 3.0


def test_comma_pause_forces_new_cue() -> None:
    text = "東京から大阪まで新幹線で移動する場合、だいたい二時間半かかります。"
    comma = text.index("、") + 1
    words = mimic(text, 0.0, gaps={comma: 0.45})
    cues = build_cues(words, CueOptions(comma_gap=0.28, max_cue_width=100, max_line_width=40))
    assert len(cues) == 2
    # 読点の後の字幕は, ポーズが明けてから出る
    assert cues[1].start >= cues[0].end


def test_no_cue_contains_words_outside_its_span() -> None:
    """各キューが, 自分の表示時間内に発話された語だけで構成されていること。"""
    text = "今日はいい天気ですね。ちょっと散歩でもしませんか。駅前の新しいカフェに行ってみたいんですよ。"
    words = mimic(text, 0.0)
    cues = build_cues(words, CueOptions())

    pos = 0
    for cue in cues:
        n = len(cue.text)
        span = words[pos : pos + n]
        assert "".join(x.text for x in span) == cue.text, (
            f"キュー {cue.text!r} が単語列と一致しません"
        )
        # 表示開始は最初の語の直前まで (lead_in=0)
        assert cue.start >= span[0].start - 0.01
        pos += n
    assert pos == len(words)


# --- タイミング規則 -------------------------------------------------------


def test_min_duration_is_respected() -> None:
    words = mimic("はい", 0.0, per_char=0.12)
    cues = build_cues(words, CueOptions(min_duration=1.0, tail=0.2))
    assert cues[0].duration >= 1.0


def test_cues_never_overlap() -> None:
    text = "あ" * 3 + "。" + "い" * 3 + "。" + "う" * 3 + "。"
    words = mimic(text, 0.0)
    cues = build_cues(words, CueOptions(min_duration=1.5))
    for a, b in itertools.pairwise(cues):
        assert a.end <= b.start + 1e-6


def test_max_duration_is_respected() -> None:
    words = mimic("あ" * 120, 0.0, per_char=0.1)
    cues = build_cues(words, CueOptions(max_duration=5.0, max_cue_width=10, max_line_width=10))
    assert all(c.duration <= 5.0 + 0.35 for c in cues)


def test_reading_speed_is_capped_when_room_exists() -> None:
    # 長い無音のあとに一気に喋る想定
    words = mimic("あ" * 20, 0.0, per_char=0.05)
    words += mimic("い", 10.0)
    cues = build_cues(words, CueOptions(max_cps=12.0, tail=0.0))
    assert cues[0].cps <= 12.0 + 1.0


def test_tail_extends_end_after_speech() -> None:
    words = mimic("はい。", 0.0)
    cues = build_cues(words, CueOptions(tail=0.4, min_duration=0.1))
    assert cues[0].end >= words[-1].end + 0.4 - 1e-6


def test_lead_in_can_advance_display() -> None:
    words = mimic("はい。", 2.0)
    cues = build_cues(words, CueOptions(lead_in=0.3, min_duration=0.1, tail=0.0))
    assert cues[0].start == pytest.approx(words[0].start - 0.3, abs=0.01)


# --- 正規化 ---------------------------------------------------------------


def test_clean_words_removes_duplicate_hallucination() -> None:
    # hallucination は「同じ時刻で再生される」のが特徴
    words = [
        w("今日は", 0.0, 0.4),
        w("今日は", 0.0, 0.4),
        w("いい天気", 0.8, 1.4),
    ]
    cleaned = clean_words(words)
    assert "".join(x.text for x in cleaned) == "今日はいい天気"


def test_clean_words_keeps_repetition_with_progressing_time() -> None:
    # 時間が進んでいる繰り返しは正当な発話
    words = [w("今日は", 0.0, 0.4), w("今日は", 0.5, 0.9), w("いい天気", 1.0, 1.4)]
    cleaned = clean_words(words)
    assert "".join(x.text for x in cleaned) == "今日は今日はいい天気"


def test_clean_words_fixes_backwards_time() -> None:
    words = [w("あ", 1.0, 1.5), w("い", 0.2, 0.4)]
    cleaned = clean_words(words)
    assert cleaned[1].start >= cleaned[0].end


def test_clean_words_drops_spaces_in_japanese() -> None:
    words = [w(" 駅前", 0.0, 0.4), w("の", 0.4, 0.5)]
    cleaned = clean_words(words)
    assert cleaned[0].text == "駅前"


# --- 文分割 ---------------------------------------------------------------


def test_split_sentences_on_maru() -> None:
    words = mimic("はい。いいえ。", 0.0)
    sentences = split_sentences(words, CueOptions())
    assert len(sentences) == 2


def test_split_sentences_keeps_closing_bracket() -> None:
    # 「。」の直後が閉じ括弧なら, そこで文を切らない
    words = mimic("「そうですか。」と言った。次です。", 0.0)
    sentences = split_sentences(words, CueOptions())
    first = "".join(x.text for x in sentences[0])
    assert first == "「そうですか。」と言った。"
    assert len(sentences) == 2


# --- 行数・幅 -------------------------------------------------------------


def test_cue_never_exceeds_max_lines() -> None:
    text = "この動画では字幕を自動で作る方法をわかりやすく紹介していきます。"
    words = mimic(text, 0.0)
    cues = build_cues(words, CueOptions(max_line_width=12, max_lines=2, max_cue_width=24))
    for cue in cues:
        assert len(cue.lines) <= 2


def test_empty_input_returns_no_cues() -> None:
    assert build_cues([]) == []


def test_clean_words_keeps_legitimate_repeated_char() -> None:
    # 「いい」「ますます」のような正当な繰り返しは消してはいけない
    words = mimic("今日はいい天気ですね。", 0.0)
    cleaned = clean_words(words)
    assert "".join(x.text for x in cleaned) == "今日はいい天気ですね。"


def test_clean_words_drops_repeated_block() -> None:
    # 同じ時刻で丸ごと再生されるループ
    block = mimic("そうですね。", 0.0)
    words = block + [w(x.text, x.start, x.end) for x in block]
    cleaned = clean_words(words)
    assert "".join(x.text for x in cleaned) == "そうですね。"


# --- 断片化の防止 ---------------------------------------------------------


def test_short_lead_in_is_not_a_standalone_cue() -> None:
    """「まず、」だけで1枚の字幕にならないこと。"""
    words = mimic("まず、", 0.0) + mimic("コマンドラインで入力してください。", 1.0)
    cues = build_cues(words, CueOptions())
    assert len(cues) == 1
    assert cues[0].text.startswith("まず、")


def test_long_silence_still_splits_short_utterance() -> None:
    words = mimic("はい", 0.0) + mimic("そうです", 4.0)
    cues = build_cues(words, CueOptions())
    assert len(cues) == 2


def test_no_tiny_fragment_cues_remain() -> None:
    text = (
        "まず、コマンドラインで実行します。"
        "すると、音声認識が始まります。"
        "また、設定ファイルでも変更できます。"
    )
    words = mimic(text, 0.0)
    cues = build_cues(words, CueOptions())
    for cue in cues:
        # 3文字以下の字幕は, どうしても分割できない場合のみ許容
        assert cue.width >= 3.5 or len(cues) == 1


def test_cue_never_starts_before_its_first_word() -> None:
    text = "このツールは、動画の音声を自動で認識して、字幕ファイルを作成します。"
    words = mimic(text, 0.0, gaps={8: 0.6})
    cues = build_cues(words, CueOptions())
    pos = 0
    for cue in cues:
        n = len(cue.text)
        first = words[pos]
        assert cue.start >= first.start - 0.05
        pos += n


# --- P1: 「遅出し」の回帰テスト -------------------------------------------


def _mimic(text: str, t0: float = 0.0, per: float = 0.12) -> list[Word]:
    out: list[Word] = []
    t = t0
    for ch in text:
        out.append(Word(start=round(t, 3), end=round(t + per, 3), text=ch))
        t += per
    return out


def test_next_cue_start_is_never_delayed() -> None:
    """どの分割になっても, 各キューの開始はその最初の語の開始と一致する。

    以前は min_duration で1枚目を伸ばし, そのぶん2枚目を遅らせていた（遅出し）。
    結合方針が変わってもこの不変条件は崩してはいけない。
    """
    words = _mimic("はい。") + _mimic("そうですね、たしかにそうだと思います。", 0.48)
    cues = build_cues(words, CueOptions(min_duration=2.0, tail=0.4))
    assert cues
    pos = 0
    for cue in cues:
        assert cue.start == pytest.approx(words[pos].start, abs=0.02), (
            f"キューの開始が発話より遅れています: {cue.text!r}"
        )
        pos += len(cue.text)
    assert pos == len(words)


def test_short_consecutive_utterances_are_merged() -> None:
    """読めないほど詰まったら, 遅らせるのではなく1枚にまとめる。"""
    words = _mimic("はい。") + _mimic("そうです。", 0.48)
    cues = build_cues(words, CueOptions(min_duration=1.0, tail=0.2))
    assert len(cues) == 1
    assert cues[0].text == "はい。そうです。"
    assert cues[0].start == pytest.approx(0.0, abs=0.01)


def test_unreadable_cues_are_reported_not_silently_degraded() -> None:
    """どんな分割でも読めない場合は, 黙って劣化せず件数を報告する。"""
    # 60文字を1秒で喋る想定 → どの分割でも max_cps を超える
    words = _mimic("あ" * 60, 0.0, per=1.0 / 60)
    opts = CueOptions(max_cps=14.0, max_cue_width=32, max_line_width=16)
    cues = build_cues(words, opts)
    assert timing_issues(cues, opts)["too_fast"] >= 1


def test_no_cue_starts_before_speech_even_after_merging() -> None:
    words = _mimic("はい。") + _mimic("そうです。", 0.48)
    cues = build_cues(words, CueOptions())
    assert all(c.start >= -1e-6 for c in cues)
    assert cues[0].start == pytest.approx(0.0, abs=0.01)


def test_max_duration_includes_tail() -> None:
    """tail を足した結果が max_duration を超えないこと。"""
    words = _mimic("あ" * 60, 0.0, per=0.1)
    opts = CueOptions(max_duration=3.0, tail=0.5, max_cue_width=10, max_line_width=10)
    cues = build_cues(words, opts)
    assert all(c.duration <= 3.0 + 1e-6 for c in cues)


def test_trailing_fragment_is_merged_into_previous_cue() -> None:
    """幅上限の目安を少し超えても, 末尾の短い断片は前の字幕に吸収する。

    「...完成」/「します。」 のような分割は読みにくい。
    行数×行幅に収まるなら結合する。
    """
    text = "すると、音声認識が始まり、数秒でSRTファイルが完成します。"
    words = mimic(text, 0.0)
    opts = CueOptions(max_line_width=16, max_lines=2, max_cue_width=28)
    cues = build_cues(words, opts)
    assert len(cues) == 1, [c.text for c in cues]
    assert cues[0].text.endswith("完成します。")
    assert len(cues[0].lines) <= 2


def test_fast_repeated_chars_are_not_dropped() -> None:
    """速い発話の連続同文字を重複として消さない。

    「あ」60文字を1秒で喋ると1文字あたり約17ms。以前は重複判定の許容
    0.05秒に引っかかり, 60文字が16文字まで欠落していた。
    """
    words = [Word(start=round(i / 60, 4), end=round((i + 1) / 60, 4), text="あ") for i in range(60)]
    cleaned = clean_words(words)
    assert "".join(x.text for x in cleaned) == "あ" * 60


def test_dp_does_not_leave_trailing_fragment() -> None:
    """貪欲詰めだと末尾に残っていた断片が, DP で解消されること。"""
    text = "このツールは、動画の音声を自動で認識して、字幕ファイルを作成します。"
    words = mimic(text, 0.0)
    opts = CueOptions(max_line_width=16, max_lines=2, max_cue_width=28)
    cues = build_cues(words, opts)
    for cue in cues:
        assert cue.width >= opts.min_cue_width, (
            f"断片が残っています: {cue.lines}"
        )
