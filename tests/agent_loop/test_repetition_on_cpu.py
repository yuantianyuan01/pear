# The loop detector of a turn's generated tokens (pear.agent_loop.repetition.loop_spans), on token ids built as the
# model's would be: distinct ids for ordinary text, a unit of ids repeated for a loop
import numpy as np
import pytest

from pear.agent_loop.repetition import (
    LOOP_COVERAGE,
    LOOP_MAX_PERIOD,
    LOOP_ONSET_RUN,
    LOOP_RUN_MAX_PERIOD,
    LOOP_RUN_TOKENS,
    LOOP_SHORT_RUN_MAX_PERIOD,
    LOOP_SHORT_RUN_TOKENS,
    LOOP_WINDOW,
    loop_spans,
)

PINCH, CLOSED = 7, 8  # the ids of " pinch" and " closed"


def text(n: int, first: int = 1000) -> list[int]:
    """n tokens of ordinary text: no token repeats one at a period of LOOP_MAX_PERIOD or less."""
    return list(range(first, first + n))


def repeated(unit: list[int], n: int) -> list[int]:
    """n tokens of ``unit`` over and over."""
    return (unit * (n // len(unit) + 1))[:n]


def test_a_word_repeated_over_the_window_is_a_loop_from_its_second_occurrence_to_its_last():
    turn = text(300) + repeated([PINCH], LOOP_WINDOW)

    assert loop_spans(turn) == [(301, 300 + LOOP_WINDOW)]  # the first " pinch" is the loop's unit, the second repeats


def test_a_unit_of_several_words_repeated_is_a_loop():
    turn = text(300) + repeated([PINCH, CLOSED], 1500)

    assert loop_spans(turn) == [(302, 1800)]


@pytest.mark.parametrize(("period", "loops"), [(LOOP_MAX_PERIOD, True), (LOOP_MAX_PERIOD + 1, False)])
def test_a_unit_repeats_at_a_period_of_at_most_loop_max_period(period, loops):
    turn = text(200) + repeated(text(period, first=5000), 3000)

    assert bool(loop_spans(turn)) is loops


def test_a_loop_the_turn_left_ends_at_its_last_repeat_before_the_recovery_and_the_action():
    # thinking, a loop, then more thinking and the action: none of what follows the loop is of it
    turn = text(500) + repeated([PINCH], 1200) + text(600, first=3000)

    assert loop_spans(turn) == [(501, 1700)]


def test_separate_loops_of_a_turn_are_each_a_span():
    turn = (
        text(300) + repeated([PINCH], 1200) + text(800, first=3000) + repeated([CLOSED], 1500) + text(100, first=9000)
    )

    assert loop_spans(turn) == [(301, 1500), (2301, 3800)]


def varied(n: int) -> list[int]:
    """n tokens of " pinch" with a " closed" every 25th: no run of LOOP_RUN_TOKENS, 23 of every 25 tokens repeat."""
    return [CLOSED if index % 25 == 24 else PINCH for index in range(n)]


def test_a_varied_loop_shorter_than_the_window_is_none():
    # no run, and the window's repeats fall short of LOOP_COVERAGE
    loop_n = int(LOOP_COVERAGE * LOOP_WINDOW) - 10
    turn = text(1000) + varied(loop_n) + text(1000, first=3000)

    assert loop_spans(turn) == []


def test_a_turn_shorter_than_the_window_has_a_run_s_loop_alone():
    assert loop_spans(text(300) + varied(LOOP_WINDOW - 400)) == []
    assert loop_spans(text(300) + repeated([PINCH], LOOP_WINDOW - 400)) == [(301, LOOP_WINDOW - 100)]


@pytest.mark.parametrize(("repeats", "loops"), [(LOOP_SHORT_RUN_TOKENS, True), (LOOP_SHORT_RUN_TOKENS - 1, False)])
def test_a_word_repeated_is_a_loop_from_loop_run_tokens_repeats_on(repeats, loops):
    # " pinch" once, then ``repeats`` times more, each the token before it, then thinking that goes on
    turn = text(300) + [PINCH] * (repeats + 1) + text(300, first=5000)

    assert loop_spans(turn) == ([(301, 301 + repeats)] if loops else [])


@pytest.mark.parametrize("period", range(2, LOOP_RUN_MAX_PERIOD + 1))
def test_a_unit_of_up_to_loop_run_max_period_tokens_repeated_over_a_run_is_a_loop_from_its_first_repeat(period):
    threshold = LOOP_SHORT_RUN_TOKENS if period <= LOOP_SHORT_RUN_MAX_PERIOD else LOOP_RUN_TOKENS
    unit = text(period, first=5000)
    turn = text(300) + repeated(unit, period + threshold) + text(300, first=8000)

    assert loop_spans(turn) == [(300 + period, 300 + period + threshold)]


def test_a_unit_longer_than_loop_run_max_period_repeated_short_of_the_window_is_none():
    unit = text(LOOP_RUN_MAX_PERIOD + 1, first=5000)

    assert loop_spans(text(300) + repeated(unit, 500) + text(300, first=8000)) == []


def test_short_natural_repetitions_are_none():
    # " 0, 0, 0" in coordinates and a list of positions, a word said twice, a json action, a separator line: as the
    # model's tokenizer has them (" 0" ","; one token per json key and syntax mark)
    zeros = [15, 11, 220] * 12  # "0, 0, 0, ..." of 12 numbers: 33 tokens each the one 3 before
    action = []
    for key in range(6):
        action += [9000 + key, 61, 62, 63, 64, 65, 66, 67]  # "x": 0.0, "y": 0.0, ...
    turn = text(200) + zeros + text(50, first=3000) + [PINCH, PINCH] + text(50, first=4000) + action + [70] * 20

    assert loop_spans(turn) == []


def test_a_run_and_a_stretch_of_one_loop_are_one_span_from_the_earlier_start():
    # two runs of " pinch" a stray " closed" splits, one stretch of the window over both: one loop
    turn = text(300) + repeated([PINCH], 100) + [CLOSED] + repeated([PINCH], 1500) + text(100, first=5000)

    assert loop_spans(turn) == [(301, 1901)]


def test_a_loop_whose_word_varies_regularly_is_one_at_the_word_s_period():
    # " pinch" with " closed" every 25th token: 2 of every 25 tokens differ from the one before them, a loop of period
    # 1 whose last token, a " closed", repeats none before it
    varied = [CLOSED if index % 25 == 24 else PINCH for index in range(2000)]

    assert loop_spans(text(400) + varied + text(300, first=5000)) == [(401, 2399)]


def test_a_loop_ends_at_its_own_period_s_last_repeat_not_at_a_longer_period_s_in_the_action_after_it():
    # a loop of " pinch", then an action whose json repeats its keys' syntax at a period of 8 (the loop's 8th multiple):
    # 7 of every 8 tokens, each key a token of its own
    action = []
    for key in range(6):
        action += [9000 + key, 61, 62, 63, 64, 65, 66, 67]
    turn = text(300) + repeated([PINCH], 1500) + text(20, first=5000) + action

    assert loop_spans(turn) == [(301, 1800)]


def test_a_unit_of_a_sentence_repeated_begins_where_the_sentence_first_repeats():
    # a sentence of 20 tokens, over and over: it repeats at period 20 alone
    sentence = text(20, first=7000)

    assert loop_spans(text(400) + repeated(sentence, 2000) + text(300, first=5000)) == [(420, 2400)]


def test_a_loop_whose_word_varies_at_random_too_often_is_none():
    # " pinch" with a word of no pattern every 3rd token: no period repeats over LOOP_COVERAGE of a window
    words = iter(text(1000, first=20000))
    varied = [next(words) if index % 3 == 2 else PINCH for index in range(3000)]

    assert loop_spans(text(400) + varied) == []


def test_a_loop_s_ends_are_its_first_and_last_runs_of_loop_onset_run_repeats():
    # a few stray repeats just before and just after the loop, too few in a row to be of it
    before = text(100) + [PINCH, PINCH] + text(50, first=2000)
    after = text(50, first=3000) + [CLOSED, CLOSED] + text(100, first=4000)
    turn = before + repeated([PINCH], 2000) + after

    assert LOOP_ONSET_RUN > 2
    assert loop_spans(turn) == [(len(before) + 1, len(before) + 2000)]


def test_ordinary_text_with_repeated_numbers_is_none():
    # a list of positions, as a family's thinking may write them: the same words with varying digits
    rng = np.random.default_rng(0)
    turn = []
    for _ in range(400):
        turn += [50, 51, int(rng.integers(0, 10)), 52, 53, int(rng.integers(0, 10)), int(rng.integers(0, 10)), 54]

    assert loop_spans(turn) == []
