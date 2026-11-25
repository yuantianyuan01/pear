from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# A turn loops where a span of LOOP_WINDOW of its generated tokens repeats itself at one period p of at most
# LOOP_MAX_PERIOD tokens: LOOP_COVERAGE of the span's tokens or more each equal the token p before it. A word repeated
# is a period of its tokens (" pinch pinch ..." one, " pinch closed pinch closed ..." two); any span counts, so a loop
# the turn left to go on to an action is one; a turn shorter than the window has none. Calibrated on two runs' training
# turns (2M, re-encoded with the model's tokenizer): every turn it flags is a loop, and a loop it misses repeats over
# fewer tokens than the window. A span of 512 tokens takes lists of positions written step by step for loops; one of
# 2048 tokens misses more of the shorter loops
LOOP_WINDOW = 1024
LOOP_MAX_PERIOD = 32
LOOP_COVERAGE = 0.9
# a loop's ends: its first and its last LOOP_ONSET_RUN tokens in a row that each repeat the token a period before (a
# span at LOOP_COVERAGE has such a run: one without it would repeat at most 3 tokens of every 4)
LOOP_ONSET_RUN = 4
# W of the repetition penalty's onset window, in response positions: the tokens of [onset - W, onset + W) around a
# trajectory's first loop's onset (its first repeat) get the advantage -a; entering the loop is the decision, every
# token past the window (the loop's near-certain continuations of no gradient, its exit and all after it) leaves the
# loss (PearTrainerMixin._penalize_loops)
LOOP_ONSET_WINDOW = 64


def loop_spans(token_ids: Sequence[int]) -> list[tuple[int, int]]:
    """The loops of a turn's generated ``token_ids``, as [start, end) positions in them, in order; none for a turn
    without one. A loop is a stretch of overlapping spans of LOOP_WINDOW tokens that each repeat themselves at one
    period (LOOP_COVERAGE of their tokens), the shortest such period of 1 to LOOP_MAX_PERIOD: a loop of period p repeats
    at every multiple of p too, and a stretch's longer periods would reach past it into the action, whose json repeats
    its keys' syntax at their period. A loop starts at its stretch's first run of LOOP_ONSET_RUN tokens that each equal
    the token a period before, the first token that repeats its unit (a stretch may begin and end with some tokens
    around the loop), and ends after its last such run, its last token that still repeats: what the turn goes on to
    after it, a recovery and an action, is none of it. Its tokens are a longer period's no more; loops less than about
    twice (1 - LOOP_COVERAGE) x LOOP_WINDOW tokens apart are one."""
    ids = np.asarray(token_ids)
    n = len(ids)
    if n < LOOP_WINDOW:
        return []

    needed = int(np.ceil(LOOP_COVERAGE * LOOP_WINDOW))  # a span's repeats
    taken = np.zeros(n, dtype=bool)  # of a loop of a shorter period
    counts = np.zeros(n + 1, dtype=np.int64)  # by position: the repeats before it
    spans = []
    for period in range(1, LOOP_MAX_PERIOD + 1):
        repeating = np.zeros(n, dtype=bool)  # equal to the token a period before, of no loop yet
        repeating[period:] = ids[period:] == ids[:-period]
        repeating &= ~taken
        np.cumsum(repeating, out=counts[1:])
        starts = np.flatnonzero(counts[LOOP_WINDOW:] - counts[:-LOOP_WINDOW] >= needed)
        if not starts.size:
            continue
        # the stretches of the spans that repeat themselves, each from its first run of repeats to its last's end
        edges = np.bincount(starts, minlength=n + 1) - np.bincount(starts + LOOP_WINDOW, minlength=n + 1)
        covered = np.cumsum(edges[:n]) > 0
        repeating &= covered
        np.cumsum(repeating, out=counts[1:])
        runs = np.flatnonzero(counts[LOOP_ONSET_RUN:] - counts[:-LOOP_ONSET_RUN] == LOOP_ONSET_RUN)  # their first
        stretches = np.flatnonzero(np.diff(np.concatenate([[False], covered, [False]]).astype(np.int8)))
        for start, end in zip(stretches[::2], stretches[1::2], strict=True):
            stretch_runs = runs[(runs >= start) & (runs + LOOP_ONSET_RUN <= end)]
            span = (int(stretch_runs[0]), int(stretch_runs[-1]) + LOOP_ONSET_RUN)
            spans.append(span)
            taken[span[0] : span[1]] = True

    # in order, a loop of a longer period around a shorter one's merged with it
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    return merged
