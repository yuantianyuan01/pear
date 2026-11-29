from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# A turn loops where a span of LOOP_WINDOW of its generated tokens repeats itself at one period p of at most
# LOOP_MAX_PERIOD tokens: LOOP_COVERAGE of the span's tokens or more each equal the token p before it. A word repeated
# is a period of its tokens (" pinch pinch ..." one, " pinch closed pinch closed ..." two); any span counts, so a loop
# the turn left to go on to an action is one; a turn shorter than the window has no such span. Calibrated on two runs'
# training turns (2M, re-encoded with the model's tokenizer): every turn it flags is a loop, and a loop it misses
# repeats over fewer tokens than the window. A span of 512 tokens takes lists of positions written step by step for
# loops; one of 2048 tokens misses more of the shorter loops
LOOP_WINDOW = 1024
LOOP_MAX_PERIOD = 32
LOOP_COVERAGE = 0.9
# A turn loops too where LOOP_RUN_TOKENS of its generated tokens or more in a row each equal the token p before them,
# for one period p of at most LOOP_RUN_MAX_PERIOD (a run: 64 such tokens are 65 " pinch" in a row), which a loop shows
# right after its onset where the window needs about LOOP_WINDOW tokens of it. Short-period runs (period 1-2, e.g.
# " pinch pinch ..." or "~+~+...") trigger at LOOP_SHORT_RUN_TOKENS so symbol-collapse bursts inside otherwise normal
# turns are caught while natural period-3 lists ("0, 0, 0, ..." of 12 numbers = 33 tokens) stay clear.
LOOP_RUN_TOKENS = 64
LOOP_SHORT_RUN_TOKENS = 32
LOOP_SHORT_RUN_MAX_PERIOD = 2
LOOP_RUN_MAX_PERIOD = 8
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
    without one. A loop is a run or a stretch, those that overlap one loop from the first's start to the last's end. A
    run is LOOP_RUN_TOKENS tokens or more in a row that each equal the token a period of 1 to LOOP_RUN_MAX_PERIOD
    before them, from its first such token (the first that repeats its unit) to its last. A stretch is made of
    overlapping spans of LOOP_WINDOW tokens that each repeat themselves at one period (LOOP_COVERAGE of their tokens),
    the shortest such period of 1 to LOOP_MAX_PERIOD: a loop of period p repeats at every multiple of p too, and a
    stretch's longer periods would reach past it into the action, whose json repeats its keys' syntax at their period.
    A stretch's loop starts at its first run of LOOP_ONSET_RUN tokens that each equal the token a period before, the
    first token that repeats its unit (a stretch may begin and end with some tokens around the loop), and ends after
    its last such run, its last token that still repeats: what the turn goes on to after it, a recovery and an action,
    is none of it. Its tokens are a longer period's no more; loops less than about twice (1 - LOOP_COVERAGE) x
    LOOP_WINDOW tokens apart are one."""
    ids = np.asarray(token_ids)
    n = len(ids)
    spans = []

    # the runs: each between a rise and a fall of the repeats, padded with a token that repeats none at each end
    for period in range(1, LOOP_RUN_MAX_PERIOD + 1):
        threshold = LOOP_SHORT_RUN_TOKENS if period <= LOOP_SHORT_RUN_MAX_PERIOD else LOOP_RUN_TOKENS
        repeating = np.zeros(n + 2, dtype=np.int8)
        repeating[period + 1 : n + 1] = ids[period:] == ids[:-period]
        edges = np.flatnonzero(np.diff(repeating))
        starts, ends = edges[::2], edges[1::2]
        long = ends - starts >= threshold
        spans += [(int(start), int(end)) for start, end in zip(starts[long], ends[long], strict=True)]

    # the stretches, of a turn of LOOP_WINDOW tokens or more
    needed = int(np.ceil(LOOP_COVERAGE * LOOP_WINDOW))  # a span's repeats
    taken = np.zeros(n, dtype=bool)  # of a loop of a shorter period
    counts = np.zeros(n + 1, dtype=np.int64)  # by position: the repeats before it
    for period in range(1, LOOP_MAX_PERIOD + 1) if n >= LOOP_WINDOW else ():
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

    # in order, a loop of a longer period around a shorter one's, and a run and a stretch of one loop, merged
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    return merged
