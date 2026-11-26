import collections
import random

import pytest

from pear.envs.libero.env import LiberoEnv
from pear.monitor.behavior import EnvClassSpec
from pear.monitor.rollout_window import RolloutWindows, window_stats

ROLLOUT_N = 2  # the episodes of a prompt group
ENV_CLASSES = [EnvClassSpec.of(LiberoEnv)]  # the run's tool config's


def ended(
    uid: str, success: bool, end_reason: str = "env", task: str = "task_1", frames: str = "saved", loops: int = 0
) -> dict:
    """An episode's record as PearAgentLoop.run reports it: its EPISODE_END record, its turns and actions none but its
    ``loops`` looping turns of 1000 loop tokens each (test_behavior_on_cpu.py has their metrics)."""
    return {
        "env": {"task_id": 1},
        "env_class": "LiberoEnv",
        "task": task,
        "success": success,
        "done": end_reason == "env",
        "end_reason": end_reason,
        "num_chunks": 3,
        "executed_steps": 30,
        "uid": uid,
        "episode_uid": f"{uid} {success} {end_reason}",
        "step": 4,
        "validation": False,
        "ended_at": "2026-11-19T21:27:04.049000+08:00",
        "frames": frames,
        "turn_coords": [0] * loops,
        "moves": [],
        "capped_turns": 0,
        "loop_turns": loops,
        "loop_tokens": 1000 * loops,
        "top_word_densities": [],
    }


# a launch's episodes in the order they ended, cut into the windows of its first three steps: the group "split" ends
# across the first two, "restored" was restored from a checkpoint with one of its two sessions to run, the one it had
# stored not told (no prior outcomes)
EPISODES = [
    ended("mixed", True),
    ended("split", False, "parse"),
    ended("mixed", False, "budget"),
    ended("restored", True),
    ended("split", True, task="task_2"),
    ended("lost", False),
    ended("lost", False),
    ended("won", True),
    ended("won", True),
]
WINDOW_ENDS = [4, 7, 9]  # the records the launch had at each step's log


def windows() -> list[dict]:
    """The stats of the launch's three steps."""
    starts = [0, *WINDOW_ENDS[:-1]]
    return [
        window_stats(EPISODES[:end], start, ROLLOUT_N, {}, ENV_CLASSES)
        for start, end in zip(starts, WINDOW_ENDS, strict=True)
    ]


def test_consecutive_windows_count_every_episode_and_judge_every_complete_group_once():
    stats = windows()

    assert [window["finished"] for window in stats] == [4, 3, 2]
    assert sum(window["success"] for window in stats) == sum(record["success"] for record in EPISODES)
    # the four groups that ended both of their episodes in the launch, the restored group not among them
    assert sum(window["judged"] for window in stats) == 4


def test_a_group_is_judged_in_the_window_of_the_episode_that_completes_it():
    first, second, third = windows()

    # the first window completes "mixed"; "split" began in it and is completed in the second, with "lost"
    assert (first["judged"], first["accept_groups"], first["zero"], first["one"]) == (1, 1, 0, 0)
    assert (second["judged"], second["accept_groups"], second["zero"], second["one"]) == (2, 1, 1, 0)
    assert (third["judged"], third["accept_groups"], third["zero"], third["one"]) == (1, 0, 0, 1)
    assert (first["accept"], second["avg_at_n"], third["avg_at_n"]) == (ROLLOUT_N, pytest.approx(0.25), 1.0)


def test_a_window_counts_its_own_episodes_end_reasons_and_tasks():
    first, second, _ = windows()

    assert (first["finished"], first["success"]) == (4, 2)
    assert first["end_reason"] == {"env": 2, "parse": 1, "budget": 1}
    # an episode its first loop ended (loop_stop)
    looped = window_stats([ended("a", False, "loop", loops=1), ended("a", True)], 0, ROLLOUT_N, {}, ENV_CLASSES)
    assert looped["end_reason"] == {"loop": 1, "env": 1}
    assert second["tasks"] == {"task_2": [1, 1], "task_1": [2, 0]}
    assert [window["task_loops"] for window in windows()] == [{}, {}, {}]


def test_a_window_counts_its_looping_episodes_by_task():
    records = [
        ended("a", True, task="task_1", loops=2),
        ended("a", False, task="task_1", loops=1),
        ended("b", True, task="task_2"),
        ended("b", False, task="task_2", loops=1),
        ended("c", True, task="task_3"),
    ]

    # episodes, not turns: task_1's two of three looping turns; a task without a looping episode has none
    assert window_stats(records, 0, ROLLOUT_N, {}, ENV_CLASSES)["task_loops"] == {"task_1": 2, "task_2": 1}


def test_a_window_counts_its_episodes_whose_frames_file_the_storage_refused():
    # PearAgentLoop.run's "frames": saved, failed (FRAMES_WRITE_FAILED), or off without the frames files
    records = [ended("a", True, frames="failed"), ended("a", False), ended("b", True, frames="off")]

    assert window_stats(records, 0, ROLLOUT_N, {}, ENV_CLASSES)["frames_write_failures"] == 1
    assert [window["frames_write_failures"] for window in windows()] == [0, 0, 0]


def test_a_group_whose_start_its_env_refused_counts_once_in_the_window_of_its_first_report():
    # every session of the group reports it (PearAgentLoop.run's INVALID_START), one in the window after the others
    rollout = RolloutWindows(ROLLOUT_N, ENV_CLASSES)
    rollout.add_invalid_start("kong")
    rollout.add_invalid_start("kong")
    rollout.add(ended("won", True))
    first = rollout.stats()
    rollout.close()
    rollout.add_invalid_start("kong")
    rollout.add_invalid_start("tic-tac-toe")
    second = rollout.stats()
    rollout.close()

    assert (first["invalid_starts"], second["invalid_starts"], rollout.stats()["invalid_starts"]) == (1, 1, 0)
    # no episode of a window: the group never ends one
    assert (first["finished"], second["finished"], second["judged"]) == (1, 0, 0)
    assert [window["invalid_starts"] for window in windows()] == [0, 0, 0]


def test_a_window_without_an_episode_or_a_complete_group():
    empty = window_stats(EPISODES[:4], 4, ROLLOUT_N, {}, ENV_CLASSES)
    restored_only = window_stats(EPISODES[:4], 3, ROLLOUT_N, {}, ENV_CLASSES)

    assert (empty["finished"], empty["judged"], empty["avg_at_n"], empty["end_reason"]) == (0, 0, None, {})
    assert (restored_only["finished"], restored_only["success"], restored_only["judged"]) == (1, 1, 0)


def test_an_episode_past_its_group_s_rollout_n_counts_but_judges_its_group_no_more():
    # a session played again: the group was judged where its rollout_n-th episode ended
    records = [*EPISODES[:3], ended("mixed", True)]

    again = window_stats(records, 3, ROLLOUT_N, {}, ENV_CLASSES)

    assert (again["finished"], again["success"], again["judged"]) == (1, 1, 0)


# a resumed launch of groups of three: "early" stored one session before the checkpoint and completes in the first
# window, "late" stored one and completes in the second, "fresh" was dispatched in this launch
RESUMED_N = 3
PRIOR_OUTCOMES = {"early": [True], "late": [True]}
RESUMED = [ended("early", False), ended("late", True), ended("early", False), ended("fresh", True), ended("late", True)]


def test_a_restored_group_is_judged_once_from_all_of_its_outcomes_where_its_last_session_ends():
    first = window_stats(RESUMED[:4], 0, RESUMED_N, PRIOR_OUTCOMES, ENV_CLASSES)
    second = window_stats(RESUMED, 4, RESUMED_N, PRIOR_OUTCOMES, ENV_CLASSES)

    # "early" from its stored success and its two failures: kept; "late" from three successes: all solved
    assert (first["judged"], first["accept_groups"], first["zero"], first["one"]) == (1, 1, 0, 0)
    assert (second["judged"], second["accept_groups"], second["zero"], second["one"]) == (1, 0, 0, 1)
    assert (first["avg_at_n"], second["avg_at_n"]) == (pytest.approx(1 / 3), 1.0)


def test_the_stored_sessions_of_restored_groups_count_as_no_episode_of_the_launch():
    first = window_stats(RESUMED[:4], 0, RESUMED_N, PRIOR_OUTCOMES, ENV_CLASSES)
    second = window_stats(RESUMED, 4, RESUMED_N, PRIOR_OUTCOMES, ENV_CLASSES)

    assert (first["finished"], first["success"], first["end_reason"]) == (4, 2, {"env": 4})
    assert (second["finished"], second["success"]) == (1, 1)
    assert first["tasks"] == {"task_1": [4, 2]}


def test_without_its_stored_outcomes_a_restored_group_is_never_judged():
    stats = [
        window_stats(RESUMED[:4], 0, RESUMED_N, {}, ENV_CLASSES),
        window_stats(RESUMED, 4, RESUMED_N, {}, ENV_CLASSES),
    ]

    assert [window["judged"] for window in stats] == [0, 0]


def test_the_windows_hold_the_open_window_and_the_groups_not_judged_yet_alone_and_count_as_over_every_record():
    # a long launch: in each window the second episode of each group of the window before and the first of 50 groups,
    # and in the fourth the last session of a group restored with the other stored
    group_n, window_n = 50, 200
    windows = RolloutWindows(ROLLOUT_N, ENV_CLASSES)
    windows.restore({"restored": [True]})
    launch, held = [], []
    for window in range(window_n):
        window_start = len(launch)
        episodes = [ended(f"{window - 1}-{group}", group % 3 == 0) for group in range(group_n) if window]
        episodes += [ended(f"{window}-{group}", group % 2 == 0) for group in range(group_n)]
        episodes += [ended("restored", False)] if window == 3 else []
        for record in episodes:
            windows.add(record)
        launch += episodes

        stats = windows.stats()
        windows.close()
        held.append(len(windows.window) + sum(len(outcomes) for outcomes in windows.pending.values()))

        assert stats == window_stats(launch, window_start, ROLLOUT_N, {"restored": [True]}, ENV_CLASSES)
        assert stats["judged"] == (group_n if window else 0) + (window == 3)
    # what the windows hold stays a window's groups' first outcomes, whatever the launch's length, beside a uid per
    # group judged
    assert max(held) == group_n + 1 and held[-1] == group_n
    assert len(windows.judged) == group_n * (window_n - 1) + 1


def by_definition(records: list[dict], window_start: int, rollout_n: int, prior_outcomes: dict) -> dict:
    """The window's stats as RolloutWindows defines them, from every record of the launch at once: a group judged in
    the window of its rollout_n-th outcome (its stored sessions' first), from its first rollout_n."""
    outcomes = collections.defaultdict(list)  # by uid: (the record's position, its success), the stored ones at -1
    for uid, successes in prior_outcomes.items():
        outcomes[uid] += [(-1, success) for success in successes]
    for position, record in enumerate(records):
        outcomes[record["uid"]].append((position, record["success"]))
    judged = [
        [success for _, success in group[:rollout_n]]
        for group in outcomes.values()
        if len(group) >= rollout_n and group[rollout_n - 1][0] >= window_start
    ]
    kept = [group for group in judged if rollout_n == 1 or 0 < sum(group) < rollout_n]
    window = records[window_start:]
    tasks = {}
    for record in window:
        counts = tasks.setdefault(record["task"], [0, 0])
        counts[0], counts[1] = counts[0] + 1, counts[1] + int(record["success"])

    return {
        "finished": len(window),
        "success": sum(int(record["success"]) for record in window),
        "accept": rollout_n * len(kept),
        "judged": len(judged),
        "accept_groups": len(kept),
        "zero": sum(1 for group in judged if not any(group)),
        "one": sum(1 for group in judged if all(group)),
        "avg_at_n": sum(sum(group) / rollout_n for group in judged) / len(judged) if judged else None,
        "end_reason": dict(collections.Counter(record["end_reason"] for record in window)),
        "frames_write_failures": sum(1 for record in window if record["frames"] == "failed"),
        "invalid_starts": 0,  # the records' groups: each played its start (add_invalid_start has the refused ones)
        "tasks": tasks,
        "task_loops": {},  # of episodes without a looping turn
        # of episodes without a turn: the counts of the run's env class alone
        "behavior": {
            "rollout/grounding/by_env/LiberoEnv/turns": 0,
            "rollout/move/by_env/LiberoEnv/actions": 0,
            "rollout/think_cap/by_env/LiberoEnv/capped_episodes": 0,
            "rollout/repetition/by_env/LiberoEnv/loop_episodes": 0,
            "rollout/repetition/by_env/LiberoEnv/loop_turns": 0,
            "rollout/repetition/by_env/LiberoEnv/loop_tokens": 0,
        },
    }


@pytest.mark.parametrize("seed", range(20))
def test_windows_closed_one_after_another_count_as_the_definition_over_every_record(seed):
    # a launch of random groups, some with more episodes than rollout_n (sessions played again) and some restored with
    # stored sessions, cut into random windows
    draws = random.Random(seed)
    rollout_n = draws.choice([1, 2, 3])
    records = [
        ended(
            f"group {group}",
            draws.random() < 0.5,
            draws.choice(["env", "parse", "budget"]),
            f"task_{group % 3}",
            draws.choice(["saved", "failed", "off"]),
        )
        for group in range(30)
        for _ in range(draws.randint(1, rollout_n + 2))
    ]
    draws.shuffle(records)
    prior_outcomes = {
        f"group {group}": [draws.random() < 0.5 for _ in range(draws.randint(1, rollout_n))]
        for group in draws.sample(range(30), 5)
    }
    window_ends = sorted({*draws.sample(range(1, len(records)), min(6, len(records) - 1)), len(records)})

    windows = RolloutWindows(rollout_n, ENV_CLASSES)
    windows.restore(prior_outcomes)
    window_start = 0
    for window_end in window_ends:
        for record in records[window_start:window_end]:
            windows.add(record)
        stats = windows.stats()
        windows.close()

        expected = by_definition(records[:window_end], window_start, rollout_n, prior_outcomes)
        assert (
            stats
            == expected
            == window_stats(records[:window_end], window_start, rollout_n, prior_outcomes, ENV_CLASSES)
        )
        window_start = window_end
