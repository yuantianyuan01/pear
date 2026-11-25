from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
from typing import Any

from pear.monitor.behavior import BehaviorWindow, EnvClassSpec


class RolloutWindows:
    """A launch's training episodes window after window: what the trainer logs of a step (rollout/*) and the progress
    panel shows of the step under way, each window the episodes that ended in it, every episode in one.

    It holds only what the open window and the groups not judged yet need: of the open window's EPISODE_END records
    (PearAgentLoop.run) what its stats read, and their grounding and movement as sums (BehaviorWindow), by uid the
    successes of the episodes that the groups judged in no window yet ended before it, and the uids of the groups judged
    (one per group the launch judged), and those of the groups whose start their env refused (one per such group,
    add_invalid_start); the env classes of the run's tool config (``env_classes``), whose behavior metrics every window
    has. A group is judged once, in the window where
    its ``rollout_n``-th episode ends, from its first ``rollout_n`` outcomes: a later episode of its uid counts as an
    episode alone. The sessions that a group restored from a checkpoint had stored (``restore``) come first, ended in
    an earlier launch, and count as no window's episodes."""

    RECORD_KEYS = ("uid", "success", "end_reason", "task", "frames", "loop_turns")  # what the window keeps of a record

    def __init__(self, rollout_n: int, env_classes: Sequence[EnvClassSpec]) -> None:
        self.rollout_n = rollout_n
        self.env_classes = list(env_classes)
        self.window: list[dict[str, Any]] = []  # the open window's records (RECORD_KEYS), in the order they ended
        self.behavior = BehaviorWindow(self.env_classes)  # the open window's grounding and movement
        # by uid, the successes of a group not judged yet, in the order its episodes ended before the open window
        self.pending: dict[str, list[bool]] = {}
        self.judged: set[str] = set()  # the uids of the groups judged in a closed window
        # the uids of the groups whose start their env refused (InvalidStart), the launch's, and how many of them a
        # session first reported in the open window: each such group counts once, in one window
        self.invalid_start_uids: set[str] = set()
        self.invalid_start_n = 0

    def restore(self, prior_outcomes: Mapping[str, Sequence[bool]]) -> None:
        """The successes of the sessions the groups restored from a checkpoint had stored, by uid (the trainer's
        RESTORED_OUTCOMES line), before any episode of theirs ends in this launch."""
        for uid, outcomes in prior_outcomes.items():
            self.pending[uid] = [bool(success) for success in outcomes]

    def add(self, record: dict[str, Any]) -> None:
        """An episode that ended in the open window: its EPISODE_END record (env_class included) with its turn_coords,
        moves, capped_turns, loop_turns and loop_tokens (pear.monitor.behavior)."""
        self.behavior.add(record)  # first: one it refuses leaves the window as it was
        self.window.append({key: record[key] for key in self.RECORD_KEYS})

    def add_invalid_start(self, uid: str) -> None:
        """A session of the group ``uid`` failed because its env refused the group's start (InvalidStart): no
        episode of the window, the group counts as an invalid start of the window where it is first reported."""
        if uid not in self.invalid_start_uids:
            self.invalid_start_uids.add(uid)
            self.invalid_start_n += 1

    def stats(self) -> dict[str, Any]:
        """The open window's episodes, their successes, end reasons and per-task counts ``[episodes, successes]``, the
        episodes with a looping turn by task (task_loops: the tasks with one or more), those whose frames file the
        storage refused (PearAgentLoop._write_frames), the groups first reported in it as refused by their env
        (add_invalid_start); and
        the groups its episodes completed: those judged, those kept (mixed outcomes: what the DAPO filter keeps), those
        never or always solved and their mean pass rate (avg@n, None without a judged group); and its episodes'
        grounding and movement, as the metrics they are logged as (BehaviorWindow.metrics)."""
        # each group of the window's episodes: its outcomes before the window, then its episodes' in the window
        outcomes: dict[str, list[bool]] = {}
        earlier_n: dict[str, int] = {}
        for record in self.window:
            uid = record["uid"]
            if uid in self.judged:  # an episode past its group's rollout_n-th, which a window before judged
                continue
            if uid not in outcomes:
                outcomes[uid] = list(self.pending[uid]) if uid in self.pending else []
                earlier_n[uid] = len(outcomes[uid])
            outcomes[uid].append(bool(record["success"]))
        judged = [
            group[: self.rollout_n] for uid, group in outcomes.items() if earlier_n[uid] < self.rollout_n <= len(group)
        ]
        kept = [group for group in judged if self.rollout_n == 1 or 0 < sum(group) < self.rollout_n]

        tasks: dict[str, list[int]] = {}
        for record in self.window:
            counts = tasks.setdefault(record["task"], [0, 0])
            counts[0] += 1
            counts[1] += int(bool(record["success"]))
        task_loops = collections.Counter(record["task"] for record in self.window if record["loop_turns"] > 0)

        return {
            "finished": len(self.window),
            "success": sum(int(bool(record["success"])) for record in self.window),
            "accept": self.rollout_n * len(kept),
            "judged": len(judged),
            "accept_groups": len(kept),
            "zero": sum(1 for group in judged if not any(group)),
            "one": sum(1 for group in judged if all(group)),
            # avg@n: the mean pass rate over every judged group, the rejected all-zero and all-one ones included
            "avg_at_n": sum(sum(group) / self.rollout_n for group in judged) / len(judged) if judged else None,
            "end_reason": dict(collections.Counter(record["end_reason"] for record in self.window)),
            "frames_write_failures": sum(1 for record in self.window if record["frames"] == "failed"),
            "invalid_starts": self.invalid_start_n,
            "tasks": tasks,
            "task_loops": dict(task_loops),
            "behavior": self.behavior.metrics(),
        }

    def close(self) -> None:
        """Ends the open window: its records go, the outcomes of the groups it did not complete stay, and the next
        window opens."""
        for record in self.window:
            if record["uid"] not in self.judged:
                self.pending.setdefault(record["uid"], []).append(bool(record["success"]))
        # a judged group is done with: an episode of its uid that ends later counts, its group is not judged again
        self.judged.update(uid for uid, group in self.pending.items() if len(group) >= self.rollout_n)
        self.pending = {uid: group for uid, group in self.pending.items() if uid not in self.judged}
        self.window = []
        self.behavior = BehaviorWindow(self.env_classes)
        self.invalid_start_n = 0


def window_stats(
    records: Sequence[dict[str, Any]],
    window_start: int,
    rollout_n: int,
    prior_outcomes: Mapping[str, Sequence[bool]],
    env_classes: Sequence[EnvClassSpec],
) -> dict[str, Any]:
    """RolloutWindows.stats of one window of a launch's training episodes, for a reader of the launch's EPISODE_END
    records (a backfill of a run's train.log).

    ``records`` are the launch's EPISODE_END records in the order the episodes ended, up to the window's end, each with
    its env_class and the episode's ``turn_coords``, ``moves``, ``capped_turns``, ``loop_turns`` and ``loop_tokens``
    (pear.monitor.behavior: a backfill builds them from the run's sim logs, the turn log's and the call log's lines of
    the record's episode_uid), and the window is ``records[window_start:]``: consecutive windows count every episode
    once, each whole in the window where it ended.
    ``prior_outcomes`` holds, by uid, the successes of the sessions that the prompt groups the launch restored from its
    checkpoint had stored (the trainer's RESTORED_OUTCOMES line; ``{}`` for a launch that restored none).
    ``env_classes`` are the EnvClassSpec.of each env class of the run's tool config.
    """
    windows = RolloutWindows(rollout_n, env_classes)
    windows.restore(prior_outcomes)
    for record in records[:window_start]:
        windows.add(record)
    windows.close()
    for record in records[window_start:]:
        windows.add(record)

    return windows.stats()
