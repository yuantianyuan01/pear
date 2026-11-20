from __future__ import annotations

import os
import time
from typing import Any

import ray

from pear.monitor.rollout_window import RolloutWindows
from pear.utils.logging_utils import get_logger
from pear.utils.ray_utils import ON_RAY_HEAD

logger = get_logger(__name__)


class ProgressTracker:
    """The Ray actor of one launch, a training's or an evaluation's, counting the training trajectories it finished:
    the launch's runner claims it as the launch begins (claim), under a name of the launch's run directory, and it ends
    with the runner; the trainer begins its first step on it (begin_launch), the launch's agent loops report to it, the
    trainer logs the window of each step (close_step) and the progress panel reads the window of the step under way
    (stats), each window the episodes that ended since the previous step was logged (RolloutWindows)."""

    NAMESPACE = "pear"  # its Ray namespace
    NAME_PREFIX = "pear_progress:"  # its name: this, then its launch's run directory
    CALL_TIMEOUT_S = 120.0  # for an answer to a call of the trainer or the panel: one that does not come raises

    def __init__(self, rollout_n: int) -> None:
        self.start_time = time.time()
        self.first_step: int | None = None  # the trainer's first step, once it began it (begin)
        self.step: int | None = None  # the trainer's step under way, once it began its first
        self.turn_n = 0  # the turns of the launch's episodes
        self.windows = RolloutWindows(rollout_n)

    @classmethod
    def actor_name(cls, run_dir: str) -> str:
        """The name of the tracker of the launch in ``run_dir`` (resolved as the recipes resolve a run's RUN)."""
        return cls.NAME_PREFIX + os.path.realpath(run_dir)

    @classmethod
    def claim(cls, run_dir: str, rollout_n: int) -> ray.actor.ActorHandle:
        """Called by a launch's runner as the launch begins, before it loads anything: the launch's tracker, which ends
        with the caller's process or once this handle is gone. Its creation fails while another launch's tracker of the
        run directory lives (a launch of the run that still runs)."""
        actor_cls = ray.remote(num_cpus=0)(cls)

        return actor_cls.options(name=cls.actor_name(run_dir), namespace=cls.NAMESPACE, resources=ON_RAY_HEAD).remote(
            rollout_n
        )

    @classmethod
    def lookup(cls, run_dir: str) -> ray.actor.ActorHandle | None:
        """The tracker of the launch in ``run_dir``, None while it has none (before its runner claimed it, or once the
        runner ended)."""
        try:
            return ray.get_actor(cls.actor_name(run_dir), namespace=cls.NAMESPACE)
        except ValueError:  # Ray's answer for a name it does not know
            return None

    @classmethod
    def call(cls, tracker: ray.actor.ActorHandle, method: str, *args) -> Any:
        """The answer of ``tracker`` to a call of ``method``: one that does not come within CALL_TIMEOUT_S raises."""
        return ray.get(getattr(tracker, method).remote(*args), timeout=cls.CALL_TIMEOUT_S)

    @classmethod
    def report_trajectory(cls, run_dir: str, record: dict[str, Any]) -> None:
        """Fire-and-forget report from an agent loop at the end of a training trajectory, to the tracker of its launch
        (the run directory's); never raises."""
        try:
            tracker = cls.lookup(run_dir)
            if tracker is None:
                logger.warning("progress report lost: the launch in %s has no progress tracker", run_dir)
                return
            tracker.report.remote(record)
        except Exception as exc:  # progress must never fail a trajectory
            logger.warning("progress report failed: %s", exc)

    @classmethod
    def begin_launch(cls, tracker: ray.actor.ActorHandle, step: int) -> None:
        """Called by the trainer as it begins its first step, ``step``, before any of its episodes ends."""
        cls.call(tracker, "begin", step)

    @classmethod
    def restore_groups(cls, tracker: ray.actor.ActorHandle, prior_outcomes: dict[str, list[bool]]) -> None:
        """Called by the trainer as it restores the prompt groups in flight at its checkpoint, before any of them runs
        again: by uid, the successes of the sessions each had stored."""
        cls.call(tracker, "restore", prior_outcomes)

    @classmethod
    def close_step(cls, tracker: ray.actor.ActorHandle, step: int) -> dict[str, Any]:
        """Called by the trainer as it logs ``step``: the step's window, which ends here."""
        return cls.call(tracker, "close", step)

    def begin(self, step: int) -> None:
        self.first_step = self.step = step

    def report(self, record: dict[str, Any]) -> None:
        self.windows.add(record)
        self.turn_n += int(record["num_chunks"])

    def restore(self, prior_outcomes: dict[str, list[bool]]) -> None:
        self.windows.restore(prior_outcomes)

    def close(self, step: int) -> dict[str, Any]:
        stats = self.stats()
        self.windows.close()
        self.step = step + 1

        return stats

    def stats(self) -> dict[str, Any]:
        """The step under way: its window's stats (RolloutWindows.stats), with the launch's start, its first step and
        its turns so far."""
        return {
            "started": self.start_time,
            "first_step": self.first_step,
            "step": self.step,
            "turns": self.turn_n,
            **self.windows.stats(),
        }
