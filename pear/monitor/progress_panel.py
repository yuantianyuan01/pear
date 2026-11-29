from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import re
import shutil
import signal
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any, ClassVar

import ray
from ray import cloudpickle

from pear.monitor.driver_log import DriverLog, DriverLogReader
from pear.monitor.metrics import ReplicaMetrics, ReplicaSnapshot
from pear.monitor.progress_tracker import ProgressTracker
from pear.utils.file_utils import write_text_atomically


# The live panel, on the run's Ray head, for example:
#   RAY_ADDRESS=<head ip>:6379 PYTHONPATH=<repo> python -m pear.monitor.progress_panel \
#     --target 128 --group 8 --run <run>
#
# With --json each refresh rewrites RUN/progress.json, which a tool on another machine reads instead of the live
# train.log (times are seconds since the epoch):
#   t                 the refresh's time
#   target, group     the trajectories a step trains on (--target) and of a group (--group, rollout.n)
#   tracker           the launch's progress tracker as this refresh found it: {"state": "running" (its stats are this
#                     refresh's) | "absent" (none: the trainer has not begun its launch, or has ended it) |
#                     "unreachable" (it did not answer), "since": the state's start, "error": the unreachable one's
#                     error, else null}
#   stats             null unless the tracker is running; else ProgressTracker.stats, the window of the step under way
#                     (started, first_step, step, turns, finished, success, accept, judged, accept_groups, zero, one,
#                     avg_at_n, end_reason, tasks, task_loops, behavior: the rollout/grounding/*, rollout/move/*,
#                     rollout/think_cap/* and rollout/repetition/* metrics of the window so far, over every env class
#                     and each of the tool config's (by_env/<class>/), each episode's turns and actions counted whole
#                     in the window where it ended, so behind a per-policy-version analysis and its failures most:
#                     pear/monitor/behavior.py), with the driver log's available_groups and inflight_groups
#   engines           the replicas' line; engine_metrics: their numbers (ReplicaSnapshot)
#   trainer           the driver log's: {"phase": the trainer's phase, "since": its start, "step": the step whose
#                     phases timeline.current holds (the launch's first step + the steps begun - 1, each begun by its
#                     "phase step" line: an evaluation's one step is its eval_step; before a training's first step,
#                     the checkpoint's step, whose validation runs then; null while the tracker never told the first
#                     step), "timeline": {"current": {"step", "phases"}, "previous": {"step", "phases"}}}, each phase
#                     {"name", "start", "end" (the next phase's start; null for the one under way), "elapsed_s"}
@dataclass(frozen=True)
class TrackerState:
    """How a refresh found the launch's progress tracker, since when: running (it answered, its stats are the
    refresh's), absent (no tracker under the run's name: the trainer has not begun its launch, or has ended it) or
    unreachable (it did not answer: the error)."""

    RUNNING: ClassVar[str] = "running"
    ABSENT: ClassVar[str] = "absent"
    UNREACHABLE: ClassVar[str] = "unreachable"

    state: str
    since: float
    error: str | None = None

    def then(self, state: str, now: float, error: str | None = None) -> TrackerState:
        """The next refresh's: since this one's start while the state stays."""
        return TrackerState(state, self.since if state == self.state else now, error)

    def words(self) -> str:
        """What the panel shows in the tracker's numbers' place."""
        if self.state == self.ABSENT:
            return "no tracker: the trainer has not begun its launch, or has ended it"
        if self.state == self.UNREACHABLE:
            since = time.strftime(PanelView.CLOCK_FORMAT, time.localtime(self.since))
            return f"tracker unreachable since {since}: {self.error}"
        raise ValueError(f"a {self.state} tracker shows its numbers")


class ProgressPanel:
    """The progress panel: the tracker's stats, the driver log and the replicas' metrics, every INTERVAL_S."""

    INTERVAL_S = 10.0  # between refreshes
    REDISCOVER_EVERY = 6  # refreshes between discovery rounds: replicas appear after launch
    DRIVER_LOG_NAME = "train.log"  # the driver log in a run's directory: sampler groups and trainer phase
    NUMBERS_NAME = "progress.json"  # the file in a run's directory a panel rewrites with its numbers

    def __init__(self, target_trajectory_n: int, rollout_n: int, run_dir: str, writes_numbers: bool) -> None:
        self.target_trajectory_n = target_trajectory_n
        self.rollout_n = rollout_n
        self.run_dir = os.path.abspath(run_dir)
        self.driver_log_path = os.path.join(self.run_dir, self.DRIVER_LOG_NAME)
        self.numbers_path = os.path.join(self.run_dir, self.NUMBERS_NAME) if writes_numbers else None
        self.view = PanelView(target_trajectory_n, rollout_n, os.path.basename(self.run_dir), sys.stdout.isatty())
        self.driver_log = DriverLogReader(self.driver_log_path, self.view.batch_groups)
        self.replica_metrics = ReplicaMetrics()
        self.tracker_state = TrackerState(TrackerState.ABSENT, time.time())
        # the launch's start, the driver log's first line: the tracker's, or this panel's (it starts with the launch)
        # before it found one
        self.launch_time = time.time()
        self.first_step: int | None = None  # the launch's, which its tracker tells once the trainer began it

    @classmethod
    def from_command_line(cls) -> ProgressPanel:
        """The panel of the command line (the recipes' --target, --group, --run and --json)."""
        parser = argparse.ArgumentParser(description=cls.__doc__)
        parser.add_argument("--target", type=int, required=True, help="trajectories a step trains on (batch x group)")
        parser.add_argument("--group", type=int, required=True, help="trajectories per episode (rollout.n)")
        parser.add_argument("--run", required=True, help="the run's directory: its train.log is the driver log")
        parser.add_argument(
            "--json", action="store_true", help="rewrite the run's progress.json every refresh with the numbers"
        )

        args = parser.parse_args()

        return cls(args.target, args.group, args.run, args.json)

    def run(self) -> None:
        # the panel only watches the run: the cluster's worker and raylet logs belong to train.log, not to it
        ray.init(address="auto", namespace=ProgressTracker.NAMESPACE, logging_level="ERROR", log_to_driver=False)
        # a run script ends the panel with SIGTERM: it leaves as on Ctrl-C, not through the handler Ray installed, which
        # writes the signal's stack into the panel's log
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        # what the panel sends to the cluster's workers, the replicas' discovery task, goes by value: a worker of the
        # panel's job need not find pear on its path, so the panel starts in any directory
        cloudpickle.register_pickle_by_value(sys.modules[ReplicaMetrics.__module__])

        try:
            for refresh in itertools.count():
                if (
                    refresh % self.REDISCOVER_EVERY == 0
                    and (added_addresses := self.replica_metrics.discover())
                    and not self.view.is_tty
                ):
                    print(
                        f"{time.strftime(PanelView.CLOCK_FORMAT)} engines added: {', '.join(added_addresses)}",
                        flush=True,
                    )
                self.refresh()
                time.sleep(self.INTERVAL_S)
        except KeyboardInterrupt:  # Ctrl-C or SIGTERM ends the panel
            pass
        finally:
            self.view.close()

    def refresh(self) -> None:
        """One refresh: the tracker's stats, what the driver log gained and the replicas' metrics, shown and, with
        --json, written."""
        now = time.time()
        stats = self._stats(now)
        if stats is not None:  # the launch's: a new tracker is a new launch, whose driver log is read from its start
            self.launch_time, self.first_step = stats["started"], stats["first_step"]
        driver = self.driver_log.read(self.launch_time)
        snapshot = self.replica_metrics.snapshot()
        self.view.draw(stats, self.tracker_state, driver, snapshot)

        if self.numbers_path:  # replaced atomically: a reader may open it at any time
            if stats is not None:
                stats.update(available_groups=driver.available_group_n, inflight_groups=driver.inflight_group_n)
            numbers = {
                "t": now,
                "target": self.target_trajectory_n,
                "group": self.rollout_n,
                "tracker": asdict(self.tracker_state),
                "stats": stats,
                "engines": snapshot.line(),
                "engine_metrics": asdict(snapshot),
                "trainer": self._trainer(driver, now),
            }
            try:
                write_text_atomically(self.numbers_path, json.dumps(numbers))
            except OSError as exc:  # RapidFS may transiently lose .tmp on rename; retry on next refresh
                print(
                    f"{time.strftime(PanelView.CLOCK_FORMAT)} progress.json write failed: {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )

    def _stats(self, now: float) -> dict[str, Any] | None:
        """The tracker's stats, found by the run's name at every refresh (a launch's tracker ends with it): None, the
        tracker's state saying why, when there is none or it does not answer."""
        tracker = ProgressTracker.lookup(self.run_dir)
        if tracker is None:
            self.tracker_state = self.tracker_state.then(TrackerState.ABSENT, now)
            return None
        try:
            stats = ProgressTracker.call(tracker, "stats")
        except (ray.exceptions.RayActorError, ray.exceptions.GetTimeoutError) as exc:  # ended, or too slow
            error = f"{type(exc).__name__}: {str(exc).partition(chr(10))[0]}"  # its first line
            self.tracker_state = self.tracker_state.then(TrackerState.UNREACHABLE, now, error)
            return None

        self.tracker_state = self.tracker_state.then(TrackerState.RUNNING, now)
        return stats

    def _trainer(self, driver: DriverLog, now: float) -> dict[str, Any]:
        """progress.json's trainer: its phase, its step and the phases of the step under way and of the one before."""
        step = None if self.first_step is None else self.first_step + driver.step_n - 1
        previous_step = None if step is None or not driver.previous else step - 1
        # the previous step ended where the current one began
        previous_end = driver.current[0][1] if driver.previous else None

        return {
            "phase": driver.phase,
            "since": driver.phase_start,
            "step": step,
            "timeline": {
                "current": {"step": step, "phases": self._phases(driver.current, None, now)},
                "previous": {"step": previous_step, "phases": self._phases(driver.previous, previous_end, now)},
            },
        }

    @staticmethod
    def _phases(phases: list[tuple[str, float]], end: float | None, now: float) -> list[dict[str, Any]]:
        """Each phase with its end, the next one's start (``end`` for the last, None while it lasts), and its
        seconds."""
        ends = [start for _, start in phases[1:]] + [end] if phases else []

        return [
            {
                "name": name,
                "start": start,
                "end": phase_end,
                "elapsed_s": (now if phase_end is None else phase_end) - start,
            }
            for (name, start), phase_end in zip(phases, ends, strict=True)
        ]


class PanelView:
    """The progress panel's view: a block of lines redrawn in place on a terminal, one line per refresh in a log."""

    DIM, BOLD, GREEN, YELLOW, CYAN = "2", "1", "32", "33", "36"  # ANSI SGR codes
    # ANSI control sequences
    HIDE_CURSOR_AND_CLEAR = "\x1b[?25l\x1b[2J"  # the cursor hidden, the screen cleared
    ROW_END = "\x1b[K\n"  # the rest of the row cleared, then the next row
    HOME = "\x1b[H"  # the cursor at the top: the block is redrawn over the previous one
    CLEAR_BELOW = "\x1b[J"  # what the previous block left below
    SHOW_CURSOR = "\x1b[?25h\n"  # the cursor shown again, on a line of its own
    CLOCK_FORMAT = "%H:%M:%S"  # a refresh's local time
    TREND_EVERY_S = 120.0  # between the cache-hit trend's points
    TREND_POINTS = 16  # of that trend shown
    BAR_WIDTH = 40  # a bar's columns
    LABEL_WIDTH = 10  # a row label's columns
    TOP_LOOP_TASKS = 5  # the tasks of the most looping episodes the loops row and the log line show
    FALLBACK_SIZE = (120, 24)  # columns and rows when the terminal does not report its size

    def __init__(self, target_trajectory_n: int, rollout_n: int, run_name: str, is_tty: bool) -> None:
        self.batch_groups = target_trajectory_n // rollout_n
        self.run_name = run_name
        self.is_tty = is_tty
        self.trend: collections.deque = collections.deque(maxlen=self.TREND_POINTS)
        self.trend_at = 0.0

        if is_tty:
            sys.stdout.write(self.HIDE_CURSOR_AND_CLEAR)

    def draw(
        self, stats: dict[str, Any] | None, tracker: TrackerState, driver: DriverLog, snapshot: ReplicaSnapshot
    ) -> None:
        """One refresh; ``stats`` are the step's under way (ProgressTracker.stats), None when the tracker, as
        ``tracker`` says, has none to give."""
        now = time.time()
        if snapshot.cache_hit is not None and now - self.trend_at >= self.TREND_EVERY_S:
            self.trend.append(snapshot.cache_hit)
            self.trend_at = now

        if self.is_tty:
            width = shutil.get_terminal_size(self.FALLBACK_SIZE).columns
            rows = self._rows(stats, tracker, driver, snapshot, now, width)
            block = "".join(self._fit(segments, width) + self.ROW_END for segments in rows)
            sys.stdout.write(self.HOME + block + self.CLEAR_BELOW)
        else:
            sys.stdout.write(self._line(stats, tracker, driver, snapshot, now) + "\n")
        sys.stdout.flush()

    def close(self) -> None:
        if self.is_tty:
            sys.stdout.write(self.SHOW_CURSOR)
            sys.stdout.flush()

    def _rows(
        self,
        stats: dict[str, Any] | None,
        tracker: TrackerState,
        driver: DriverLog,
        snapshot: ReplicaSnapshot,
        now: float,
        width: int,
    ) -> Iterator[list[tuple[str, str]]]:
        step = None if stats is None or stats["step"] is None else f"step {stats['step']}"
        phase = f"{driver.phase} {self._duration(now - driver.phase_start)}" if driver.phase else "no phase yet"
        head = " · ".join(part for part in ("pear", self.run_name, step, phase) if part)
        clock = time.strftime(self.CLOCK_FORMAT, time.localtime(now))
        yield [(head, self.BOLD), (" " * max(width - len(head) - len(clock), 1), ""), (clock, self.DIM)]

        if driver.is_training:  # the batch is taken: the bar is the trainer's time against the last step's
            elapsed_s, expected_s = now - driver.training_start, driver.expected_training_s
            expected_text = f" of ~{self._duration(expected_s)}" if expected_s else ""
            bar = self._bar(elapsed_s / expected_s if expected_s else 0.0, self.YELLOW)
            yield [
                self._label("training"),
                *bar,
                (f"  {driver.phase} · {self._duration(elapsed_s)}{expected_text}", ""),
            ]
        elif driver.is_testing:  # a phase of its own, which no step's training time includes
            yield [self._label("testing"), (f"the validation · {self._duration(now - driver.phase_start)}", "")]
        else:
            ready_group_n, words = self._batch(stats, driver)
            yield [self._label("batch"), *self._bar(ready_group_n / self.batch_groups, self.GREEN), (f"  {words}", "")]

        if stats is None:
            yield [self._label("episodes"), (tracker.words(), self.DIM)]
        elif not stats["finished"]:
            yield [self._label("episodes"), ("none finished yet", self.DIM)]
        else:
            finished_n = stats["finished"]
            rate = stats["turns"] / max(now - stats["started"], 1.0)
            avg = f" · avg@n {stats['avg_at_n']:.3f}" if stats["avg_at_n"] is not None else ""
            yield [
                self._label("episodes"),
                (f"{finished_n} done · ", ""),
                (f"{stats['success']} success ({100 * stats['success'] / finished_n:.1f}%)", self.GREEN),
                (f"{avg} · {rate:.1f} turns/s", ""),
            ]
            groups = f"{stats['judged']} judged · {stats['accept_groups']} kept · {stats['zero']} all-fail · "
            yield [self._label("groups"), (groups + f"{stats['one']} all-pass", "")]
            reasons = collections.Counter(stats["end_reason"]).most_common()
            yield [self._label("ended by"), (" · ".join(f"{k} {v}" for k, v in reasons), "")]
            # <task> <successes>/<done> per task, in natural order (task_2 before task_10)
            tasks = stats["tasks"]
            task_texts = [f"{name} {tasks[name][1]}/{tasks[name][0]}" for name in sorted(tasks, key=self._natural_key)]
            yield [self._label("tasks"), ("  ".join(task_texts), "")]
            yield [self._label("loops"), (self._task_loops(stats) or "none", "")]

        if not snapshot.known:
            yield [self._label("engines"), ("none discovered yet", self.DIM)]
            return

        load = (
            f"{snapshot.live}/{snapshot.known} up · gen {snapshot.gen_text} tok/s "
            f"· prompt {snapshot.prompt_text} tok/s · {snapshot.running_text} running "
            f"· {snapshot.waiting_text} waiting · {snapshot.preempt_text} preempt/min"
        )
        yield [self._label("engines"), (load, "")]
        trend = (
            [
                (f"   every {self.TREND_EVERY_S / 60:.0f} min, newest last: ", self.DIM),
                (" ".join(f"{100 * v:.1f}" for v in self.trend), self.CYAN),
            ]
            if self.trend
            else []
        )
        yield [self._label("cache hit"), (snapshot.cache_hit_text, ""), *trend]

    def _line(
        self,
        stats: dict[str, Any] | None,
        tracker: TrackerState,
        driver: DriverLog,
        snapshot: ReplicaSnapshot,
        now: float,
    ) -> str:
        """One refresh as a log line: the same numbers, `` | ``-separated."""
        parts = [time.strftime(self.CLOCK_FORMAT, time.localtime(now))]
        if stats is not None and stats["step"] is not None:
            parts.append(f"step {stats['step']}")
        if driver.phase:
            parts.append(f"{driver.phase} {self._duration(now - driver.phase_start)}")

        if driver.is_training:
            expected_text = f" of ~{self._duration(driver.expected_training_s)}" if driver.expected_training_s else ""
            parts.append(f"training {self._duration(now - driver.training_start)}{expected_text}")
        elif not driver.is_testing:  # the phase says the validation's time
            parts.append(self._batch(stats, driver)[1])

        if stats is None:
            parts.append(tracker.words())
        elif stats["finished"]:
            finished_n = stats["finished"]
            avg = f" avg@n {stats['avg_at_n']:.3f}" if stats["avg_at_n"] is not None else ""
            parts.append(
                f"done {finished_n} succ {stats['success']} ({100 * stats['success'] / finished_n:.1f}%){avg} "
                f"judged {stats['judged']} kept {stats['accept_groups']} "
                f"zero {stats['zero']} one {stats['one']}"
            )
            parts.append(" ".join(f"{k}={v}" for k, v in sorted(stats["end_reason"].items())))
            if stats["task_loops"]:
                parts.append(f"loops {self._task_loops(stats)}")
        parts.append(snapshot.line() if snapshot.known else "engines none yet")

        return " | ".join(parts)

    def _batch(self, stats: dict[str, Any] | None, driver: DriverLog) -> tuple[int, str]:
        """Groups ready for the next batch and the words after the bar."""
        if driver.available_group_n is None:  # no sampler poll in the driver log yet: this step's kept groups
            if stats is None:  # nor the tracker's
                return 0, f"0/{self.batch_groups} groups: the sampler has not polled yet"
            return stats["accept_groups"], f"{stats['accept_groups']}/{self.batch_groups} groups kept this step"

        inflight_text = f" · {driver.inflight_group_n} in flight" if driver.inflight_group_n else ""

        return driver.available_group_n, f"{driver.available_group_n}/{self.batch_groups} groups ready{inflight_text}"

    def _task_loops(self, stats: dict[str, Any]) -> str:
        """The TOP_LOOP_TASKS tasks with the most looping episodes of the window, ``<task> <episodes>`` each, the most
        first."""
        top = collections.Counter(stats["task_loops"]).most_common(self.TOP_LOOP_TASKS)

        return "  ".join(f"{name} {count}" for name, count in top)

    def _label(self, name: str) -> tuple[str, str]:
        return f"{name:<{self.LABEL_WIDTH}}", self.DIM

    def _bar(self, fraction: float, style: str) -> list[tuple[str, str]]:
        filled_column_n = round(self.BAR_WIDTH * min(max(fraction, 0.0), 1.0))

        return [("█" * filled_column_n, style), ("░" * (self.BAR_WIDTH - filled_column_n), self.DIM)]

    @staticmethod
    def _fit(segments: list[tuple[str, str]], width: int) -> str:
        """The segments cut to ``width`` columns, each in its ANSI style."""
        styled_texts, columns_left = [], width

        for text, style in segments:
            text = text[:columns_left]
            columns_left -= len(text)
            # ANSI SGR: the style on, the text, every style off
            styled_texts.append(f"\x1b[{style}m{text}\x1b[0m" if style and text else text)

        return "".join(styled_texts)

    @staticmethod
    def _duration(duration_s: float) -> str:
        minutes, seconds = divmod(int(max(duration_s, 0)), 60)
        if minutes >= 60:
            return f"{minutes // 60}h{minutes % 60:02d}m"

        return f"{minutes}m{seconds:02d}s" if minutes else f"{seconds}s"

    @staticmethod
    def _natural_key(name: str) -> list[int | str]:
        """``name`` as its runs of digits (numbers) and the text between them."""
        return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


if __name__ == "__main__":
    ProgressPanel.from_command_line().run()
