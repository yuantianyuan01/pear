from __future__ import annotations

import glob
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import ClassVar

# the trainer's phases (trainer_base.marked_timer): ``step`` begins a step, ``gen`` = it waits for its batch (the
# separate trainer also waits in ``step``), ``testing`` = it validates (after a step, and before the first)
WAIT_PHASES = ("gen", "step")
STEP_PHASE = "step"
VALIDATION_PHASE = "testing"


@dataclass
class DriverLog:
    """What a launch's driver log says: the sampler's last poll (prompt groups the next batch can draw on, groups in
    flight), the trainer's phase with its start and, while it trains, since when and how long the last finished step
    trained (the run's metrics files); and the steps the trainer began with the phases, ``(name, start)``, of the one
    under way (``current``, since its ``step`` line; before the first, the launch's own, such as the validation before
    it) and of the one before (``previous``)."""

    available_group_n: int | None = None
    inflight_group_n: int | None = None
    phase: str | None = None
    phase_start: float | None = None
    training_start: float | None = None  # the first phase after the last gen: the trainer took its batch
    expected_training_s: float | None = None
    step_n: int = 0  # the steps the trainer began in the launch
    current: list[tuple[str, float]] = field(default_factory=list)
    previous: list[tuple[str, float]] = field(default_factory=list)

    @property
    def is_training(self) -> bool:
        """Whether the trainer trains on the batch it took: its phase is past the wait for it and is no validation."""
        return self.phase not in (None, *WAIT_PHASES, VALIDATION_PHASE)

    @property
    def is_testing(self) -> bool:
        """Whether the trainer validates: after a step or before the first."""
        return self.phase == VALIDATION_PHASE


class DriverLogReader:
    """A launch's driver log read as it grows: each read parses only the bytes appended since the one before, from the
    launch's first line on (the lines stamped before the launch began are an earlier launch's); a log written anew
    (another file at the path, a shorter one, or the same file with other first bytes: truncated and written again) or
    another launch is read again from its first line."""

    POLL_PATTERN: ClassVar[re.Pattern] = re.compile(r"pending: (\d+), running: (\d+), finished: (\d+)")
    PHASE_PATTERN: ClassVar[re.Pattern] = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+:phase ([a-z_]+)")
    # the driver's lines, by their stamp
    STAMP_PATTERN: ClassVar[re.Pattern] = re.compile(rb"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+:")
    STAMP_FORMAT: ClassVar[str] = "%Y-%m-%d %H:%M:%S"  # their local time: as text, it sorts as time does
    # the log's end read back for the launch's first line, doubled until it holds a line of an earlier launch
    SEARCH_BYTES: ClassVar[int] = 400_000
    # the log's first bytes, read at every read: a log the driver appends to keeps them, one written again shows others
    HEAD_BYTES: ClassVar[int] = 4096
    TAIL_BYTES: ClassVar[int] = 400_000  # read back from a metrics file's end: its last record
    TRAINING_TIMERS: ClassVar[tuple[str, ...]] = (
        "old_log_prob",
        "adv",
        "update_actor",
        "update_weights",
        "save_checkpoint",
    )

    def __init__(self, path: str, batch_groups: int) -> None:
        self.path = path
        self.batch_groups = batch_groups
        self.launch_time: float | None = None
        self._restart()

    def read(self, launch_time: float) -> DriverLog:
        """What the log says of the launch begun at ``launch_time``, its new bytes parsed; nothing while there is no
        log (a panel starts with the launch, before the driver writes it)."""
        if launch_time != self.launch_time:  # another launch's: from its first line
            self.launch_time = launch_time
            self._restart()
        try:
            status = os.stat(self.path)
        except FileNotFoundError:
            self._restart()
            return DriverLog()

        with open(self.path, "rb") as log:
            head = log.read(self.HEAD_BYTES)
            written_anew = (
                (status.st_dev, status.st_ino) != self.identity
                or status.st_size < self.offset
                or not head.startswith(self.head)
            )
            if written_anew:
                self._restart()
                self.identity = (status.st_dev, status.st_ino)
                self.offset = self._launch_offset(status.st_size)
            self.head = head  # up to HEAD_BYTES as the log grows
            log.seek(self.offset)
            data = log.read()
        self.offset += len(data)

        # whole lines only: the last one may still be written
        lines = (self.partial + data).split(b"\n")
        self.partial = lines.pop()
        for line in lines:
            self._parse(line)

        return self._state()

    def _restart(self) -> None:
        """Forgets what it read: the next read starts at the launch's first line."""
        self.identity: tuple[int, int] | None = None  # the log's file, by device and inode
        self.head = b""  # its first bytes as the last read found them
        self.offset = 0  # where the next read begins
        self.partial = b""  # the bytes of a line not ended yet
        self.phase: str | None = None
        self.phase_start: float | None = None
        self.after_wait_start: float | None = None  # the start of the first phase after the last wait
        self.poll: tuple[int, int, int] | None = None  # the last poll's pending, running and finished groups
        self.batch_taken = False  # whether the trainer took its batch since the last poll
        self.step_n = 0
        self.current: list[tuple[str, float]] = []
        self.previous: list[tuple[str, float]] = []

    def _launch_offset(self, size: int) -> int:
        """Where the launch's first line begins: after the last line stamped before the launch, back from the end."""
        launch_stamp = time.strftime(self.STAMP_FORMAT, time.localtime(self.launch_time)).encode()
        window = self.SEARCH_BYTES

        with open(self.path, "rb") as log:
            while True:
                start = max(size - window, 0)
                log.seek(start)
                data = log.read(size - start)
                earlier = [match for match in self.STAMP_PATTERN.finditer(data) if match.group(1) < launch_stamp]
                if earlier:
                    end = data.find(b"\n", earlier[-1].end())
                    return start + end + 1 if end >= 0 else size
                if start == 0:
                    return 0
                window *= 2

    def _parse(self, line_bytes: bytes) -> None:
        line = line_bytes.decode("utf-8", errors="replace")
        phase = self.PHASE_PATTERN.search(line)
        if phase is not None:
            self._phase(phase.group(2), time.mktime(time.strptime(phase.group(1), self.STAMP_FORMAT)))
            return

        poll = self.POLL_PATTERN.search(line)
        # the sampler's polls while the trainer validates count the validation's groups, not the training's
        if poll is not None and self.phase != VALIDATION_PHASE:
            self.poll = tuple(int(group) for group in poll.groups())
            self.batch_taken = False

    def _phase(self, name: str, start: float) -> None:
        if name == STEP_PHASE:  # a step begins: the one before is the previous
            self.previous, self.current = self.current, []
            self.step_n += 1
        self.current.append((name, start))
        self.phase, self.phase_start = name, start

        if name in WAIT_PHASES:
            self.after_wait_start = None
        else:
            if self.after_wait_start is None:
                self.after_wait_start = start
            # a later phase other than gen/step: the trainer has taken its batch from the groups the poll counted
            self.batch_taken = True

    def _state(self) -> DriverLog:
        state = DriverLog(
            phase=self.phase,
            phase_start=self.phase_start,
            step_n=self.step_n,
            current=list(self.current),
            previous=list(self.previous),
        )
        if state.is_training:
            state.training_start = self.after_wait_start
            state.expected_training_s = self._expected_training_s(os.path.dirname(self.path))
        if self.poll is not None:
            # the sampler polls once a minute while the trainer waits, after its evictions: `finished` is what the
            # next batch can draw on (groups carried over from earlier steps included)
            pending_n, running_n, finished_n = self.poll
            state.available_group_n = max(finished_n - self.batch_groups, 0) if self.batch_taken else finished_n
            state.inflight_group_n = pending_n + running_n

        return state

    @classmethod
    def _expected_training_s(cls, run_dir: str) -> float | None:
        """The trainer-side seconds of the last finished step (old log-probs to checkpoint), from its metrics record."""
        for path in sorted(glob.glob(os.path.join(run_dir, "metrics_*.jsonl")), key=os.path.getmtime, reverse=True):
            with open(path, "rb") as f:
                f.seek(max(os.path.getsize(path) - cls.TAIL_BYTES, 0))
                lines = f.read().decode("utf-8", errors="replace").splitlines()

            for line in reversed(lines):
                try:
                    data = json.loads(line).get("data", {})
                except ValueError:  # the first line of the tail is cut
                    continue
                if "timing_s/update_actor" in data:
                    return sum(data.get(f"timing_s/{timer}", 0.0) for timer in cls.TRAINING_TIMERS)

        return None
