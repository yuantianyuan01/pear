import os
import time

import pytest

from pear.monitor.driver_log import DriverLog, DriverLogReader

BATCH_GROUPS = 129  # the groups a step trains on
FILLER_BYTES = 1_200_000  # the log a rollout writes after its gen line: three times the first window
T0 = time.mktime((2026, 10, 4, 0, 0, 0, 0, 0, -1))  # an earlier launch's last lines
LAUNCHED = T0 + 1800  # this launch's tracker starts
T1 = T0 + 3600  # this launch's step begins


class FakeDriverLog:
    """A synthetic driver log in train.log's format: the driver's stamped lines (phases, sampler polls) and filler."""

    def __init__(self, path) -> None:
        self.path = path
        self.lines: list[str] = []

    def phase(self, at: float, name: str) -> "FakeDriverLog":
        return self.stamped(at, f"phase {name}")

    def poll(self, at: float, running: int, finished: int) -> "FakeDriverLog":
        return self.stamped(at, f"pending: 0, running: {running}, finished: {finished}, failure: 0")

    def filler(self, at: float) -> "FakeDriverLog":
        size = 0
        while size < FILLER_BYTES:
            self.stamped(at, "episode finished " + "x" * 100)
            size += len(self.lines[-1])
        return self

    def stamped(self, at: float, body: str) -> "FakeDriverLog":
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(at))
        self.lines.append(f"\x1b[36m(TaskRunnerV1 pid=1, ip=192.0.2.1)\x1b[0m INFO:{stamp},529:{body}")
        return self

    def write(self) -> str:
        self.path.write_text("\n".join(self.lines) + "\n")
        return str(self.path)


def first_read(path: str, batch_groups: int, launch_time: float) -> DriverLog:
    """The first read of a log, by a reader of its own."""
    return DriverLogReader(path, batch_groups).read(launch_time)


def test_the_gen_phase_is_read_from_a_line_far_back_in_the_log(tmp_path):
    log = FakeDriverLog(tmp_path / "train.log").phase(T1, "step").phase(T1, "gen").filler(T1 + 60)

    state = first_read(log.poll(T1 + 2400, 600, 90).write(), BATCH_GROUPS, LAUNCHED)

    assert (state.phase, state.phase_start) == ("gen", T1)
    assert (state.available_group_n, state.inflight_group_n) == (90, 600)
    assert not state.is_training


def test_the_training_started_at_the_first_phase_after_gen(tmp_path):
    log = FakeDriverLog(tmp_path / "train.log").phase(T1, "step").phase(T1, "gen").filler(T1 + 60)
    log.poll(T1 + 2340, 600, 140).phase(T1 + 2400, "old_log_prob").filler(T1 + 2460)

    state = first_read(log.phase(T1 + 2700, "update_actor").write(), BATCH_GROUPS, LAUNCHED)

    assert (state.phase, state.phase_start, state.training_start) == ("update_actor", T1 + 2700, T1 + 2400)
    assert state.available_group_n == 140 - BATCH_GROUPS  # the trainer took its batch after the poll


def test_the_lines_of_an_earlier_launch_are_left_out(tmp_path):
    # a cold start: the earlier launch's gen line and its last poll, then this launch's lines without a phase yet
    log = FakeDriverLog(tmp_path / "train.log").phase(T0, "gen").poll(T0 + 60, 500, 70).filler(LAUNCHED + 60)

    state = first_read(log.write(), BATCH_GROUPS, LAUNCHED)

    fields = (state.phase, state.phase_start, state.available_group_n, state.inflight_group_n)
    assert fields == (None, None, None, None)


def test_this_launch_s_step_is_read_past_the_lines_of_an_earlier_launch(tmp_path):
    log = FakeDriverLog(tmp_path / "train.log").phase(T0, "update_actor").poll(T0 + 60, 500, 70).filler(LAUNCHED + 60)
    log.phase(T1, "step").phase(T1, "gen").poll(T1 + 60, 600, 10)

    state = first_read(log.write(), BATCH_GROUPS, LAUNCHED)

    assert (state.phase, state.phase_start, state.available_group_n) == ("gen", T1, 10)


def test_the_sampler_s_polls_while_the_trainer_validates_are_left_out(tmp_path):
    # the step's gen poll, its training, then a validation whose sampler polls the validation's 150 episodes
    log = FakeDriverLog(tmp_path / "train.log").phase(T1, "step").phase(T1, "gen").poll(T1 + 60, 600, 140)
    log.phase(T1 + 120, "old_log_prob").phase(T1 + 300, "testing").poll(T1 + 360, 150, 0).poll(T1 + 420, 40, 110)

    state = first_read(log.write(), BATCH_GROUPS, LAUNCHED)

    assert state.phase == "testing"
    # the training's last poll, its batch taken since
    assert (state.available_group_n, state.inflight_group_n) == (140 - BATCH_GROUPS, 600)


def test_the_polls_of_the_validation_before_the_first_step_are_left_out(tmp_path):
    # a launch that validates before its first step: verl's fit logs the phase testing before it as before a step's
    log = FakeDriverLog(tmp_path / "train.log").phase(T0, "gen").poll(T0 + 60, 500, 70)
    log.phase(T1, "testing").poll(T1 + 60, 29, 1)

    state = first_read(log.write(), BATCH_GROUPS, LAUNCHED)

    assert (state.phase, state.available_group_n, state.inflight_group_n) == ("testing", None, None)


def test_a_validation_after_a_step_s_training_is_no_training(tmp_path):
    # the panel shows the validation as its own phase, not as training that runs longer than the last step's
    log = FakeDriverLog(tmp_path / "train.log").phase(T1, "step").phase(T1, "gen").poll(T1 + 60, 600, 140)
    log.phase(T1 + 120, "update_actor").phase(T1 + 300, "testing")

    state = first_read(log.write(), BATCH_GROUPS, LAUNCHED)

    assert (state.phase, state.phase_start, state.is_testing, state.is_training) == ("testing", T1 + 300, True, False)
    assert (state.training_start, state.expected_training_s) == (None, None)


def test_a_read_parses_only_what_the_log_gained_since_the_one_before(tmp_path):
    # the phases past the log's first bytes, which every read compares
    log = FakeDriverLog(tmp_path / "train.log").filler(LAUNCHED + 60).phase(T1, "step").phase(T1, "gen")
    reader = DriverLogReader(log.write(), BATCH_GROUPS)
    assert reader.read(LAUNCHED).phase == "gen"

    # the bytes read before are not read again: a change to them in place is not seen, what was appended is
    text = log.path.read_text()
    log.path.write_text(text.replace("phase gen", "phase adv") + log.poll(T1 + 60, 600, 90).lines[-1] + "\n")
    state = reader.read(LAUNCHED)

    assert (state.phase, state.available_group_n, reader.offset) == ("gen", 90, os.path.getsize(log.path))


def test_a_line_still_being_written_waits_for_its_end(tmp_path):
    log = FakeDriverLog(tmp_path / "train.log").phase(T1, "step")
    reader = DriverLogReader(log.write(), BATCH_GROUPS)
    reader.read(LAUNCHED)
    gen_line = log.phase(T1 + 1, "gen").lines[-1]

    with log.path.open("a") as appended:
        appended.write(gen_line[:30])
    assert reader.read(LAUNCHED).phase == "step"
    with log.path.open("a") as appended:
        appended.write(gen_line[30:] + "\n")
    assert reader.read(LAUNCHED).phase == "gen"


@pytest.mark.parametrize("anew", ["another file", "shorter"])
def test_a_log_written_anew_is_read_again_from_its_start(tmp_path, anew):
    log = FakeDriverLog(tmp_path / "train.log").phase(T1, "step").phase(T1, "gen").filler(T1 + 60)
    reader = DriverLogReader(log.write(), BATCH_GROUPS)
    assert reader.read(LAUNCHED).phase == "gen"

    rewritten = FakeDriverLog(tmp_path / "rewritten.log").phase(T1 + 100, "step").phase(T1 + 100, "testing")
    if anew == "another file":  # moved away and created again: another inode at the path
        os.replace(rewritten.write(), log.path)
    else:  # truncated and written again: the same file, shorter than what was read
        log.path.write_text("\n".join(rewritten.lines) + "\n")
    state = reader.read(LAUNCHED)

    assert (state.phase, state.step_n, state.current) == ("testing", 1, [("step", T1 + 100), ("testing", T1 + 100)])


def test_the_phases_of_the_step_under_way_and_of_the_one_before(tmp_path):
    # the validation before the first step, then two steps, the second's batch awaited
    log = FakeDriverLog(tmp_path / "train.log").phase(T1, "testing")
    log.phase(T1 + 60, "step").phase(T1 + 60, "gen").phase(T1 + 600, "update_actor").phase(T1 + 900, "testing")
    reader = DriverLogReader(log.phase(T1 + 1000, "step").phase(T1 + 1000, "gen").write(), BATCH_GROUPS)

    state = reader.read(LAUNCHED)

    assert state.step_n == 2
    assert state.previous == [("step", T1 + 60), ("gen", T1 + 60), ("update_actor", T1 + 600), ("testing", T1 + 900)]
    assert state.current == [("step", T1 + 1000), ("gen", T1 + 1000)]
    # before its first step: the launch's own phases
    first = first_read(FakeDriverLog(tmp_path / "first.log").phase(T1, "testing").write(), BATCH_GROUPS, LAUNCHED)
    assert (first.step_n, first.previous, first.current) == (0, [], [("testing", T1)])


def test_another_launch_s_lines_are_read_from_its_first(tmp_path):
    log = FakeDriverLog(tmp_path / "train.log").phase(T1, "step").phase(T1, "gen")
    reader = DriverLogReader(log.write(), BATCH_GROUPS)
    assert reader.read(LAUNCHED).step_n == 1

    # the next launch of the run appends to its log
    later = T1 + 7200
    with log.path.open("a") as appended:
        appended.write(log.phase(later + 60, "testing").lines[-1] + "\n")
    state = reader.read(later)

    assert (state.phase, state.step_n, state.previous, state.current) == ("testing", 0, [], [("testing", later + 60)])


def test_a_log_truncated_in_place_and_written_past_the_last_read_is_read_again_from_its_start(tmp_path):
    log = FakeDriverLog(tmp_path / "train.log").phase(T1, "step").phase(T1, "gen")
    reader = DriverLogReader(log.write(), BATCH_GROUPS)
    assert reader.read(LAUNCHED).phase == "gen"
    inode = os.stat(log.path).st_ino

    # the same file, truncated and written again between two reads, longer than what the first read had read
    rewritten = FakeDriverLog(tmp_path / "rewritten.log").phase(T1 + 100, "step").phase(T1 + 100, "testing")
    rewritten.filler(T1 + 110)
    with open(log.path, "r+") as same_file:
        same_file.truncate(0)
        same_file.write("\n".join(rewritten.lines) + "\n")
    assert os.stat(log.path).st_ino == inode and os.path.getsize(log.path) > reader.offset
    state = reader.read(LAUNCHED)

    assert (state.phase, state.step_n, state.current) == ("testing", 1, [("step", T1 + 100), ("testing", T1 + 100)])
