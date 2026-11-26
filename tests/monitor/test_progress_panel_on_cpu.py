import collections
import io
import itertools
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
import ray

from first_line import FirstLine
from pear.envs.libero.env import LiberoEnv
from pear.monitor import metrics as metrics_module
from pear.monitor.behavior import EnvClassSpec
from pear.monitor.driver_log import DriverLog
from pear.monitor.metrics import ReplicaMetrics, ReplicaSnapshot
from pear.monitor.progress_panel import PanelView, ProgressPanel, TrackerState
from pear.monitor.progress_tracker import ProgressTracker
from pear.rollout.server import PearVLLMServer
from repository import REPO

ENV_CLASSES = [EnvClassSpec.of(LiberoEnv)]  # the env classes of the run's tool config

COMM_CHARS = 15  # the kernel's comm field of a process, without its terminator
RUNNING = TrackerState(TrackerState.RUNNING, 0.0)  # a tracker that answered
PANEL_EXIT_S = 60  # for the panel to leave after its signal
FIRST_LINE_S = 180  # for a cluster to start, and for a panel to reach its first refresh
REFRESH_TEXT = " | engines "  # in every refresh line of a panel whose output is not a terminal
# the sitecustomize of a cluster whose machines do not have the repository: its processes refuse every import of pear,
# whatever the environment has installed
NO_PEAR_SITECUSTOMIZE = """
import sys


class NoPear:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name.split(".")[0] == "pear":
            raise ModuleNotFoundError(f"No module named {name!r}")


sys.meta_path.insert(0, NoPear)
"""
# a local Ray cluster in a process of its own: it says its address and whether a worker of it can import pear, and ends
# when its input closes
CLUSTER_PROGRAM = """
import sys

import ray

context = ray.init(num_cpus=1, include_dashboard=False)  # with LocalRayCluster.ENVIRONMENT, from its fixture


@ray.remote
def worker_imports_pear():
    try:
        import pear
    except ModuleNotFoundError:
        return False
    return True


print(context.address_info["address"], ray.get(worker_imports_pear.remote()), flush=True)
sys.stdin.read()
"""
REPLICA = "192.0.2.1:8000"  # a replica's address, of the range reserved for documentation
SAMPLE_PERIOD_S = 10  # between two samples of the replica
# a replica's metrics at its first sample and what a sample period adds to its counters
FIRST_SAMPLE = {
    "num_requests_running": 3,
    "num_requests_waiting": 1,
    "prompt_tokens_total": 1000,
    "generation_tokens_total": 400,
    "num_preemptions_total": 0,
    "prefix_cache_queries_total": 1000,
    "prefix_cache_hits_total": 500,
    "external_prefix_cache_hits_total": 100,
}
SAMPLE_INCREASES = {
    "prompt_tokens_total": 20000,
    "generation_tokens_total": 5000,
    "num_preemptions_total": 1,
    "prefix_cache_queries_total": 20000,
    "prefix_cache_hits_total": 12000,
    "external_prefix_cache_hits_total": 4000,
}


@pytest.fixture(scope="module")
def cluster_address(local_ray_cluster):
    # a local Ray cluster, which the panel joins as a recipe's panel joins the run's
    with local_ray_cluster(num_cpus=1) as context:
        yield context.address_info["address"]


@pytest.fixture
def cluster_without_the_repository(local_ray_cluster, tmp_path):
    # the address of a cluster whose processes cannot import pear: the raylet and its workers load the sitecustomize
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(NO_PEAR_SITECUSTOMIZE)
    cluster = subprocess.Popen(
        [sys.executable, "-c", CLUSTER_PROGRAM],
        env={**os.environ, **local_ray_cluster.ENVIRONMENT, "PYTHONPATH": str(site_dir)},
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    try:
        address, worker_imports_pear = FirstLine.of(cluster, FIRST_LINE_S).split()
        assert worker_imports_pear == "False"
        yield address
    finally:
        cluster.stdin.close()
        cluster.wait(PANEL_EXIT_S)


@pytest.fixture
def sampled_replica(monkeypatch):
    # one replica sampled twice, a sample period apart, whose /metrics answers leave out the metrics named
    def sample(*absent_names: str) -> ReplicaSnapshot:
        second_sample = {name: value + SAMPLE_INCREASES.get(name, 0) for name, value in FIRST_SAMPLE.items()}
        answers = iter(
            "".join(
                f'vllm:{name}{{engine="0",model_name="m"}} {float(value)}\n'
                for name, value in metrics.items()
                if name not in absent_names
            ).encode()
            for metrics in (FIRST_SAMPLE, second_sample)
        )
        seconds = itertools.count(step=SAMPLE_PERIOD_S)
        sampled_metrics = ReplicaMetrics()
        sampled_metrics.history[REPLICA] = collections.deque(maxlen=ReplicaMetrics.HISTORY)

        # the module's clock alone: a sample's time, not a log record's
        with monkeypatch.context() as patch:
            patch.setattr(ReplicaMetrics, "_get", staticmethod(lambda address, limit=None: next(answers)))
            patch.setattr(metrics_module, "time", SimpleNamespace(time=lambda: float(next(seconds))))
            sampled_metrics.snapshot()

            return sampled_metrics.snapshot()

    return sample


def test_the_snapshot_holds_the_replicas_rates_between_two_samples(sampled_replica):
    snapshot = sampled_replica()

    assert (snapshot.live, snapshot.known, snapshot.running, snapshot.waiting) == (1, 1, 3, 1)
    assert (snapshot.gen_tps, snapshot.prompt_tps, snapshot.preempt_per_min) == (500.0, 2000.0, 6.0)
    # the GPU's and LMCache's hits among the queried tokens
    assert snapshot.cache_hit == 0.8
    assert snapshot.line() == "engines 1/1 gen 0.5k tok/s prompt 2k tok/s run 3 wait 1 cachehit 80.0% preempt 6/min"


def test_a_metric_a_replica_does_not_report_shows_as_missing_and_is_said_once(sampled_replica, monkeypatch):
    stream = io.StringIO()
    monkeypatch.setattr(metrics_module.logger.handlers[0], "stream", stream)

    # as after a vLLM that renamed the metric
    snapshot = sampled_replica("generation_tokens_total")

    # not a rate of 0 tokens a second, and the numbers of the other metrics as they are
    assert snapshot.gen_tps is None
    assert (snapshot.prompt_tps, snapshot.running, snapshot.cache_hit) == (2000.0, 3, 0.8)
    assert snapshot.line() == "engines 1/1 gen n/a tok/s prompt 2k tok/s run 3 wait 1 cachehit 80.0% preempt 6/min"
    stats = {"step": None, "finished": 0, "accept_groups": 0}  # of a run without a finished episode
    rows = PanelView(target_trajectory_n=2, rollout_n=1, run_name="run", is_tty=False)._rows(
        stats, RUNNING, DriverLog(), snapshot, now=0.0, width=120
    )
    assert "gen n/a tok/s" in "".join(text for row in rows for text, _ in row)
    # over the two samples
    assert stream.getvalue().count("vllm:generation_tokens_total") == 1
    assert REPLICA in stream.getvalue()


def test_the_rows_of_a_run_with_finished_episodes(sampled_replica):
    stats = {
        "step": 3,
        "started": 0.0,
        "finished": 4,
        "success": 1,
        "avg_at_n": 0.25,
        "turns": 40,
        "judged": 2,
        "accept_groups": 1,
        "zero": 1,
        "one": 0,
        "end_reason": {"env": 2, "loop": 1, "budget": 1},
        "tasks": {"task_10": [1, 0], "task_2": [3, 1]},
        "task_loops": {},
    }
    view = PanelView(target_trajectory_n=4, rollout_n=2, run_name="run", is_tty=False)

    rows = view._rows(stats, RUNNING, DriverLog(), sampled_replica(), now=10.0, width=120)

    assert ["".join(text for text, _ in row) for row in rows][2:] == [
        "episodes  4 done · 1 success (25.0%) · avg@n 0.250 · 4.0 turns/s",
        "groups    2 judged · 1 kept · 1 all-fail · 0 all-pass",
        "ended by  env 2 · loop 1 · budget 1",
        # in natural order: task_2 before task_10
        "tasks     task_2 1/3  task_10 0/1",
        "loops     none",
        "engines   1/1 up · gen 0.5k tok/s · prompt 2k tok/s · 3 running · 1 waiting · 6 preempt/min",
        "cache hit 80.0%",
    ]
    line = view._line(stats, RUNNING, DriverLog(), sampled_replica(), now=10.0)
    assert " | budget=1 env=2 loop=1 | " in line and "loops" not in line

    # the tasks of the most looping episodes, the most first, TOP_LOOP_TASKS of them
    stats["task_loops"] = {f"task_{index}": index for index in range(1, PanelView.TOP_LOOP_TASKS + 2)}
    rows = list(view._rows(stats, RUNNING, DriverLog(), sampled_replica(), now=10.0, width=120))
    loops = "task_6 6  task_5 5  task_4 4  task_3 3  task_2 2"
    assert "".join(text for text, _ in rows[6]) == f"loops     {loops}"
    assert f" | loops {loops} | " in view._line(stats, RUNNING, DriverLog(), sampled_replica(), now=10.0)


def test_the_batch_row_counts_the_groups_ready_for_the_trainer_and_those_in_flight():
    view = PanelView(target_trajectory_n=8, rollout_n=2, run_name="run", is_tty=False)
    stats = {"accept_groups": 1}

    # before the sampler's first poll in the driver log: the groups the filter kept this step
    assert view._batch(stats, DriverLog()) == (1, "1/4 groups kept this step")
    assert view._batch(stats, DriverLog(available_group_n=3, inflight_group_n=5)) == (
        3,
        "3/4 groups ready · 5 in flight",
    )
    assert view._batch(stats, DriverLog(available_group_n=3, inflight_group_n=0)) == (3, "3/4 groups ready")


def ended(uid: str, success: bool, task: str) -> dict:
    """An episode's record as the agent loop reports it: its EPISODE_END record, its one turn grounded."""
    return {
        "step": 1,
        "uid": uid,
        "success": success,
        "task": task,
        "num_chunks": 5,
        "end_reason": "env",
        "turn_coords": [1],
        "moves": [],
        "capped_turns": 0,
        "loop_turns": 0,
        "loop_tokens": 0,
        "top_word_densities": [],
        "env_class": "LiberoEnv",
        "frames": "saved",
    }


def test_the_tracker_shows_the_step_under_way_and_hands_the_trainer_each_step_s_window():
    # a launch that begins at step 5: a group of mixed outcomes ends in its first step, and a group won ends one
    # episode in each step
    tracker = ProgressTracker(rollout_n=2, env_classes=ENV_CLASSES)
    assert (tracker.stats()["first_step"], tracker.stats()["step"]) == (None, None)  # claimed, the trainer loading
    tracker.begin(5)
    for uid, success, task in (("mixed", True, "task_1"), ("mixed", False, "task_1"), ("won", True, "task_2")):
        tracker.report(ended(uid, success, task))

    under_way = tracker.stats()
    first = tracker.close(step=5)
    tracker.report(ended("won", True, "task_2"))
    second = tracker.stats()

    # what the panel showed last is what the trainer logged of the step
    assert under_way == first
    assert (first["step"], first["finished"], first["success"]) == (5, 3, 2)
    # the group of mixed outcomes is the one a filter keeps; the one won is judged where its second episode ended
    assert (first["judged"], first["accept_groups"], first["zero"], first["one"]) == (1, 1, 0, 0)
    assert (second["step"], second["finished"], second["judged"], second["one"], second["avg_at_n"]) == (
        6,
        1,
        1,
        1,
        1.0,
    )
    assert first["tasks"] == {"task_1": [2, 1], "task_2": [1, 1]}
    assert first["task_loops"] == {}
    # the turns of the launch's episodes
    assert (first["turns"], second["turns"]) == (15, 20)
    assert (first["first_step"], second["first_step"]) == (5, 5)


def test_the_tracker_judges_a_restored_group_with_the_sessions_it_had_stored_and_counts_none_of_them():
    tracker = ProgressTracker(rollout_n=2, env_classes=ENV_CLASSES)
    tracker.begin(5)
    tracker.restore({"restored": [True]})  # its first session ended before the checkpoint, in an earlier launch
    tracker.report(ended("restored", False, "task_1"))

    stats = tracker.close(step=5)

    assert (stats["finished"], stats["success"], stats["judged"], stats["accept_groups"]) == (1, 0, 1, 1)


@pytest.mark.parametrize(
    ("tracker", "words"),
    [
        (TrackerState(TrackerState.ABSENT, 0.0), "no tracker: the trainer has not begun its launch, or has ended it"),
        (
            TrackerState(
                TrackerState.UNREACHABLE, time.mktime((2026, 11, 19, 21, 30, 5, 0, 0, -1)), "GetTimeoutError: x"
            ),
            "tracker unreachable since 21:30:05: GetTimeoutError: x",
        ),
    ],
    ids=["absent", "unreachable"],
)
def test_without_the_tracker_s_numbers_the_panel_says_why_beside_the_driver_log_and_the_engines(
    sampled_replica, tracker, words
):
    view = PanelView(target_trajectory_n=4, rollout_n=2, run_name="run", is_tty=False)

    rows = [
        "".join(text for text, _ in row) for row in view._rows(None, tracker, DriverLog(), sampled_replica(), 10.0, 120)
    ]
    line = view._line(None, tracker, DriverLog(), sampled_replica(), now=10.0)

    assert rows[0].startswith("pear · run · no phase yet")
    assert rows[1:3] == [
        "batch     " + "░" * PanelView.BAR_WIDTH + "  0/2 groups: the sampler has not polled yet",
        f"episodes  {words}",
    ]
    # no step and no episodes: the clock, the batch's words, the tracker's state, the engines
    assert line.split(" | ")[1:3] == ["0/2 groups: the sampler has not polled yet", words]
    assert len(line.split(" | ")) == 4 and line.split(" | ")[3].startswith("engines")


def test_testing_is_a_phase_of_its_own_and_no_part_of_the_training(sampled_replica):
    stats = {"step": 3, "started": 0.0, "finished": 0, "accept_groups": 0}
    driver = DriverLog(phase="testing", phase_start=4.0, available_group_n=2, inflight_group_n=5)
    view = PanelView(target_trajectory_n=4, rollout_n=2, run_name="run", is_tty=False)

    rows = [
        "".join(text for text, _ in row) for row in view._rows(stats, RUNNING, driver, sampled_replica(), 10.0, 120)
    ]
    line = view._line(stats, RUNNING, driver, sampled_replica(), now=10.0)

    assert rows[1] == "testing   the validation · 6s"
    assert line.split(" | ")[1:3] == ["step 3", "testing 6s"]
    assert "training" not in line and "training" not in "".join(rows)


class LaunchTrackers:
    """The launch's tracker as a panel's refreshes find it by name, one script entry per refresh: None (there is
    none), its stats or the error of a call to it."""

    def __init__(self, monkeypatch, *script) -> None:
        self.script = list(script)
        monkeypatch.setattr(ProgressTracker, "lookup", staticmethod(self.lookup))
        monkeypatch.setattr(ProgressTracker, "call", staticmethod(self.call))

    def lookup(self, run_dir: str):
        self.answer = self.script.pop(0)
        return None if self.answer is None else "the launch's tracker"

    def call(self, tracker, method: str):
        assert method == "stats"
        if isinstance(self.answer, Exception):
            raise self.answer
        return dict(self.answer)


def stamped(at: float, body: str) -> str:
    """A line of the driver's, stamped as its logging does."""
    return f"(TaskRunner pid=1) INFO:{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(at))},529:{body}\n"


@pytest.fixture
def panel(tmp_path, sampled_replica, capsys):
    """A panel that writes progress.json, its replicas one sampled replica; its refreshes' lines from capsys."""
    panel = ProgressPanel(target_trajectory_n=4, rollout_n=2, run_dir=str(tmp_path), writes_numbers=True)
    snapshot = sampled_replica()
    panel.replica_metrics = SimpleNamespace(snapshot=lambda: snapshot)

    return panel


def test_a_panel_says_whether_and_since_when_it_reaches_the_tracker_and_never_shows_old_numbers(
    panel, monkeypatch, capsys
):
    tracker = ProgressTracker(rollout_n=2, env_classes=ENV_CLASSES)
    tracker.begin(4)
    tracker.report(ended("mixed", True, "task_1"))
    # before the launch claimed its tracker, then the tracker's stats, a call too slow, the tracker gone with its
    # trainer, then no tracker any more
    trackers = LaunchTrackers(
        monkeypatch,
        None,
        tracker.stats(),
        ray.exceptions.GetTimeoutError("Get timed out: some object(s) not ready."),
        ray.exceptions.ActorDiedError(),
        None,
    )
    numbers, lines = [], []
    for _ in trackers.script[:]:
        panel.refresh()
        numbers.append(json.loads((Path(panel.run_dir) / "progress.json").read_text()))
        lines.append(capsys.readouterr().out.strip())

    assert [refresh["tracker"]["state"] for refresh in numbers] == [
        "absent",
        "running",
        "unreachable",
        "unreachable",
        "absent",
    ]
    # only the tracker that answered gives numbers: none are kept from an earlier refresh
    assert [refresh["stats"] is not None for refresh in numbers] == [False, True, False, False, False]
    assert ("done 1 succ 1" in lines[1], "done" in lines[2], "done" in lines[3]) == (True, False, False)
    # unreachable since the first call that failed, with the last error
    assert numbers[3]["tracker"]["since"] == numbers[2]["tracker"]["since"]
    assert numbers[3]["tracker"]["error"] == "ActorDiedError: The actor died unexpectedly before finishing this task."
    since = time.strftime(PanelView.CLOCK_FORMAT, time.localtime(numbers[2]["tracker"]["since"]))
    assert f"tracker unreachable since {since}: GetTimeoutError: Get timed out" in lines[2]
    assert "no tracker: the trainer has not begun its launch, or has ended it" in lines[4]


def test_progress_json_holds_the_trainer_s_step_and_the_phases_of_its_last_two_steps(panel, monkeypatch):
    # a launch begun at step 4 that validated before its first step and is in its second, its batch awaited
    tracker = ProgressTracker(rollout_n=2, env_classes=ENV_CLASSES)
    tracker.begin(4)
    LaunchTrackers(monkeypatch, tracker.stats())
    start = float(int(tracker.start_time) + 2)  # the driver's stamps are of whole seconds
    phases = [(0, "testing"), (60, "step"), (60, "gen"), (600, "update_actor"), (900, "testing"), (1000, "step")]
    lines = [stamped(start + offset, f"phase {name}") for offset, name in [*phases, (1000, "gen")]]
    (Path(panel.run_dir) / "train.log").write_text("".join(lines))

    panel.refresh()
    trainer = json.loads((Path(panel.run_dir) / "progress.json").read_text())["trainer"]

    assert (trainer["phase"], trainer["since"], trainer["step"]) == ("gen", start + 1000, 5)
    current, previous = trainer["timeline"]["current"], trainer["timeline"]["previous"]
    assert (current["step"], previous["step"]) == (5, 4)
    assert [(phase["name"], phase["start"], phase["end"]) for phase in previous["phases"]] == [
        ("step", start + 60, start + 60),
        ("gen", start + 60, start + 600),
        ("update_actor", start + 600, start + 900),
        ("testing", start + 900, start + 1000),  # the step's validation, until the next step began
    ]
    assert [(phase["name"], phase["end"]) for phase in current["phases"]] == [("step", start + 1000), ("gen", None)]
    assert previous["phases"][1]["elapsed_s"] == 540
    assert current["phases"][1]["elapsed_s"] == pytest.approx(time.time() - (start + 1000), abs=5)


@pytest.mark.parametrize(
    ("phases", "first_step", "step"),
    [
        ([(0, "testing")], 4, 3),  # a training validating its checkpoint (step 3) before its first step
        ([(0, "testing"), (60, "step"), (60, "gen")], 4, 4),  # in its first step
        ([(0, "step")], 242, 242),  # an evaluation (pear.eval.embodied), one step: eval_step
    ],
    ids=["training before its first step", "training", "evaluation"],
)
def test_progress_json_holds_the_step_of_a_training_and_of_an_evaluation(panel, monkeypatch, phases, first_step, step):
    tracker = ProgressTracker(rollout_n=2, env_classes=ENV_CLASSES)
    tracker.begin(first_step)
    LaunchTrackers(monkeypatch, tracker.stats())
    start = float(int(tracker.start_time) + 2)
    lines = [stamped(start + offset, f"phase {name}") for offset, name in phases]
    (Path(panel.run_dir) / "train.log").write_text("".join(lines))

    panel.refresh()
    trainer = json.loads((Path(panel.run_dir) / "progress.json").read_text())["trainer"]

    assert (trainer["step"], trainer["timeline"]["current"]["step"]) == (step, step)


def test_the_panel_looks_for_the_process_name_of_pears_server_actor():
    # Ray titles an actor's process ray::<class name>, and psutil names it by the kernel's comm field of it
    assert ReplicaMetrics.SERVER_ACTOR == f"ray::{PearVLLMServer.__name__}"[:COMM_CHARS]


def test_a_node_s_replicas_are_the_listeners_of_server_actors_that_answer_with_vllm_counters(monkeypatch):
    # a node's TCP sockets as psutil lists them, each with its process's name (psutil.Process.name)
    listening = psutil.CONN_LISTEN
    connections = [
        (listening, "192.0.2.7", 8000, 11, f"ray::{PearVLLMServer.__name__}"),  # a replica's server, its title whole
        (listening, "192.0.2.7", 8001, 12, ReplicaMetrics.SERVER_ACTOR),  # another's, cut at the comm's length
        (listening, "192.0.2.7", 8002, 13, ReplicaMetrics.SERVER_ACTOR),  # a server actor's listener without vLLM's
        (listening, "127.0.0.1", 8003, 11, ReplicaMetrics.SERVER_ACTOR),  # local only
        (listening, "192.0.2.7", 8004, 14, "ray::AgentLoopW"),  # another actor
        (listening, "192.0.2.7", 8005, None, ReplicaMetrics.SERVER_ACTOR),  # another user's: psutil gives no pid
        (listening, "192.0.2.7", 8006, 15, None),  # its process ended since the listing
        (psutil.CONN_ESTABLISHED, "192.0.2.7", 8007, 11, ReplicaMetrics.SERVER_ACTOR),  # no listener
    ]
    names = {pid: name for _, _, _, pid, name in connections if pid is not None}

    def process(pid: int) -> SimpleNamespace:
        if names[pid] is None:
            raise psutil.NoSuchProcess(pid)
        return SimpleNamespace(name=lambda: names[pid])

    sockets = [SimpleNamespace(status=status, laddr=(ip, port), pid=pid) for status, ip, port, pid, _ in connections]
    monkeypatch.setattr(metrics_module.psutil, "net_connections", lambda kind: sockets if kind == "tcp4" else [])
    monkeypatch.setattr(metrics_module.psutil, "Process", process)
    answers = {"192.0.2.7:8000": b"vllm:num_requests_running 1", "192.0.2.7:8001": b"vllm:num_requests_running 0"}
    monkeypatch.setattr(ReplicaMetrics, "_get", staticmethod(lambda address, limit=None: answers.get(address)))

    assert ReplicaMetrics._node_addresses() == ["192.0.2.7:8000", "192.0.2.7:8001"]


def test_a_panel_reads_its_run_s_driver_log_and_writes_its_numbers_there_only_when_asked(monkeypatch, tmp_path):
    arguments = ["progress", "--target", "16", "--group", "8", "--run", str(tmp_path / "a_run")]

    monkeypatch.setattr(sys, "argv", arguments)
    live_panel = ProgressPanel.from_command_line()
    monkeypatch.setattr(sys, "argv", [*arguments, "--json"])
    recipe_panel = ProgressPanel.from_command_line()

    assert (live_panel.driver_log_path, live_panel.numbers_path) == (str(tmp_path / "a_run" / "train.log"), None)
    assert recipe_panel.numbers_path == str(tmp_path / "a_run" / "progress.json")


def test_sigterm_ends_the_panel_as_ctrl_c_does(cluster_address, tmp_path):
    log = tmp_path / "train.log"
    log.write_text("")
    command = [
        sys.executable,
        "-m",
        "pear.monitor.progress_panel",
        "--target",
        "2",
        "--group",
        "1",
        "--run",
        str(tmp_path),
    ]
    panel = subprocess.Popen(
        command,
        env={**os.environ, "RAY_ADDRESS": cluster_address},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    # its first refresh, not the first line a library writes: the panel is in its loop, where a recipe's exit finds it
    first_output = FirstLine.of(panel, FIRST_LINE_S, REFRESH_TEXT)
    panel.send_signal(signal.SIGTERM)
    output = first_output + panel.communicate(timeout=PANEL_EXIT_S)[0]

    assert panel.returncode == 0, output
    # the stack Ray's handler writes for the signal
    assert "SIGTERM received" not in output


def test_a_panel_started_in_any_directory_needs_no_repository_on_the_cluster_s_workers(
    cluster_without_the_repository, tmp_path
):
    # as a panel started by hand: the repository on its own path alone, in a directory that is not the repository's
    log = tmp_path / "train.log"
    log.write_text("")
    directory = tmp_path / "elsewhere"
    directory.mkdir()
    command = [
        sys.executable,
        "-m",
        "pear.monitor.progress_panel",
        "--target",
        "2",
        "--group",
        "1",
        "--run",
        str(tmp_path),
    ]
    panel = subprocess.Popen(
        command,
        env={**os.environ, "PYTHONPATH": str(REPO), "RAY_ADDRESS": cluster_without_the_repository},
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    # its first refresh: the replicas' discovery ran on the cluster's machine and the tracker's actor answered
    first_output = FirstLine.of(panel, FIRST_LINE_S, REFRESH_TEXT)
    panel.send_signal(signal.SIGTERM)
    output = first_output + panel.communicate(timeout=PANEL_EXIT_S)[0]

    assert panel.returncode == 0, output
    assert "Traceback" not in output, output
