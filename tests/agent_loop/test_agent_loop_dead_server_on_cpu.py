import asyncio
import os
import re
import types

import pytest
import ray
from ray.exceptions import ActorDiedError
from vllm.v1.engine.exceptions import EngineDeadError

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.monitor.progress_tracker import ProgressTracker
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop

RESPONSE_LENGTH = 1_000  # the episode's token budget
FAULT = (
    "the rollout reported a fault that ends the run: a rollout server is dead, which fails every session sent to it: "
)


@ray.remote(num_cpus=0)
class StandInServer:
    """A replica's server as a turn's generation reaches it: its generate raises ``error_class()``, or ends the
    server's process (``error_class`` None), as a crash does."""

    def __init__(self, error_class: type[Exception] | None) -> None:
        self.error_class = error_class

    async def generate(self) -> None:
        if self.error_class is None:
            os._exit(1)
        raise self.error_class()


class TurnHarness:
    """One generating turn of a PearAgentLoop of the run in ``run_dir``, whose generation awaits ``server``'s generate,
    as verl's client awaits a replica's server."""

    def __init__(self, monkeypatch, run_dir: str, server: ray.actor.ActorHandle) -> None:
        async def generation(loop, agent_data, sampling_params, ignore_termination=False):
            await server.generate.remote()

        monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", generation)
        self.loop = object.__new__(PearAgentLoop)
        self.loop.config = types.SimpleNamespace(run_dir=run_dir)
        self.loop.response_budget, self.loop.think_cap = RESPONSE_LENGTH, None  # no cap on a turn's thinking
        self.loop.loop_stop = False
        self.agent_data = types.SimpleNamespace(messages=[], response_mask=[])

    def run(self) -> None:
        asyncio.run(self.loop._handle_generating_state(self.agent_data, {}))


@pytest.fixture(scope="module")
def ray_cluster(local_ray_cluster):
    with local_ray_cluster(num_cpus=1):
        yield


@pytest.fixture
def tracker(ray_cluster, tmp_path):
    """The progress tracker of the launch in tmp_path, which raises the fault an agent loop of the run reports."""
    tracker = ProgressTracker.claim(str(tmp_path), 1, [])
    yield tracker
    ray.kill(tracker)


def test_a_turn_on_a_replica_whose_engine_died_ends_the_run_naming_the_server_and_its_error(
    monkeypatch, tmp_path, tracker
):
    # vLLM's engine died under its server (a CUDA error of the replica's GPU): the server lives on, its generate raising
    # at once for every session the load balancer sends it
    harness = TurnHarness(monkeypatch, str(tmp_path), StandInServer.remote(EngineDeadError))

    with pytest.raises(EngineDeadError):  # the episode fails, and its group with it
        harness.run()

    # the trainer's next sample or wait for a batch ends the run: the server's title, pid, ip and actor id without
    # Ray's color codes, then the server's error, without its traceback
    with pytest.raises(RuntimeError) as fault:
        ProgressTracker.raise_on_fault(tracker)
    assert re.fullmatch(
        re.escape(FAULT)
        + r"ray::StandInServer\.generate\(\) \(pid=\d+, ip=[\d.]+, actor_id=\w+, repr=<[^>]+>\) "
        + re.escape(f"vllm.v1.engine.exceptions.EngineDeadError: {EngineDeadError()}"),
        str(fault.value),
    )


def test_a_turn_on_a_replica_whose_server_died_ends_the_run_naming_the_server_and_how_it_died(
    monkeypatch, tmp_path, tracker
):
    harness = TurnHarness(monkeypatch, str(tmp_path), StandInServer.remote(None))

    with pytest.raises(ActorDiedError):
        harness.run()

    with pytest.raises(RuntimeError) as fault:
        ProgressTracker.raise_on_fault(tracker)
    assert str(fault.value).startswith(
        FAULT + "The actor died unexpectedly before finishing this task. class_name: StandInServer actor_id: "
    )
    assert "The actor is dead because its worker process has died." in str(fault.value)


def test_any_other_error_of_a_turn_s_generation_fails_its_episode_alone(monkeypatch, tmp_path, tracker):
    # an error of the request, not of the replica (a prompt longer than the model's context): the run goes on
    harness = TurnHarness(monkeypatch, str(tmp_path), StandInServer.remote(ValueError))

    with pytest.raises(ValueError):
        harness.run()

    ProgressTracker.raise_on_fault(tracker)  # no fault
