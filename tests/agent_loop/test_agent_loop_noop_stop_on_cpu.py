import asyncio
import json
import types

import pytest
from omegaconf import OmegaConf

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.episode import EndReason, Episode
from pear.envs.libero.env import LiberoEnv
from verl.experimental.agent_loop.tool_agent_loop import AgentState

ZERO_ARM = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
PURE_ZERO = {"arm": ZERO_ARM, "gripper": {"width": 0.0}, "clock": {"time": 0.0}}
WAIT_ACTION = {"arm": ZERO_ARM, "gripper": {"width": 0.0}, "clock": {"time": 2.0}}
MOVE_ACTION = {"arm": {**ZERO_ARM, "z": -5.0}, "gripper": {"width": 0.0}, "clock": {"time": 0.0}}


class _StubTool:
    env_class = types.SimpleNamespace(
        __name__="StubFrankaEnv",
        SCHEMA={**LiberoEnv.SCHEMA, "clock": ("time",)},
        OUTCOMES=("reached", "done"),
    )

    def __init__(self, succeed_on_step: int | None = None) -> None:
        self.calls = 0
        self.succeed_on_step = succeed_on_step

    async def step(self, episode: Episode, action: dict):
        self.calls += 1
        done = self.succeed_on_step is not None and self.calls == self.succeed_on_step
        return (
            [{"type": "text", "text": "obs"}],
            {
                "actions": [action],
                "rewards": [float(done)],
                "done": done,
                "executed": 1,
                "outcome": "done" if done else "reached",
                "state": None if done else {},
            },
        )


def _make_loop(noop_stop: int, tool: _StubTool) -> PearAgentLoop:
    loop = object.__new__(PearAgentLoop)
    loop.config = OmegaConf.create({"run_dir": "/tmp", "noop_stop": noop_stop})
    loop.tool = tool
    loop.episode = Episode({"task": "t"})
    loop.end_reason = None
    loop.noop_stop = noop_stop
    loop._consec_noops = 0
    loop.turns = []
    loop.turn_videos = {}

    async def fake_resume(agent_data, message):
        return AgentState.GENERATING

    loop._resume_generating = fake_resume
    return loop


def _step(loop: PearAgentLoop, action: dict) -> AgentState:
    loop.turns.append({"action": None, "outcome": None, "executed": 0, "native_actions": []})
    agent_data = types.SimpleNamespace(
        metrics={},
        tool_calls=[types.SimpleNamespace(arguments=json.dumps(action))],
    )
    return asyncio.run(loop._handle_processing_tools_state(agent_data))


def test_noop_stop_terminates_after_consecutive_pure_zero_actions():
    tool = _StubTool()
    loop = _make_loop(noop_stop=3, tool=tool)

    assert _step(loop, PURE_ZERO) == AgentState.GENERATING
    assert _step(loop, PURE_ZERO) == AgentState.GENERATING
    assert _step(loop, PURE_ZERO) == AgentState.TERMINATED
    assert loop.end_reason == EndReason.NOOP
    assert not loop.episode.success


def test_wait_or_move_resets_consecutive_noop_counter():
    tool = _StubTool()
    loop = _make_loop(noop_stop=3, tool=tool)

    assert _step(loop, PURE_ZERO) == AgentState.GENERATING
    assert _step(loop, PURE_ZERO) == AgentState.GENERATING
    # intentional wait (clock.time > 0) resets the counter
    assert _step(loop, WAIT_ACTION) == AgentState.GENERATING
    assert _step(loop, PURE_ZERO) == AgentState.GENERATING
    assert _step(loop, PURE_ZERO) == AgentState.GENERATING
    # real move resets the counter
    assert _step(loop, MOVE_ACTION) == AgentState.GENERATING
    assert loop.end_reason is None


def test_env_done_takes_precedence_over_noop_stop():
    tool = _StubTool(succeed_on_step=3)
    loop = _make_loop(noop_stop=3, tool=tool)

    assert _step(loop, PURE_ZERO) == AgentState.GENERATING
    assert _step(loop, PURE_ZERO) == AgentState.GENERATING
    assert _step(loop, PURE_ZERO) == AgentState.TERMINATED
    assert loop.end_reason == EndReason.ENV and loop.episode.success


def test_noop_stop_off_never_terminates():
    tool = _StubTool()
    loop = _make_loop(noop_stop=0, tool=tool)

    for _ in range(5):
        assert _step(loop, PURE_ZERO) == AgentState.GENERATING
    assert loop.end_reason is None
