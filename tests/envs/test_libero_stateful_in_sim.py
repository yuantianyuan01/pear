import os
import pickle

import numpy as np
import pytest

from pear.envs.libero.env import LiberoEnv, StatefulLiberoEnv
from pear.sim.env import StatefulEnv
from pear.sim.schemas import ServerContext

# LIBERO's simulator processes as a server starts them (setup_env), from the variables of a LIBERO run's nodes
pytestmark = pytest.mark.skipif(
    not {"LIBERO_PYTHON", "LIBERO_MESA_DIR"} <= os.environ.keys(),
    reason="needs the LIBERO simulator environment (LIBERO_PYTHON, LIBERO_MESA_DIR)",
)
# an episode of each stage-1 suite, and the protocol's actions each plays: moves of the arm, the gripper closed and
# opened, a move back; an episode the simulator ends earlier stops there
EPISODES = [
    {"suite": "libero_spatial", "task_id": 0, "trial_id": 0},
    {"suite": "libero_object", "task_id": 3, "trial_id": 7},
    {"suite": "libero_goal", "task_id": 5, "trial_id": 45},
]


def action(width: float = 0.0, **arm: float) -> dict:
    """An action of the protocol, every quantity given (JsonBlockProtocol.check_action): the arm's changes, 0 where
    unnamed, and the gripper's."""
    return {
        "arm": {quantity: arm.get(quantity, 0.0) for quantity in LiberoEnv.SCHEMA["arm"]},
        "gripper": {"width": width},
    }


ACTIONS = [
    action(z=-8.0),
    action(x=4.0, y=-3.0, yaw=0.3),
    action(width=-8.0),
    action(z=6.0),
    action(width=8.0),
    action(x=-4.0, roll=-0.2),
]


@pytest.fixture(scope="module")
def processes(tmp_path_factory):
    """A simulator process of LiberoEnv and one of StatefulLiberoEnv, as a server's, in its place."""
    context = ServerContext({"processes_per_server": 1}, tmp_path_factory.mktemp("logs"), [], print)
    [stateless], _ = LiberoEnv.setup_env(context)
    [stateful], _ = StatefulLiberoEnv.setup_env(context)
    stateless.start()
    assert stateless.wait_ready(LiberoEnv.START_TIMEOUT_S), f"see {stateless.log_path}"
    yield stateless, stateful
    stateless.close()


def answer(process, request: dict, timeout_s: float) -> dict:
    result = pickle.loads(process.call(request, timeout_s))
    assert "error" not in result, result["error"]
    return result


@pytest.mark.parametrize("env_args", EPISODES, ids=[f"{e['suite']}-{e['task_id']}-{e['trial_id']}" for e in EPISODES])
def test_a_live_episode_s_results_are_those_of_rebuilt_and_replayed_calls(processes, env_args):
    stateless, stateful = processes
    # the episode live in a process of its own, from its open to its end
    stateful.start()
    assert stateful.wait_ready(LiberoEnv.START_TIMEOUT_S), f"see {stateful.log_path}"
    live = [answer(stateful, {"op": StatefulEnv.OPEN_OP, "env_args": env_args}, StatefulLiberoEnv.OPEN_TIMEOUT_S)]
    replayed = [answer(stateless, {"env_args": env_args, "history": [], "action": None}, LiberoEnv.ROLLOUT_TIMEOUT_S)]
    history = []
    for turn_action in ACTIONS:
        if live[-1]["done"]:
            break
        step = {"op": StatefulEnv.STEP_OP, "action": turn_action}
        live.append(answer(stateful, step, StatefulLiberoEnv.STEP_TIMEOUT_S))
        request = {"env_args": env_args, "history": history, "action": turn_action}
        replayed.append(answer(stateless, request, LiberoEnv.ROLLOUT_TIMEOUT_S))
        history = history + replayed[-1]["actions"]
    stateful.close()

    for turn, (live_result, replayed_result) in enumerate(zip(live, replayed, strict=True)):
        live_images, replayed_images = live_result.pop("images"), replayed_result.pop("images")
        assert live_result == replayed_result, f"turn {turn}"
        assert (live_images is None) == (replayed_images is None), f"turn {turn}"
        for live_image, replayed_image in zip(live_images or [], replayed_images or [], strict=True):
            assert np.array_equal(np.asarray(live_image), np.asarray(replayed_image)), f"turn {turn}'s frames"
    # the actions moved the robot: the comparison is of executed native steps
    assert sum(result["executed"] for result in replayed) > 0
