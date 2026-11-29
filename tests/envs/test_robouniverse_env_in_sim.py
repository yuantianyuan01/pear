import os
import pickle

import pytest

from pear.envs.robouniverse.env import RoboUniverseFrankaEnv
from pear.sim.env import StatefulEnv
from pear.sim.schemas import ServerContext

# a simulator process as a robouniverse server starts it (RoboUniverseFrankaEnv.setup_env), from the variables of a
# robouniverse machine (scripts/start_ray_node.sh robouniverse), on its first GPU
pytestmark = pytest.mark.skipif(
    not {"ROBOUNIVERSE_PYTHON", "ROBOUNIVERSE_ROOT"} <= os.environ.keys(),
    reason="needs RoboUniverse's simulator environment and data (ROBOUNIVERSE_PYTHON, ROBOUNIVERSE_ROOT)",
)
ENV_ARGS = {"category": "push_topple", "case": "000055_push_topple"}  # a rigid task of the validation pool
HOLD = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
ACTIONS = [
    {"arm": {**HOLD, "z": 3.0}, "gripper": {"width": 0.0}, "clock": {"time": 0.0}, "episode": {"finish": 0.0}},
    {"arm": HOLD, "gripper": {"width": -4.0}, "clock": {"time": 0.5}, "episode": {"finish": 0.0}},
]
FINISH = {"arm": HOLD, "gripper": {"width": 0.0}, "clock": {"time": 0.0}, "episode": {"finish": 1.0}}


@pytest.fixture(scope="module")
def replies(tmp_path_factory, monkeypatch_module):
    """The open's, each action's and the finish's replies of one episode in one simulator process."""
    if "ROBOUNIVERSE_LOCAL_DIR" not in os.environ:
        monkeypatch_module.setenv("ROBOUNIVERSE_LOCAL_DIR", str(tmp_path_factory.mktemp("local")))
    context = ServerContext({"processes_per_gpu": 1}, tmp_path_factory.mktemp("logs"), [0], print)
    [process], _ = RoboUniverseFrankaEnv.setup_env(context)
    process.start()
    assert process.wait_ready(RoboUniverseFrankaEnv.START_TIMEOUT_S), f"ended in its start; see {process.log_path}"

    requests = [
        ({"op": StatefulEnv.OPEN_OP, "env_args": ENV_ARGS}, RoboUniverseFrankaEnv.OPEN_TIMEOUT_S),
        *(({"op": StatefulEnv.STEP_OP, "action": action}, RoboUniverseFrankaEnv.STEP_TIMEOUT_S) for action in ACTIONS),
        ({"op": StatefulEnv.STEP_OP, "action": FINISH}, RoboUniverseFrankaEnv.STEP_TIMEOUT_S),
    ]
    replies = []
    for request, timeout in requests:
        replies.append(pickle.loads(process.call(request, timeout)))
        assert "error" not in replies[-1], f"{replies[-1]['error']}; see {process.log_path}"
    process.close()
    process.wait_or_kill(RoboUniverseFrankaEnv.CLOSE_TIMEOUT_S)
    assert process.poll() == 0, f"see {process.log_path}"

    return replies


@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as patch:
        yield patch


def test_the_open_gives_both_cameras_the_state_and_the_instruction_with_its_note(replies):
    opened = replies[0]

    assert len(opened["images"]) == 2 and all(image.mode == "RGB" for image in opened["images"])
    assert set(opened["state"]) == set(RoboUniverseFrankaEnv.SCHEMA)
    assert RoboUniverseFrankaEnv.NOTE_HEADING in opened["instruction"] and "{" not in opened["instruction"]
    assert opened["time_limit"] == pytest.approx(100.0)  # 2000 control steps at 20 Hz


def test_each_action_ends_by_one_of_the_controller_s_outcomes_and_the_finish_grades_the_episode(replies):
    *steps, finished = replies[1:]

    assert all(step["outcome"] in RoboUniverseFrankaEnv.OUTCOMES and not step["done"] for step in steps)
    assert steps[0]["state"]["arm"]["z"] == pytest.approx(replies[0]["state"]["arm"]["z"] + 3.0, abs=0.5)
    assert finished["done"] and finished["end_reason"] == "finish"
    assert finished["verdict"] in ("failure", "inconclusive") and finished["rewards"] == [0.0]  # nothing was pushed
