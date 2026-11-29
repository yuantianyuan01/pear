from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from pear.envs.robouniverse.env import RoboUniverseFrankaEnv
from pear.envs.robouniverse.panda import Panda
from pear.sim.env import EpisodeLost

CASE, CATEGORY = "000095_rotate_twist", "rotate_twist"
READY = [0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4, 0.04, 0.04]
IDENTITY = np.eye(4).tolist()
# the base turned 90 degrees about the world's z (USD's row vectors: its x along the world's +y, its y along -x)
TURNED = [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.4, -0.3, 0.8, 1.0]]
NOTE = "Push the bottle at least 10 cm toward {+x}, then let go above it, the hand moved toward {-z}."
INSTRUCTION = "Turn the top of the tall tan bottle."
STILL = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}

# A task's backend as the env drives it: a kinematic Franka whose joints go to their targets, its Kit a child process
# (a sleep) that a crash takes down, and the render gate's base pose written at its reset's frames.
BACKEND = """
import json, os, subprocess, time
from pathlib import Path
import numpy as np

CONFIG = json.loads((Path(__file__).parent / "fake.json").read_text())
CREATED = []


class Backend:
    def __init__(self, workspace, runtime_root, device):
        if CONFIG["fail"] == "create":
            raise TimeoutError("Simulator initialization exceeded 180 seconds")
        self.workspace, self.runtime_root, self.device = workspace, runtime_root, device
        self.kit = subprocess.Popen(["sleep", "600"])
        self.q, self.index, self.trajectory = np.array(CONFIG["home"]), 0, []
        CREATED.append(self)

    def reset(self, *, seed=0):
        if CONFIG["fail"] == "reset":
            raise RuntimeError("external camera is blank")
        if CONFIG["base"] is not None:
            record = {"prims": [{"path": "/World/Franka/panda_link0", "matrix": CONFIG["base"]}]}
            Path(os.environ["RU_RENDER_GATE"]).with_name("base_pose.json").write_text(json.dumps(record))
        self.q, self.index = np.array(CONFIG["home"]), 0
        self.seed, self.trajectory = seed, [self.q.tolist()]
        return self.observe()

    def observe(self):
        frame = np.full((6, 8, 4), 9, np.uint8)
        return {"step_index": self.index, "proprio": {"joint_position": self.q.copy()},
                "rgb": {"external": frame, "wrist": frame[:, :, :3] + 1, "contact": frame}}

    def step(self, action):
        if CONFIG["fail"] == "crash":
            self.kit.kill()
            self.kit.wait()
            raise RuntimeError("Simulator exited with -9")
        if CONFIG["fail"] == "error":
            raise ValueError("Backend returned invalid measured proprioception")
        self.q, self.index = np.asarray(action, dtype=float).copy(), self.index + 1
        self.trajectory.append(self.q.tolist())
        return self.observe()

    def export_evidence(self, destination):
        destination.mkdir(parents=True)
        (destination / "trajectory.json").write_text(json.dumps(self.trajectory))
        return {"files": ["trajectory.json"]}

    def close(self):
        time.sleep(CONFIG["close_s"])  # a Kit's shutdown
        self.kit.kill()
        self.kit.wait()
        self.closed = True


def create_backend(*, workspace, runtime_root, device):
    return Backend(workspace, runtime_root, device)
"""
# The task's evaluator: success once the fingers ended closed (unless fake.json names its verdict).
EVALUATOR = """
import json
from pathlib import Path

CONFIG = json.loads((Path(__file__).parent / "fake.json").read_text())


def evaluate(*, run_dir):
    final = json.loads((Path(run_dir) / "trajectory.json").read_text())[-1]
    verdict = CONFIG["verdict"] or ("success" if final[7] + final[8] < 0.01 else "failure")
    details = CONFIG.get("details")
    if details is None:
        details = {"opening": final[7] + final[8], "steps": float("nan")}
    return {"verdict": verdict, "details": details}
"""
# Harbor's plain tests/grade.py (md5 26a6c234), and a task's revised one that regrades a failure as a success
GRADE = """
import json
from pathlib import Path


def grade(source=Path('/data/rollout'), output=Path('/logs/verifier')):
    output.mkdir(parents=True, exist_ok=True)
    if (source / 'infra_error.json').exists():
        raise RuntimeError('Simulator infrastructure failure; no task reward')
    result = json.loads((source / 'result.json').read_text())
    if result.get('verdict') not in ('success', 'failure', 'inconclusive'):
        raise ValueError('Invalid trusted verdict')
    expected = int(result['verdict'] == 'success')
    if type(result.get('reward')) is not int or result['reward'] != expected:
        raise ValueError('Reward contradicts trusted verdict')
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\\n')
    (output / 'reward.txt').write_text(str(expected) + '\\n')
    return result
"""
REVISING_GRADE = """
import json
from pathlib import Path


def grade(source, output):
    output.mkdir(parents=True, exist_ok=True)
    result = json.loads((source / 'result.json').read_text())
    assert (source / 'evidence' / 'trajectory.json').is_file() and result['reason'] in ('agent_finish', 'step_budget')
    result = {**result, 'reward': 1, 'verdict': 'success'}
    (output / 'reward.txt').write_text('1\\n')
    return result
"""


class Suite:
    """RoboUniverse's data root (its catalog, a task archive, the asset cache, the policy notes, the Kit seed) and a
    simulator process's directory and variables, the task's archive made by ``task``."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        self.root = tmp_path / "robouniverse"
        self.process_dir = tmp_path / "local" / "host-g3-p0"
        self.process_dir.mkdir(parents=True)
        self.asset = b"a Franka USD"
        self.sha256 = hashlib.sha256(self.asset).hexdigest()
        (self.root / "asset_cache").mkdir(parents=True)
        (self.root / "asset_cache" / self.sha256).write_bytes(self.asset)
        (self.root / "b1" / "notes_v3").mkdir(parents=True)
        (self.root / "b1" / "notes_v3" / f"{CASE}.json").write_text(json.dumps({"case": CASE, "note": NOTE}))
        (self.root / "tools" / "kit_seed" / "cache" / "Kit").mkdir(parents=True)
        (self.root / "tools" / "kit_seed" / "cache" / "Kit" / "shaders.bin").write_text("warm")
        (self.root / "dataset").mkdir()
        (self.root / "dataset" / "catalog.csv").write_text(
            "case,robot,archive,sha256,bytes\n"
            "agx8000__ep_0001,agilex,tasks/agilex/agx8000__ep_00/agx8000__ep_0001.zip,0,0\n"
            f"{CASE},franka,tasks/franka/000/{CASE}.zip,0,0\n"
        )
        variables = {
            "ROBOUNIVERSE_ROOT": str(self.root),
            "ROBOUNIVERSE_PROCESS_DIR": str(self.process_dir),
            "ROBOUNIVERSE_GPU": "3",
            "ROBOUNIVERSE_KIT_SEED": str(self.root / "tools" / "kit_seed" / "cache"),
            "OMNI_KIT_USER_CACHE": str(self.process_dir / "kit_cache"),
            "RU_RENDER_GATE": str(self.process_dir / "render_gate"),
            "PYTHONPATH": "/gate",
        }
        for name, value in variables.items():
            monkeypatch.setenv(name, value)
        # what the open sets for the task's children, restored after the test
        for name in ("EMBODY_REPO_ROOT", "EMBODY_TASK_WORKSPACE"):
            monkeypatch.delenv(name, raising=False)

    def task(self, max_steps=3000, base=IDENTITY, fail=None, verdict=None, grade=GRADE, close_s=0.0, details=None) -> None:
        """Writes the case's archive: its backend fails as ``fail`` says (create, reset, crash, error, or None) and
        takes ``close_s`` to close."""
        workspace = "environment/sim/workspace/"
        spec = {
            "task_id": CASE,
            "instruction_path": "task_instruction.md",
            "backend_entrypoint": "env_backend:create_backend",
            "evaluator_entrypoint": "evaluator_adapter:evaluate",
            "timing": {"physics_dt_s": 1 / 240, "control_dt_s": 0.05},
            "action": {
                "names": list(Panda.JOINTS),
                "lower": [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973, 0.0, 0.0],
                "upper": [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973, 0.04, 0.04],
            },
            "observation": {"joint_names": list(Panda.JOINTS)},
        }
        files = {
            "release.json": json.dumps({"case": CASE, "robot": "franka"}),
            "upstream.json": json.dumps(
                {"environment/sim/runtime/models/franka.usd": ["https://omniverse/franka.usd", self.sha256]}
            ),
            "instruction.md": INSTRUCTION + "\n\n## Operating this environment\n\nroboenv describe\n",
            "tests/grade.py": grade,
            "environment/sim/instance.json": json.dumps({"max_steps": max_steps, "seed": 0}),
            "environment/sim/bridge/embody_data/__init__.py": "",
            workspace + "env_spec.json": json.dumps(spec),
            workspace + "task_instruction.md": INSTRUCTION + "\n",
            workspace + "env_backend.py": BACKEND,
            workspace + "evaluator_adapter.py": EVALUATOR,
            workspace + "fake.json": json.dumps(
                {"fail": fail, "verdict": verdict, "base": base, "home": READY, "close_s": close_s, "details": details}
            ),
        }
        archive = self.root / "dataset" / "tasks" / "franka" / "000" / f"{CASE}.zip"
        archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive, "w") as task_zip:
            for name, text in files.items():
                task_zip.writestr(name, text)


@pytest.fixture
def suite(tmp_path, monkeypatch):
    """The suite, and this process as a simulator process would be after the episode: its path, working directory
    and modules as before the open (a test's open imports a task's modules, which the next test's open imports anew),
    and the task's Kit children ended."""
    path, cwd, modules = list(sys.path), os.getcwd(), set(sys.modules)
    yield Suite(tmp_path, monkeypatch)
    if "env_backend" in sys.modules:
        for backend in sys.modules["env_backend"].CREATED:
            backend.kit.kill()
            backend.kit.wait()
    sys.path[:] = path
    os.chdir(cwd)
    for name in set(sys.modules) - modules:
        del sys.modules[name]
    importlib.invalidate_caches()


def env() -> RoboUniverseFrankaEnv:
    return RoboUniverseFrankaEnv(category=CATEGORY, case=CASE)


def action(width=0.0, time=0.0, finish=0.0, **arm) -> dict:
    return {
        "arm": {**STILL, **arm},
        "gripper": {"width": width},
        "clock": {"time": time},
        "episode": {"finish": finish},
    }


def test_an_episode_opens_the_task_from_its_archive_on_its_own_backend(suite):
    suite.task()
    episode = env()

    result = episode.open()

    backend = sys.modules["env_backend"].CREATED[0]
    workspace = suite.process_dir / "work" / "pkg" / "environment" / "sim" / "workspace"
    # the task's workspace and bridge first on the path, its working directory the workspace, on the process's GPU
    assert sys.path[:2] == [str(workspace), str(workspace.parent / "bridge")] and Path.cwd() == workspace
    assert (backend.workspace, backend.device, backend.seed) == (workspace, 3, 0)
    assert backend.runtime_root == workspace.parent / "runtime"
    assert (backend.runtime_root / "models" / "franka.usd").read_bytes() == suite.asset  # from the asset cache
    # a child the task starts finds the bridge and the workspace
    assert os.environ["PYTHONPATH"] == f"/gate:{workspace.parent / 'bridge'}"
    assert os.environ["EMBODY_TASK_WORKSPACE"] == str(workspace)
    # Kit's portable root: a copy of the warm seed
    assert (suite.process_dir / "kit_cache" / "Kit" / "shaders.bin").read_text() == "warm"
    # the task's instruction (not Harbor's instruction.md), then its policy note in the robot's words
    assert result["instruction"] == (
        f"{INSTRUCTION}\n\n{RoboUniverseFrankaEnv.NOTE_HEADING}\nPush the bottle at least 10 cm toward the far side, "
        "away from the robot (+x), then let go above it, the hand moved toward down (-z)."
    )
    assert [image.size for image in result["images"]] == [(8, 6), (8, 6)]  # external, wrist: RGB, no alpha
    assert [image.mode for image in result["images"]] == ["RGB", "RGB"]
    assert result["state"]["arm"] == {"x": 30.7, "y": 0.0, "z": 48.7, "roll": 3.14, "pitch": 0.0, "yaw": 0.0}
    assert result["state"]["gripper"] == {"width": 8.0} and result["state"]["episode"] == {"finish": 0.0}
    assert result["state"]["clock"] == {"time": 0.0}
    assert result["time_limit"] == pytest.approx(150.0)  # 3000 control steps at 20 Hz
    assert result["outcome"] is None and result["actions"] == [] and result["rewards"] == [] and not result["done"]
    assert (result["case"], result["verdict"], result["end_reason"]) == (CASE, None, None)


def test_an_action_moves_the_robot_and_its_result_reads_its_new_state(suite):
    suite.task()
    episode = env()
    episode.open()

    result = episode.step(action(z=-5.0, time=0.5))

    assert result["outcome"] == "reached" and not result["done"] and result["rewards"] == [0.0]
    assert result["state"]["arm"]["z"] == pytest.approx(43.7, abs=0.5)
    assert result["state"]["clock"]["time"] >= 0.5
    assert len(result["images"]) == 2 and result["verdict"] is None


def test_a_finish_grades_the_episode_once_as_harbor_does_and_its_reward_is_the_grade_s(suite):
    suite.task()
    episode = env()
    episode.open()
    episode.step(action(width=-8.0))

    result = episode.step(action(finish=1.0, x=30.0))  # with a finish the rest of the action is not carried out

    assert result["done"] and result["outcome"] == "done" and result["rewards"] == [1.0]
    assert (result["verdict"], result["end_reason"]) == ("success", "finish")
    assert result["images"] is None and result["state"] is None
    run = suite.process_dir / "work" / "run"
    session = json.loads((run / "result.json").read_text())  # as Harbor's Session writes it
    assert session["reward"] == 1 and session["verdict"] == "success" and session["reason"] == "agent_finish"
    assert session["steps"] == len(json.loads((run / "evidence" / "trajectory.json").read_text())) - 1
    assert (run / "verifier" / "reward.txt").read_text() == "1\n"
    assert sys.modules["env_backend"].CREATED[0].q[0] == pytest.approx(0.0)  # no move before the end

    episode.close()
    assert sys.modules["env_backend"].CREATED[0].closed  # its Kit shut down
    assert not (suite.process_dir / "work").exists()  # the task and its evidence


def test_a_backend_s_close_that_hangs_ends_the_process_and_the_task_is_removed_still(suite, monkeypatch):
    suite.task(close_s=1.0)
    episode = env()
    episode.open()
    ends = []
    monkeypatch.setattr(RoboUniverseFrankaEnv, "BACKEND_CLOSE_TIMEOUT_S", 0.1)
    monkeypatch.setattr(RoboUniverseFrankaEnv, "_end_process", classmethod(lambda cls, status: ends.append(status)))

    episode.close()

    assert ends == [1] and not (suite.process_dir / "work").exists()


@pytest.mark.parametrize("verdict", ["failure", "inconclusive"])
def test_any_verdict_but_success_is_reward_0(suite, verdict):
    suite.task(verdict=verdict)
    episode = env()
    episode.open()

    result = episode.step(action(finish=1.0))

    assert result["done"] and result["rewards"] == [0.0] and result["verdict"] == verdict


def test_a_task_s_own_grade_may_revise_the_evaluator_s_verdict(suite):
    suite.task(verdict="failure", grade=REVISING_GRADE)
    episode = env()
    episode.open()

    result = episode.step(action(finish=1.0))

    assert result["rewards"] == [1.0] and result["verdict"] == "success"


def test_the_episode_ends_and_is_graded_when_its_control_steps_are_used_up(suite):
    suite.task(max_steps=12)
    episode = env()
    episode.open()

    result = episode.step(action(x=20.0))

    assert result["done"] and result["outcome"] == "done" and result["end_reason"] == "step_budget"
    assert result["rewards"] == [0.0] and result["verdict"] == "failure"  # the fingers open
    session = json.loads((suite.process_dir / "work" / "run" / "result.json").read_text())
    assert session["steps"] == 12 and session["reason"] == "step_budget"


def test_a_backend_that_fails_to_start_or_reset_loses_the_episode(suite):
    for fail in ("create", "reset"):
        suite.task(fail=fail)
        with pytest.raises(EpisodeLost, match="did not start"):
            env().open()
        sys.modules.pop("env_backend")  # the next open's task


def test_a_backend_whose_kit_child_ended_in_a_step_loses_the_episode(suite):
    suite.task(fail="crash")
    episode = env()
    episode.open()

    with pytest.raises(EpisodeLost, match="ended"):
        episode.step(action(z=-1.0))


def test_a_backend_error_with_its_processes_alive_is_a_bug_and_propagates(suite):
    suite.task(fail="error")
    episode = env()
    episode.open()

    with pytest.raises(ValueError, match="invalid measured proprioception"):
        episode.step(action(z=-1.0))


def test_an_open_clears_what_an_earlier_start_of_its_process_left(suite):
    suite.task(base=None)  # a task that never renders: no base pose of its own
    (suite.process_dir / "work" / "stale").mkdir(parents=True)
    (suite.process_dir / "kit_cache").mkdir()
    (suite.process_dir / "kit_cache" / "crashed.lock").write_text("")
    (suite.process_dir / "base_pose.json").write_text(json.dumps({"prims": [{"path": "/x", "matrix": IDENTITY}]}))

    with pytest.raises(FileNotFoundError, match="base_pose.json"):
        env().open()

    assert not (suite.process_dir / "work" / "stale").exists()
    assert not (suite.process_dir / "kit_cache" / "crashed.lock").exists()


def test_the_gate_s_error_reading_the_base_pose_fails_the_open(suite):
    suite.task(base=None)
    episode = env()
    original = RoboUniverseFrankaEnv._entrypoint

    def entrypoint(name):  # the gate wrote its error at the reset's frames
        function = original(name)
        if name.startswith("env_backend"):
            record = {"error": "Traceback: no stage"}
            (suite.process_dir / "base_pose.json").write_text(json.dumps(record))
        return function

    episode._entrypoint = entrypoint
    with pytest.raises(RuntimeError, match="no stage"):
        episode.open()


def test_a_turned_base_puts_the_note_s_directions_in_the_robot_s_words(suite):
    suite.task(base=TURNED)

    instruction = env().open()["instruction"]

    # the world's +x is the robot's right when the robot faces the world's +y
    assert "10 cm toward the robot's right (-y)," in instruction and "toward down (-z)." in instruction


@pytest.mark.parametrize(
    ("yaw_deg", "token", "words"),
    [
        (0, "{-x}", "the robot (-x)"),
        (0, "{+y}", "the robot's left (+y)"),
        (180, "{+x}", "the robot (-x)"),
        (-90, "{+x}", "the robot's left (+y)"),
        (30, "{+x}", "the far side, away from the robot (+x), turned 30 degrees toward the robot's right (-y)"),
        (30, "{+z}", "up (+z)"),
    ],
)
def test_a_world_direction_reads_as_the_robot_s_axis_nearest_it(yaw_deg, token, words):
    yaw = math.radians(yaw_deg)
    base = [[math.cos(yaw), math.sin(yaw), 0, 0], [-math.sin(yaw), math.cos(yaw), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

    assert RoboUniverseFrankaEnv.robot_note(f"toward {token}.", base) == f"toward {words}."


def test_a_tilted_base_is_refused():
    tilt = math.radians(10)
    base = [[math.cos(tilt), 0, -math.sin(tilt), 0], [0, 1, 0, 0], [math.sin(tilt), 0, math.cos(tilt), 0], [0, 0, 0, 1]]

    with pytest.raises(ValueError, match="tilts its z off the vertical"):
        RoboUniverseFrankaEnv.robot_note("toward {+x}", base)


def test_a_case_s_name_is_its_category_and_one_of_another_category_is_refused():
    assert RoboUniverseFrankaEnv.task_name({"category": CATEGORY, "case": CASE}) == "rotate_twist"
    with pytest.raises(ValueError, match="no task of the category"):
        RoboUniverseFrankaEnv(category="pick_place", case=CASE)


def test_a_process_reuses_a_warm_case_and_scales_sessions_by_its_tool_config():
    config = {
        "server_n": 4,
        "processes_per_gpu": 16,
        "opens_per_server": 1,
        "episodes_per_process": 4,
        "processes_per_case": 2,
    }

    assert RoboUniverseFrankaEnv.process_affinity_key({"category": CATEGORY, "case": CASE}) == CASE
    assert RoboUniverseFrankaEnv.episodes_per_process(config) == 4
    assert RoboUniverseFrankaEnv.max_processes_per_key(config) == 2
    assert RoboUniverseFrankaEnv.max_concurrent_open_n(config) == 1
    assert RoboUniverseFrankaEnv.session_cap(config) == 256


def test_close_episode_and_open_reuses_the_warm_backend_without_rebuilding(suite):
    suite.task()
    episode = env()
    r1 = episode.open()
    episode.step(action(width=-8.0))
    f1 = episode.step(action(finish=1.0))
    assert f1["rewards"] == [1.0] and (suite.process_dir / "work" / "run").exists()
    backend = sys.modules["env_backend"].CREATED[0]

    episode.close_episode()
    assert not (suite.process_dir / "work" / "run").exists()
    assert episode.backend is backend and not getattr(backend, "closed", False)

    # Second episode on the exact same warm backend: resets cleanly without creating a second Backend
    r2 = episode.open()
    assert len(sys.modules["env_backend"].CREATED) == 1
    assert r2["state"] == r1["state"]
    f2 = episode.step(action(finish=1.0))  # fingers are open after reset -> failure
    assert f2["done"] and f2["rewards"] == [0.0]

    episode.close()
    assert backend.closed and not (suite.process_dir / "work").exists()


def test_the_prompt_names_the_episode_s_time_limit_and_the_controller_s_numbers():
    prompt = RoboUniverseFrankaEnv.environment_prompt({"time_limit": 150.0})

    assert "a time limit of 150 seconds" in prompt and "at most 30 seconds" in prompt
    assert "up to 15 cm and 0.6 rad per second" in prompt and "moves last at most 8 seconds" in prompt
    assert "{" not in prompt.replace('{"', "").replace("{action", "")  # no placeholder left
    for part, quantities in RoboUniverseFrankaEnv.SCHEMA.items():  # the example names every quantity
        assert all(f'"{quantity}"' in prompt for quantity in quantities) and f'"{part}"' in prompt


def test_a_finish_logs_failed_conditions_and_reasons_capped_in_grade_reasons(suite):
    long_reason = "x" * (RoboUniverseFrankaEnv.GRADE_REASON_CHARS + 25)
    details = {
        "conditions": {"ok_cond": True, "missed_a": False, "zero_not_false": 0, "missed_b": False},
        "reasons": [long_reason] + [f"r{i}" for i in range(10)],
    }
    suite.task(verdict="failure", details=details)
    episode = env()
    opened = episode.open()
    assert opened["grade_reasons"] is None

    result = episode.step(action(finish=1.0))

    reasons = result["grade_reasons"]
    assert len(reasons) == RoboUniverseFrankaEnv.GRADE_REASON_N
    assert reasons[:2] == ["missed_a", "missed_b"]
    assert reasons[2] == "x" * RoboUniverseFrankaEnv.GRADE_REASON_CHARS
    assert reasons[3:] == ["r0", "r1", "r2", "r3", "r4"]


def test_closing_an_env_that_never_opened_does_nothing():
    env().close()
