from __future__ import annotations

import io
import itertools
import json
import os
import shutil
import socket
import subprocess
import sys
import types
from pathlib import Path

import av
import numpy as np
import pytest
import torch

from pear.agent_loop.dataset import EpisodeDataset
from pear.envs.galaxea_dojo import env as galaxea_dojo_env
from pear.envs.galaxea_dojo.env import GalaxeaDojoArxEnv, GalaxeaDojoFrankaEnv
from pear.sim.env import EpisodeLost, InvalidStart

FLAGS = ("success", "failure", "bad_physics", "timeout")


class Tensor:
    """A tensor of one world as galaxea_dojo returns it: indexed by world, read through ``cpu().numpy()``."""

    def __init__(self, array) -> None:
        self.array = np.asarray(array)

    def __getitem__(self, index):
        value = self.array[index]
        return Tensor(value) if isinstance(value, np.ndarray) else value

    def cpu(self) -> Tensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.array


def info(**flags) -> dict:
    """galaxea_dojo's info of one world with the flags ``flags`` sets (the others unset), and its other keys: a
    list (the instructions) as it is, a value as a tensor of one world."""
    return {flag: Tensor([bool(flags.pop(flag, False))]) for flag in FLAGS} | {
        name: value if isinstance(value, list) else Tensor([value]) for name, value in flags.items()
    }


class GymEnv:
    """galaxea_dojo's env of one world as GalaxeaDojoEnv drives it, its observation holding ``camera_keys``' frames."""

    def __init__(self, robot_type: str, camera_keys: list[str], reset_info: dict) -> None:
        self.camera_keys, self.reset_info = camera_keys, reset_info
        # its task's extras as its _get_dones leaves them (a control step's own; the world's reset sets some anew)
        self.unwrapped = types.SimpleNamespace(max_episode_length=450, extras={}, _get_dones=lambda: (None, None))
        self.calls: list[str] = []

    def reset(self, seed):
        self.calls.append(f"reset {seed}")
        frames = {key: Tensor(np.full((1, 36, 64, 3), 7, np.uint8)) for key in self.camera_keys}

        return {"policy": {"proprio": Tensor(np.zeros((1, 25))), **frames}}, self.reset_info

    def close(self):
        self.calls.append("close")


class Controller:
    """MotionController as GalaxeaDojoEnv calls it: each move ends with ``outcome`` and the info ``info``."""

    outcome, info, made_with, next_extras = "reached", None, None, {}
    # per control step of a move, the brightness of its frames: the main camera's, the wrist camera's its inverse
    step_levels: list[int] = []

    dt, MAX_WAIT_S = 1 / 15, 30.0

    def __init__(self, env, robot) -> None:
        Controller.made_with = (env, robot)
        self.observation = self.info = None
        self.reading_n = 0

    def move(self, action):
        if Controller.info is not None:
            self.info = Controller.info
        for level in Controller.step_levels:  # the control steps' observations, as MotionController hands them on
            frames = {"rgb": level, "wrist_rgb": 255 - level}
            self.on_step(
                {"policy": {key: torch.full((1, 36, 64, 3), value, dtype=torch.uint8) for key, value in frames.items()}}
            )
        if Controller.outcome == "done":  # the env's control step that ended it: its _get_dones, then the world's reset
            unwrapped = Controller.made_with[0].unwrapped
            unwrapped._get_dones()
            unwrapped.extras = Controller.next_extras
        return Controller.outcome

    def quantities(self):
        self.reading_n += 1
        robot = Controller.made_with[1]
        return {part: dict.fromkeys(quantities, self.reading_n + 0.04) for part, quantities in robot.SCHEMA.items()}


@pytest.fixture
def galaxea_dojo(monkeypatch, tmp_path):
    """galaxea_dojo and gymnasium as GalaxeaDojoEnv imports them: ``galaxea_dojo.configuration`` is the task's config,
    ``galaxea_dojo.env`` the env its make returns, ``galaxea_dojo.made`` the make's arguments and
    ``galaxea_dojo.configured`` its make_config's."""
    state = types.SimpleNamespace(
        configuration=types.SimpleNamespace(
            robot_type="franka_robotiq", action_modes=("vel_eef", "abs_eef", "vel_joint")
        ),
        env=GymEnv("franka_robotiq", ["rgb", "wrist_rgb"], info()),
        made=None,
        configured=None,
        root=tmp_path,
    )

    def make(task, **options):
        state.made = (task, options)
        (state.root / options["run_dir"]).mkdir(parents=True)  # galaxea_dojo's run record
        return state.env

    package = tmp_path / "galaxea_dojo"
    package.mkdir()
    galaxea_dojo = types.ModuleType("galaxea_dojo")
    galaxea_dojo.__file__ = str(package / "__init__.py")

    def make_config(task, num_envs, **overrides):
        state.configured = (task, num_envs, overrides)
        return state.configuration

    galaxea_dojo.make_config = make_config
    gymnasium = types.ModuleType("gymnasium")
    gymnasium.make = make
    monkeypatch.setitem(sys.modules, "galaxea_dojo", galaxea_dojo)
    monkeypatch.setitem(sys.modules, "gymnasium", gymnasium)
    monkeypatch.setattr(galaxea_dojo_env, "MotionController", Controller)
    monkeypatch.setattr(Controller, "outcome", "reached")
    monkeypatch.setattr(Controller, "info", None)
    monkeypatch.setattr(Controller, "next_extras", {})
    monkeypatch.setattr(Controller, "step_levels", [])
    monkeypatch.setenv("GALAXEA_DOJO_RENDERER", "warp")  # the server's renderer, as its processes get it

    return state


FRANKA_ARGS = {"task": "Manipulate-v0", "reset_point": "initial", "seed": 3, "mode": "move"}
# the ARX's tasks are on galaxea_dojo's dev-pear-yty, with the action modes' names before 4b82a12
ARX_ACTION_MODES = ("eef", "eef_pose", "joint")
FRANKA_ACTION = {"arm": {"z": -1.0}, "gripper": {"width": 0.0}, "clock": {"time": 0.0}}


def test_an_episode_runs_on_galaxea_dojo_s_env_of_its_task(galaxea_dojo):
    galaxea_dojo.env.unwrapped.instructions = ["put the bottle on the shelf"]
    env = GalaxeaDojoFrankaEnv(**FRANKA_ARGS)

    open_result = env.open()
    run_dir = env.run_dir
    step_result = env.step(FRANKA_ACTION)
    env.close()

    task, options = galaxea_dojo.made
    assert task == "Manipulate-v0" and options["action_mode"] == "abs_eef"  # the tool pose before the velocity
    assert options["num_envs"] == 1 and options["seed"] == 3 and options["reset_point"] == "initial"
    # the episode's settings of the task's config, in its config and its env alike
    assert options["mode"] == "move" and galaxea_dojo.configured == ("Manipulate-v0", 1, {"mode": "move"})
    assert options["render"] and options["renderer"] == "warp"
    # its run record removed at the close
    assert galaxea_dojo.env.calls == ["reset 3", "close"] and not run_dir.exists()
    assert open_result["cameras"] == ["over_shoulder", "wrist"] and len(open_result["images"]) == 2
    assert open_result["instruction"] == "put the bottle on the shelf" and open_result["outcome"] is None
    assert open_result["actions"] == [] and open_result["rewards"] == [] and not open_result["done"]
    assert step_result["actions"] == [FRANKA_ACTION] and step_result["rewards"] == [0.0]
    assert step_result["outcome"] == "reached" and step_result["env_end_reason"] is None
    assert step_result["env_failure_flags"] is None
    assert step_result["state"]["arm"]["z"] == 2.0 and step_result["state"]["arm"]["roll"] == 2.04  # rounded


def test_a_failure_records_its_env_failure_flags_captured_before_reset(galaxea_dojo):
    galaxea_dojo.env.unwrapped.instructions = ["move the mug"]
    galaxea_dojo.env.unwrapped.fallen = Tensor([False])

    def get_dones():
        galaxea_dojo.env.unwrapped.extras = {
            "affordance_violation": Tensor([True]),
            "collision_violation": Tensor([False]),
        }
        return (None, None)

    galaxea_dojo.env.unwrapped._get_dones = get_dones
    env = GalaxeaDojoFrankaEnv(**FRANKA_ARGS)
    env.open()
    Controller.outcome = "done"
    Controller.info = info(failure=True)
    Controller.next_extras = {"affordance_violation": Tensor([False]), "collision_violation": Tensor([False])}

    result = env.step(FRANKA_ACTION)

    assert result["done"] and result["env_end_reason"] == "failure"
    assert result["env_failure_flags"] == {
        "affordance_violation": True,
        "collision_violation": False,
        "fallen": False,
    }


def test_a_call_s_video_holds_each_of_its_control_steps_frames_with_the_cameras_side_by_side(galaxea_dojo):
    galaxea_dojo.env.unwrapped.instructions = ["put the bottle on the shelf"]
    env = GalaxeaDojoFrankaEnv(**FRANKA_ARGS)
    open_result = env.open()
    Controller.step_levels = [20, 200, 90]

    result = env.step(FRANKA_ACTION)

    with av.open(io.BytesIO(result["video"])) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        rate = container.streams.video[0].average_rate
    assert open_result["video"] is None  # the open's frame is the frames file's turn 0
    assert rate == 15 and len(frames) == 3 and all(frame.shape == (36, 128, 3) for frame in frames)
    for frame, level in zip(frames, Controller.step_levels):  # H.264: within a few levels of the rendered frame
        assert abs(frame[:, :64].mean() - level) < 4 and abs(frame[:, 64:].mean() - (255 - level)) < 4


def test_a_call_that_raises_closes_its_video_first(galaxea_dojo, monkeypatch):
    galaxea_dojo.env.unwrapped.instructions = ["put the bottle on the shelf"]
    env = GalaxeaDojoFrankaEnv(**FRANKA_ARGS)
    env.open()
    finished = []
    finish = galaxea_dojo_env.CallVideo.finish
    monkeypatch.setattr(
        galaxea_dojo_env.CallVideo, "finish", lambda self: finished.append(finish(self)) or finished[-1]
    )
    Controller.step_levels = [20, 40]
    Controller.outcome, Controller.info = "done", info(bad_physics=True)

    with pytest.raises(EpisodeLost):
        env.step(FRANKA_ACTION)

    # closed before the raise, never left open to the garbage collector, whose free of an open PyAV container crashed
    # the process
    assert len(finished) == 1 and finished[0][:12].find(b"ftyp") == 4


def test_a_call_whose_first_control_step_ended_the_episode_has_no_video(galaxea_dojo):
    galaxea_dojo.env.unwrapped.instructions = ["put the bottle on the shelf"]
    env = GalaxeaDojoFrankaEnv(**FRANKA_ARGS)
    env.open()
    Controller.outcome, Controller.info = "done", info(success=True)

    assert env.step(FRANKA_ACTION)["video"] is None


def test_the_rtx_renderer_builds_the_task_with_rtx_path_tracing_at_dlss_quality(galaxea_dojo, monkeypatch):
    monkeypatch.setenv("GALAXEA_DOJO_RENDERER", "rtx")
    galaxea_dojo.env.unwrapped.instructions = ["put the bottle on the shelf"]
    env = GalaxeaDojoFrankaEnv(**FRANKA_ARGS)
    env.open()
    env.close()

    _, options = galaxea_dojo.made
    assert options["render"] and (options["renderer"], options["dlss"]) == ("rtx-rtpt", "quality")


def test_an_episode_removes_the_run_records_of_this_host_s_dead_processes(galaxea_dojo):
    galaxea_dojo.env.unwrapped.instructions = ["put the bottle on the shelf"]
    finished = subprocess.Popen(["true"])
    finished.wait()
    host = socket.gethostname()
    records = galaxea_dojo.root / GalaxeaDojoFrankaEnv.RUN_DIR
    dead, ours, alive, other = (
        records / name
        for name in (
            f"{host}-{finished.pid}",
            f"{host}-{os.getpid()}",
            f"{host}-{os.getppid()}",
            f"{host}-2-{finished.pid}",
        )
    )
    for record in (dead, ours, alive, other):
        (record / "run.json").parent.mkdir(parents=True)
        (record / "run.json").write_text("{}")

    env = GalaxeaDojoFrankaEnv(**FRANKA_ARGS)
    env.open()

    # a killed process's record goes, and so does the one at our path: an earlier process of our pid's
    assert not dead.exists() and env.run_dir == ours and not (ours / "run.json").exists()
    assert alive.exists() and other.exists()  # a live process's record, and another host's, stay
    env.close()


def test_a_record_another_process_removed_first_does_not_fail_the_open(galaxea_dojo, monkeypatch):
    galaxea_dojo.env.unwrapped.instructions = ["put the bottle on the shelf"]
    finished = subprocess.Popen(["true"])
    finished.wait()
    record = galaxea_dojo.root / GalaxeaDojoFrankaEnv.RUN_DIR / f"{socket.gethostname()}-{finished.pid}"
    (record / "combinations").mkdir(parents=True)
    (record / "combinations" / "lock.json").write_text("{}")
    rmtree = shutil.rmtree

    def raced(path, **kwargs):  # another process of the host, opening too, removes the dead process's record first
        rmtree(path)
        rmtree(path, **kwargs)

    monkeypatch.setattr(galaxea_dojo_env.shutil, "rmtree", raced)
    env = GalaxeaDojoFrankaEnv(**FRANKA_ARGS)
    env.open()

    assert not record.exists() and env.run_dir.exists()
    env.close()


def test_a_task_of_the_velocity_action_only_runs_in_it(galaxea_dojo):
    galaxea_dojo.configuration.action_modes = ("vel_eef", "vel_joint")
    galaxea_dojo.env.unwrapped.instructions = ["put the bottle on the shelf"]

    GalaxeaDojoFrankaEnv(**FRANKA_ARGS).open()

    assert galaxea_dojo.made[1]["action_mode"] == "vel_eef"


def test_an_episode_names_only_the_cameras_its_task_renders(galaxea_dojo):
    # an instruction in its info
    galaxea_dojo.env = GymEnv("franka_robotiq", ["rgb"], info(instruction=["打开台灯"]))
    env = GalaxeaDojoFrankaEnv(**FRANKA_ARGS)

    result = env.open()

    assert result["cameras"] == ["over_shoulder"] and len(result["images"]) == 1
    assert result["instruction"] == "打开台灯" and result["time_limit"] == pytest.approx(30.0)  # 450 steps at 15 Hz
    assert GalaxeaDojoFrankaEnv.cameras(result) == ("over_shoulder",)
    prompt = GalaxeaDojoFrankaEnv.environment_prompt(result)
    assert "- over_shoulder:" in prompt and "wrist" not in prompt and "a time limit of 30 seconds" in prompt
    assert not any(placeholder in prompt for placeholder in ("{cameras}", "{time_limit}", "{max_wait}"))


def test_an_instruction_may_come_from_the_env_s_method(galaxea_dojo):
    galaxea_dojo.env.unwrapped.instructions = lambda: ["把餐盘上的甜桃放入微波炉"]

    assert GalaxeaDojoFrankaEnv(**FRANKA_ARGS).open()["instruction"] == "把餐盘上的甜桃放入微波炉"


def test_a_staged_start_s_instruction_says_what_is_done_and_what_remains(galaxea_dojo):
    galaxea_dojo.env.unwrapped.instructions = ["把餐盘上的吐司放入烤面包机，启动并等待3秒，再将全部食物取回原餐盘。"]
    toaster = {"task": "Appliance-Toaster-v0", "reset_point": "pre_serve", "seed": 4, "enable_wrist_camera": True}

    instruction = GalaxeaDojoFrankaEnv(**toaster).open()["instruction"]

    note = GalaxeaDojoFrankaEnv.STAGE_NOTES[("Appliance-Toaster-v0", None, "pre_serve")]
    assert instruction == "把餐盘上的吐司放入烤面包机，启动并等待3秒，再将全部食物取回原餐盘。\n\n" + note
    assert note.startswith("This episode starts partway through the task: the toast has already been put into")


def test_a_staged_start_without_a_note_is_refused_before_its_scene_is_built(galaxea_dojo):
    galaxea_dojo.env.unwrapped.instructions = ["move the gripper"]

    with pytest.raises(ValueError, match="grip_move/grasped: a staged start without a note"):
        GalaxeaDojoFrankaEnv(**(FRANKA_ARGS | {"mode": "grip_move", "reset_point": "grasped"})).open()
    assert galaxea_dojo.made is None


@pytest.mark.parametrize(
    "pool", ["franka_all", "franka_val", "franka_val4", "franka_trainval4", "franka_noconn", "franka_val4_noconn"]
)
def test_every_staged_start_of_a_franka_pool_has_one_sentence_after_its_instruction(pool):
    episode_file = json.loads((Path(galaxea_dojo_env.__file__).with_name("configs") / f"{pool}.json").read_text())
    notes = {}
    for product in episode_file["env"]:
        values = [EpisodeDataset._parse_range(v) if isinstance(v, str) else list(v) for v in product.values()]
        for combination in itertools.product(*values):
            env_args = dict(zip(product, combination, strict=True))
            notes[GalaxeaDojoFrankaEnv.task_name(env_args)] = GalaxeaDojoFrankaEnv.stage_note(env_args)

    staged = {name: note for name, note in notes.items() if note is not None}
    # a task's first reset point keeps its instruction as it is; a staged one (its name ends in its reset point) not
    assert all(note is None for name, note in notes.items() if name not in staged)
    if pool == "franka_all":  # the mix's 72 tasks: 19 of them at their first reset point
        assert len(notes) == 72 and len(staged) == 53
    for note in staged.values():
        assert note.startswith(("This episode starts partway through the task: ", "This episode starts near the end"))
        assert note.count(".") == 1 and note.endswith(".") and "; what remains is " in note


def test_a_task_without_an_instruction_is_refused(galaxea_dojo):
    galaxea_dojo.env.unwrapped.instructions = [""]

    with pytest.raises(ValueError, match="no instruction"):
        GalaxeaDojoFrankaEnv(**FRANKA_ARGS).open()


def test_a_task_of_another_robot_is_refused(galaxea_dojo):
    with pytest.raises(ValueError, match="not arx_x5"):
        GalaxeaDojoArxEnv(**FRANKA_ARGS).open()


def test_a_task_without_a_tool_pose_action_is_refused(galaxea_dojo):
    galaxea_dojo.configuration.action_modes = ("vel_joint",)

    with pytest.raises(ValueError, match="takes none of"):
        GalaxeaDojoFrankaEnv(**FRANKA_ARGS).open()


@pytest.mark.parametrize(
    ("flag", "reward", "env_end_reason"),
    [
        ("success", 1.0, "success"),
        ("failure", 0.0, "failure"),
        ("timeout", 0.0, "time_limit"),
    ],
)
def test_the_action_that_ends_the_episode_reads_done_with_its_end(galaxea_dojo, flag, reward, env_end_reason):
    galaxea_dojo.env.unwrapped.instructions = ["put the bottle on the shelf"]
    env = GalaxeaDojoFrankaEnv(**FRANKA_ARGS)
    env.open()
    Controller.outcome, Controller.info = "done", info(**{flag: True})

    result = env.step(FRANKA_ACTION)

    assert result["done"] and result["outcome"] == "done" and result["rewards"] == [reward]
    assert result["env_end_reason"] == env_end_reason
    assert result["images"] is None and result["state"] is None  # the world was reset as it ended: nothing is read


def test_an_initial_scene_the_task_finds_invalid_refuses_the_start(galaxea_dojo):
    galaxea_dojo.configuration.robot_type = "arx_x5"
    galaxea_dojo.configuration.action_modes = ARX_ACTION_MODES
    galaxea_dojo.env = GymEnv("arx_x5", ["cam_head"], info(instruction=["stack the bowls"], reset_invalid=True))

    with pytest.raises(InvalidStart, match="invalid initial scene"):
        GalaxeaDojoArxEnv(task="Robodojo-StackBowls-v0", reset_point="eval_layout", seed=0).open()


def test_a_staged_start_that_fell_back_to_the_first_reset_point_refuses_the_start(galaxea_dojo):
    fell_back = {
        "point_ids": ("initial", "pre_grasp", "grasped", "pre_place"),
        "index_changed": Tensor([True]),
        "reported_point": Tensor([0]),
    }
    galaxea_dojo.env = GymEnv("franka_robotiq", ["rgb"], info(instruction=["move it"]) | {"episode_reset": fell_back})

    with pytest.raises(InvalidStart, match="reset point grasped seed 3: fell back to initial"):
        GalaxeaDojoFrankaEnv(**(FRANKA_ARGS | {"reset_point": "grasped"})).open()


def test_an_episode_that_ends_with_no_flag_set_never_started(galaxea_dojo):
    # a RoboDojo layout that would not settle truncates the episode: none of the task's flags tells its end
    galaxea_dojo.configuration.robot_type = "arx_x5"
    galaxea_dojo.configuration.action_modes = ARX_ACTION_MODES
    galaxea_dojo.env = GymEnv("arx_x5", ["cam_head"], info(instruction=["stack the bowls"], reset_invalid=False))
    env = GalaxeaDojoArxEnv(task="Robodojo-StackBowls-v0", reset_point="eval_layout", seed=0)
    env.open()
    Controller.outcome, Controller.info = "done", info(reset_invalid=False, process_score=0.0)

    with pytest.raises(EpisodeLost, match="none of the task's flags"):
        env.step({})


def test_a_world_its_task_invalidates_mid_episode_refuses_the_start(galaxea_dojo):
    # MakeKong's scripted opponent failed its move: galaxea_dojo truncates the episode as a timeout, and the world's
    # reset in the same control step clears the flag for the next world
    galaxea_dojo.configuration.robot_type = "arx_x5"
    galaxea_dojo.configuration.action_modes = ARX_ACTION_MODES
    galaxea_dojo.env = GymEnv("arx_x5", ["cam_head"], info(instruction=["declare a kong"], reset_invalid=False))
    env = GalaxeaDojoArxEnv(task="Robodojo-MakeKong-v0", reset_point="eval_layout", seed=0)
    env.open()
    galaxea_dojo.env.unwrapped.extras = {"reset_invalid": Tensor([True])}
    Controller.next_extras = {"reset_invalid": Tensor([False])}
    Controller.outcome, Controller.info = "done", info(timeout=True, reset_invalid=False, process_score=0.0)

    with pytest.raises(InvalidStart, match="invalidated its world"):
        env.step({})


def test_a_diverged_simulation_loses_the_episode(galaxea_dojo):
    galaxea_dojo.env.unwrapped.instructions = ["put the bottle on the shelf"]
    env = GalaxeaDojoFrankaEnv(**FRANKA_ARGS)
    env.open()
    Controller.outcome, Controller.info = "done", info(bad_physics=True)  # galaxea_dojo's timeout leaves it out

    with pytest.raises(EpisodeLost, match="diverged"):
        env.step(FRANKA_ACTION)


def test_a_world_s_own_time_limit_is_the_episode_s(galaxea_dojo):
    # Manipulate's grip kinds end at 120 control steps, though its episode length is 480
    galaxea_dojo.env.unwrapped.instructions = ["move the gripper"]
    galaxea_dojo.env.unwrapped.max_episode_length = 480
    galaxea_dojo.env.unwrapped.world_max_steps = Tensor([120])

    result = GalaxeaDojoFrankaEnv(task="Manipulate-v0", reset_point="initial", seed=1, mode="grip_move").open()

    assert result["time_limit"] == pytest.approx(8.0)  # 120 steps at 15 Hz
    assert "a time limit of 8 seconds" in GalaxeaDojoFrankaEnv.environment_prompt(result)


def test_the_arx_s_results_carry_the_task_s_progress(galaxea_dojo):
    galaxea_dojo.configuration.robot_type = "arx_x5"
    galaxea_dojo.configuration.action_modes = ARX_ACTION_MODES
    galaxea_dojo.env = GymEnv(
        "arx_x5", ["cam_head", "cam_left_wrist", "cam_right_wrist"], info(instruction=["stack the bowls"])
    )
    env = GalaxeaDojoArxEnv(task="Robodojo-StackBowls-v0", reset_point="eval_layout", seed=0)

    open_result = env.open()
    Controller.info = info(process_score=0.25)
    step_result = env.step({})

    assert galaxea_dojo.made[1]["action_mode"] == "eef_pose"
    assert open_result["process_score"] is None and step_result["process_score"] == 0.25
    assert open_result["cameras"] == ["head", "left_wrist", "right_wrist"]


def test_closing_an_env_that_never_opened_does_nothing():
    GalaxeaDojoFrankaEnv(**FRANKA_ARGS).close()


@pytest.mark.parametrize(
    ("env_args", "name"),
    [
        ({"task": "Manipulate-v0", "reset_point": "initial", "mode": "move", "seed": 0}, "Manipulate-v0/move"),
        ({"task": "Manipulate-v0", "reset_point": "grasped", "mode": "move", "seed": 0}, "Manipulate-v0/move/grasped"),
        ({"task": "Appliance-Toaster-v0", "reset_point": "episode_start", "seed": 0}, "Appliance-Toaster-v0"),
        ({"task": "Appliance-Oven-v0", "reset_point": "pre_serve", "seed": 0}, "Appliance-Oven-v0/pre_serve"),
    ],
)
def test_a_task_s_name_tells_its_kinds_and_staged_starts_apart(env_args, name):
    assert GalaxeaDojoFrankaEnv.task_name(env_args) == name


@pytest.mark.parametrize("env_class", [GalaxeaDojoFrankaEnv, GalaxeaDojoArxEnv])
def test_a_robot_s_prompt_describes_every_camera_it_names(env_class):
    cameras = list(env_class.CAMERAS)

    prompt = env_class.environment_prompt({"cameras": cameras, "time_limit": 32.0})

    assert all(f"- {camera}:" in prompt for camera in cameras) and "a time limit of 32 seconds" in prompt
    assert "{cameras}" not in prompt and "{time_limit}" not in prompt and "{max_wait}" not in prompt
    assert Path(env_class.ROBOT.PROMPT_PATH).is_file()
