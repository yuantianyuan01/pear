from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pear.envs.galaxea_dojo.controller import MotionController, Rotations
from pear.envs.galaxea_dojo.robots import ArxX5Robot, FrankaRobot

DOWN = np.diag([1.0, -1.0, -1.0])  # the Franka's gripper pointing down at yaw 0, in its base frame


class Layout:
    """galaxea_dojo's ActionLayout of a robot's tools in one mode, as the controller reads it: per tool a position,
    an orientation and a gripper channel, in that order."""

    POSE_NAMES = {
        "abs_eef": ("position", "orientation"),
        "eef_pose": ("position", "orientation"),  # the ARX's checkout's name of the tool pose
        "vel_eef": ("translation", "rotation"),
    }

    def __init__(self, mode: str, tools: list[str], frame: str, convention: str) -> None:
        self.mode = mode
        names = [*self.POSE_NAMES[mode], "gripper"]
        prefixes = [""] if len(tools) == 1 else [f"{tool}." for tool in tools]
        self.channels = {prefix + name: (3 if name != "gripper" else 1) for prefix in prefixes for name in names}
        self.frame, self.convention = frame, convention

    def slice(self, name: str) -> slice:
        start = 0
        for channel, size in self.channels.items():
            if channel == name:
                return slice(start, start + size)
            start += size
        raise KeyError(name)

    def channel(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(
            frame=self.frame if not name.endswith("gripper") else "joint", convention=self.convention
        )


class Env:
    """galaxea_dojo's env of one world as the controller drives it: every tool takes the pose its action commands
    within a control step (a velocity integrated over the step), no lower than ``floor``; a gripper moves GRIP_RATE of
    its travel per control step toward its command and stops at ``grip_stop`` (an object); the episode ends at control
    step ``ending_step`` with ``ending_flag`` set."""

    GRIP_RATE = 0.5
    device = "cpu"

    def __init__(self, robot, mode: str, convention: str, start: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        self.robot = robot
        tools = list(robot.TOOL_BY_SIDE.values())
        frame = {"base": "robot/base", "environment": "environment"}[robot.POSE_FRAME]
        layout = Layout(mode, tools, frame, convention)
        size = sum(layout.channels.values())
        low, high = np.full(size, -10.0), np.full(size, 10.0)
        if mode == "vel_eef":  # velocities: m/s and rad/s
            for tool in tools:
                prefix = "" if len(tools) == 1 else f"{tool}."
                low[layout.slice(prefix + "translation")], high[layout.slice(prefix + "translation")] = -0.3, 0.3
                low[layout.slice(prefix + "rotation")], high[layout.slice(prefix + "rotation")] = -1.2, 1.2
        for tool in tools:
            prefix = "" if len(tools) == 1 else f"{tool}."
            low[layout.slice(prefix + "gripper")], high[layout.slice(prefix + "gripper")] = 0.0, 1.0
        self.action_space = SimpleNamespace(low=low.reshape(1, -1), high=high.reshape(1, -1))
        self.poses = {tool: (np.array(position), np.array(rotation)) for tool, (position, rotation) in start.items()}
        self.openings = dict.fromkeys(tools, 1.0)  # 1 open, 0 closed
        self.floor = -math.inf
        self.grip_stop: float | None = None
        self.ending_step: int | None = None
        self.ending_flag = "success"
        self.step_n = 0
        self.actions: list[np.ndarray] = []
        self.unwrapped = SimpleNamespace(
            episode_length_buf=torch.zeros(1, dtype=torch.long),
            action_layout=layout,
            robot_definition=SimpleNamespace(tools=[SimpleNamespace(name=tool) for tool in tools]),
            step_dt=0.1,
            device="cpu",
            robot_state=SimpleNamespace(tool_pose=self.tool_pose, joint_positions=self.joint_positions),
            scene={"robot": SimpleNamespace(body_names=list(FrankaRobot.PAD_BODIES), data=self)},
            # the reset's gripper commands: none set (RoboDojo's), or a staged start's in the action's units
            robot_targets={tool: SimpleNamespace(gripper=None) for tool in tools},
        )

    def tool_pose(self, tool: str, frame: str):
        assert frame == self.robot.POSE_FRAME
        position, rotation = self.poses[tool]

        return torch.tensor(position)[None], torch.tensor(rotation)[None]

    def joint_positions(self, group: str) -> torch.Tensor:  # the ARX's two fingers, half the width each (m)
        half = self.openings[group.removesuffix("_gripper")] * ArxX5Robot.OPEN_WIDTH_CM / 200.0
        return torch.tensor([[half, half]])

    @property
    def body_link_pose_w(self):  # the Franka's pad bodies, its one gripper's opening apart
        gap = FrankaRobot.PAD_GAP_CLOSED_M + self.openings["pinch"] * FrankaRobot.OPEN_WIDTH_CM / 100.0
        poses = torch.zeros(1, 2, 7)
        poses[0, 0, 1], poses[0, 1, 1] = gap / 2, -gap / 2
        return SimpleNamespace(torch=poses)

    def step(self, action: torch.Tensor):
        row = action[0].double().numpy()
        self.actions.append(row)
        layout, tools = self.unwrapped.action_layout, list(self.poses)
        open_value, closed_value = self.grip_values()
        for tool in tools:
            prefix = "" if len(tools) == 1 else f"{tool}."
            first, second = layout.POSE_NAMES[layout.mode]
            target_a, target_b = row[layout.slice(prefix + first)], row[layout.slice(prefix + second)]
            position, rotation = self.poses[tool]
            if layout.mode != "vel_eef":  # the tool pose
                position, rotation = target_a.copy(), Rotations.axis_angle_to_matrix(target_b)
            else:
                position = position + target_a * self.unwrapped.step_dt
                rotation = Rotations.axis_angle_to_matrix(target_b * self.unwrapped.step_dt) @ rotation
            position[2] = max(position[2], self.floor)
            self.poses[tool] = (position, rotation)
            command = row[layout.slice(prefix + "gripper")][0]
            goal = 1.0 if command == open_value else 0.0 if command == closed_value else None
            assert goal is not None, f"a gripper command of neither end: {command}"
            opening = self.openings[tool] + max(-self.GRIP_RATE, min(self.GRIP_RATE, goal - self.openings[tool]))
            if self.grip_stop is not None and goal == 0.0:
                opening = max(opening, self.grip_stop)
            self.openings[tool] = opening
        self.step_n += 1
        self.unwrapped.episode_length_buf += 1
        done = self.ending_step is not None and self.step_n >= self.ending_step
        flags = {
            flag: torch.tensor([done and flag == self.ending_flag])
            for flag in ("success", "failure", "bad_physics", "timeout")
        }

        return {"policy": {}}, torch.zeros(1), torch.tensor([done]), torch.tensor([False]), flags

    def grip_values(self) -> tuple[float, float]:
        convention = self.unwrapped.action_layout.convention
        return (0.0, 1.0) if convention in MotionController.OPEN_AT_LOW else (1.0, 0.0)


def franka(mode: str = "abs_eef", convention: str = "zero_open_one_closed") -> Env:
    return Env(FrankaRobot, mode, convention, {"pinch": (np.array([0.4, 0.0, 0.3]), DOWN)})


def arx() -> Env:
    start = ArxX5Robot.pose_of_quantities({"x": 25.0, "y": 30.0, "z": 15.0, "roll": 0.0, "pitch": 0.0, "yaw": 1.57})
    right = ArxX5Robot.pose_of_quantities({"x": 25.0, "y": -30.0, "z": 15.0, "roll": 0.0, "pitch": 0.0, "yaw": 1.57})
    return Env(ArxX5Robot, "eef_pose", "zero_open_one_closed", {"left": start, "right": right})


def action(robot, **changes) -> dict[str, dict[str, float]]:
    """An action of ``robot`` that changes the quantities ``changes`` names as part__quantity, and nothing else."""
    values = {part: dict.fromkeys(quantities, 0.0) for part, quantities in robot.SCHEMA.items()}
    for name, value in changes.items():
        part, quantity = name.split("__")
        values[part][quantity] = value
    return values


@pytest.mark.parametrize("rpy", [(3.14, 0.0, 0.0), (-1.57, 0.0, 1.57), (0.3, -0.4, 2.5), (0.0, 1.0, -3.0)])
def test_rotations_round_trip(rpy):
    rotation = Rotations.rpy_to_matrix(rpy)

    assert np.allclose(Rotations.rpy_to_matrix(Rotations.matrix_to_rpy(rotation)), rotation)
    assert np.allclose(Rotations.axis_angle_to_matrix(Rotations.matrix_to_axis_angle(rotation)), rotation)


def test_a_half_turn_keeps_its_axis():
    rotation = Rotations.axis_angle_to_matrix([0.0, math.pi, 0.0])

    assert np.allclose(Rotations.axis_angle_to_matrix(Rotations.matrix_to_axis_angle(rotation)), rotation)


@pytest.mark.parametrize("robot", [FrankaRobot, ArxX5Robot])
def test_a_robot_s_quantities_and_poses_are_inverses(robot):
    values = {"x": 12.0, "y": -7.5, "z": 20.0, "roll": 0.2, "pitch": -0.3, "yaw": 1.0}

    position, rotation = robot.pose_of_quantities(values)

    assert robot.quantities_of_pose(position, rotation) == pytest.approx(values)


def test_the_arx_reads_its_start_as_the_robot_frame_says():
    # the left arm's tool 25 cm ahead of the arms' bases and 30 cm to their left: in galaxea_dojo's environment frame
    # the robot looks along +y, its left is -x and its bases sit at y -0.45 m, z 0.765 m
    position, rotation = ArxX5Robot.pose_of_quantities(
        {"x": 25.0, "y": 30.0, "z": 15.0, "roll": -1.57, "pitch": 0.0, "yaw": 1.57}
    )

    assert position == pytest.approx([-0.30, -0.20, 0.915])


def test_a_move_reaches_its_goal_in_steps_of_the_waypoints():
    env = franka()
    controller = MotionController(env, FrankaRobot)

    outcome = controller.move(action(FrankaRobot, arm__z=-10.0))

    assert outcome == "reached"
    assert controller.quantities()["arm"]["z"] == pytest.approx(20.0, abs=0.5)
    # 10 cm at STEP_M (2 cm) a control step, the last one checking the goal
    assert len(env.actions) == pytest.approx(5, abs=1)


def test_a_blocked_move_stops_where_it_is():
    env = franka()
    env.floor = 0.25
    controller = MotionController(env, FrankaRobot)

    outcome = controller.move(action(FrankaRobot, arm__z=-10.0))

    assert outcome == "stopped"
    assert controller.quantities()["arm"]["z"] == pytest.approx(25.0)
    assert controller.hold_positions["pinch"][2] == pytest.approx(0.25)  # the next actions hold it there


def test_an_action_that_changes_nothing_takes_one_control_step():
    env = franka()
    controller = MotionController(env, FrankaRobot)

    assert controller.move(action(FrankaRobot)) == "reached" and len(env.actions) == 1


@pytest.mark.parametrize("convention", ["zero_open_one_closed", "zero_closed_one_open"])
def test_a_close_and_an_open_go_all_the_way_in_the_layout_s_convention(convention):
    env = franka(convention=convention)
    controller = MotionController(env, FrankaRobot)

    assert controller.move(action(FrankaRobot, gripper__width=-1.0)) == "reached"
    assert controller.quantities()["gripper"]["width"] == pytest.approx(0.0)
    assert controller.move(action(FrankaRobot, gripper__width=0.5)) == "reached"
    assert controller.quantities()["gripper"]["width"] == pytest.approx(FrankaRobot.OPEN_WIDTH_CM)


def test_a_close_on_an_object_ends_once_the_fingers_are_still():
    env = franka()
    env.grip_stop = 0.4
    controller = MotionController(env, FrankaRobot)

    assert controller.move(action(FrankaRobot, gripper__width=-1.0)) == "reached"
    assert controller.quantities()["gripper"]["width"] == pytest.approx(0.4 * FrankaRobot.OPEN_WIDTH_CM)


@pytest.mark.parametrize("convention", ["zero_open_one_closed", "zero_closed_one_open"])
def test_a_staged_start_holding_a_wide_object_keeps_its_grip(convention):
    env = franka(convention=convention)
    env.openings["pinch"] = env.grip_stop = 0.85  # closed on an object nearly as wide as the open gripper
    env.unwrapped.robot_targets["pinch"].gripper = torch.tensor([env.grip_values()[1]])  # the reset's: closed
    controller = MotionController(env, FrankaRobot)

    assert controller.move(action(FrankaRobot, arm__z=5.0)) == "reached"
    assert env.openings["pinch"] == pytest.approx(0.85)


def test_a_start_whose_reset_opened_the_gripper_keeps_it_open():
    env = franka()
    env.openings["pinch"] = 0.3  # an open command still on its way
    env.unwrapped.robot_targets["pinch"].gripper = torch.tensor([env.grip_values()[0]])
    controller = MotionController(env, FrankaRobot)

    controller.move(action(FrankaRobot, arm__z=5.0))

    assert env.openings["pinch"] == pytest.approx(1.0)


def test_an_action_ends_with_the_episode():
    env = franka()
    env.ending_step = 2
    controller = MotionController(env, FrankaRobot)

    assert controller.move(action(FrankaRobot, arm__x=20.0)) == "done" and len(env.actions) == 2


def test_each_control_step_s_observation_goes_to_the_step_hook_but_the_one_that_ended_the_episode():
    env = franka()
    env.ending_step = 3
    controller = MotionController(env, FrankaRobot)
    observations = []
    controller.on_step = observations.append

    assert controller.move(action(FrankaRobot, arm__x=20.0)) == "done" and len(env.actions) == 3
    assert len(observations) == 2  # the third step's frames are the next world's: galaxea_dojo reset it


def test_the_velocity_action_stays_within_its_bounds_and_reaches_the_goal():
    env = franka(mode="vel_eef", convention="minus_one_open_plus_one_closed")
    controller = MotionController(env, FrankaRobot)

    outcome = controller.move(action(FrankaRobot, arm__x=10.0, arm__yaw=0.5))

    velocities = np.array([row[:6] for row in env.actions])
    assert outcome == "reached"
    assert np.all(np.abs(velocities[:, :3]) <= 0.3 + 1e-9) and np.all(np.abs(velocities[:, 3:]) <= 1.2 + 1e-9)
    assert controller.quantities()["arm"]["x"] == pytest.approx(50.0, abs=0.5)
    assert controller.quantities()["arm"]["yaw"] == pytest.approx(0.5, abs=0.02)


def test_a_robot_whose_velocity_action_integrates_its_targets_needs_the_tool_pose_action():
    env = arx()
    env.unwrapped.action_layout.mode = "vel_eef"

    with pytest.raises(ValueError, match="need the tool pose"):
        MotionController(env, ArxX5Robot)


def test_two_arms_move_together_and_an_unmoved_arm_holds():
    env = arx()
    controller = MotionController(env, ArxX5Robot)
    right_before = controller.quantities()["right_arm"]

    outcome = controller.move(action(ArxX5Robot, left_arm__x=10.0, left_gripper__width=-1.0))

    quantities = controller.quantities()
    assert outcome == "reached"
    assert quantities["left_arm"]["x"] == pytest.approx(35.0, abs=0.5)
    assert quantities["left_gripper"]["width"] == pytest.approx(0.0)
    assert quantities["right_arm"] == pytest.approx(right_before, abs=1e-4)  # (the action is float32)


def test_a_turn_is_kept_by_the_moves_that_follow():
    env = franka()
    controller = MotionController(env, FrankaRobot)

    controller.move(action(FrankaRobot, arm__yaw=0.5))
    controller.move(action(FrankaRobot, arm__x=5.0))

    assert controller.quantities()["arm"]["yaw"] == pytest.approx(0.5, abs=0.02)


def test_the_clock_reads_the_episode_s_time():
    env = franka()
    controller = MotionController(env, FrankaRobot)

    controller.move(action(FrankaRobot, arm__z=-4.0))

    assert controller.quantities()["clock"]["time"] == pytest.approx(len(env.actions) * env.unwrapped.step_dt)


def test_a_wait_holds_the_robot_until_the_time_has_passed():
    env = franka()
    controller = MotionController(env, FrankaRobot)
    position, rotation = env.poses["pinch"]

    assert controller.move(action(FrankaRobot, clock__time=1.0)) == "reached"

    assert len(env.actions) == 10  # 1 s of 0.1 s control steps
    assert env.poses["pinch"][0] == pytest.approx(position, abs=1e-6)  # (the action is float32)
    assert Rotations.angle_between(env.poses["pinch"][1], rotation) < 1e-6


def test_a_move_and_a_wait_take_the_longer_of_the_two():
    env = franka()
    controller = MotionController(env, FrankaRobot)

    assert controller.move(action(FrankaRobot, arm__z=-2.0, clock__time=2.0)) == "reached"
    assert len(env.actions) == 20 and controller.quantities()["arm"]["z"] == pytest.approx(28.0, abs=0.5)


def test_a_wait_is_capped_and_never_negative():
    env = franka()
    controller = MotionController(env, FrankaRobot)

    controller.move(action(FrankaRobot, clock__time=-5.0))
    assert len(env.actions) == 1
    controller.move(action(FrankaRobot, clock__time=1000.0))
    assert len(env.actions) == 1 + round(MotionController.MAX_WAIT_S / env.unwrapped.step_dt)


def test_an_episode_that_ends_while_waiting_ends_the_action():
    env = franka()
    env.ending_step = 5
    controller = MotionController(env, FrankaRobot)

    assert controller.move(action(FrankaRobot, clock__time=3.0)) == "done" and len(env.actions) == 5
