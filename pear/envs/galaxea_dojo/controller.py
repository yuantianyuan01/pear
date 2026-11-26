from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # an annotation only: robots.py imports this module
    from pear.envs.galaxea_dojo.robots import GalaxeaDojoRobot

# numpy only: the verl side imports this module through env.py (its env classes' OUTCOMES); torch is imported inside
# the methods, in the simulator process


class Rotations:
    """The rotation conversions of the controller and the robots: fixed-axis roll, pitch, yaw (REP 103) and axis-angle
    vectors, of rotation matrices."""

    GIMBAL_LOCK_TOL = 1e-9  # sin(pitch) this close to +-1: roll and yaw turn about one axis
    SMALL_ANGLE_RAD = 1e-9  # a rotation this small has no axis: its vector is zero
    HALF_TURN_TOL_RAD = 1e-6  # a rotation this close to a half turn takes its axis from the matrix's symmetric part

    @staticmethod
    def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
        """Rz(yaw) Ry(pitch) Rx(roll)."""
        cr, sr = math.cos(rpy[0]), math.sin(rpy[0])
        cp, sp = math.cos(rpy[1]), math.sin(rpy[1])
        cy, sy = math.cos(rpy[2]), math.sin(rpy[2])

        return np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )

    @classmethod
    def matrix_to_rpy(cls, rot: np.ndarray) -> np.ndarray:
        """The inverse of rpy_to_matrix: at pitch +-90 degrees roll and yaw turn about one axis, and yaw takes it."""
        sp = min(1.0, max(-1.0, -float(rot[2, 0])))
        if abs(sp) < 1.0 - cls.GIMBAL_LOCK_TOL:
            return np.array([math.atan2(rot[2, 1], rot[2, 2]), math.asin(sp), math.atan2(rot[1, 0], rot[0, 0])])

        return np.array([0.0, math.asin(sp), math.atan2(-rot[0, 1], rot[1, 1])])

    @classmethod
    def matrix_to_axis_angle(cls, rot: np.ndarray) -> np.ndarray:
        """The axis-angle vector (the axis times the angle, in [0, pi]) of a rotation matrix."""
        angle = math.acos(min(1.0, max(-1.0, (float(np.trace(rot)) - 1.0) / 2.0)))
        if angle < cls.SMALL_ANGLE_RAD:
            return np.zeros(3)
        if angle > math.pi - cls.HALF_TURN_TOL_RAD:  # sin(angle) is ~0: the axis from R + R^T = 2 a a^T (+ ...)
            axis = np.sqrt(np.clip((np.diag(rot) + 1.0) / 2.0, 0.0, None))
            i = int(np.argmax(axis))
            signs = np.sign(rot[i] + rot[:, i])
            signs[i] = 1.0
            return axis * signs * angle

        axis = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]]) / (2.0 * math.sin(angle))

        return axis * angle

    @staticmethod
    def axis_angle_to_matrix(vector: Sequence[float]) -> np.ndarray:
        """The rotation matrix of an axis-angle vector (Rodrigues)."""
        vector = np.asarray(vector, dtype=np.float64)
        angle = float(np.linalg.norm(vector))
        if angle == 0.0:
            return np.eye(3)
        k = vector / angle
        skew = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])

        return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * skew @ skew

    @classmethod
    def angle_between(cls, a: np.ndarray, b: np.ndarray) -> float:
        """The angle (radians) of the rotation that takes orientation ``a`` to ``b``."""
        return float(np.linalg.norm(cls.matrix_to_axis_angle(b @ a.T)))


class MotionController:
    """Moves a galaxea_dojo robot through one episode as the model's actions say, in its task's control steps: every
    tool the action moves follows waypoints toward its goal at a constant speed until it reaches it or stops short,
    every gripper it sets opens or closes all the way, every other tool holds where its last move left it, and the
    action lasts at least its change of the clock's time (a wait, the robot holding still once its moves are done). The
    waypoints go to the task's tool-pose action (abs_eef; eef_pose before galaxea_dojo renamed its modes) or, for a robot
    whose velocity action steps from the measured pose, its velocity action (vel_eef) as the velocities that take the
    tool to them in one control step."""

    # how an action ended: every goal reached, an arm or a gripper stopped short of its goal, the episode ended in it
    OUTCOMES = ("reached", "stopped", "done")
    STEP_M = 0.02  # a tool's waypoints advance at most this far per control step
    STEP_RAD = math.radians(10)  # a tool's waypoints turn at most this much per control step
    # the next waypoint is taken once the tool is within this of the current one: the lag it allows sets the arm's speed
    # and how far a blocked arm is pressed before it stops
    LEAD_M = 2 * STEP_M
    LEAD_RAD = STEP_RAD
    POS_TOL_M = 0.005  # a goal's position is reached within this
    ROT_TOL_RAD = 0.02  # a goal's orientation is reached within this
    PROGRESS_M = 0.001  # the least a tool's distance to its goal shrinks in a control step that counts as progress
    PROGRESS_RAD = 0.005  # the least a tool's angle to its goal shrinks in a control step that counts as progress
    # a tool without progress for this many control steps is blocked (a contact) or out of reach: it stops where it is
    STALL_STEP_N = 4
    GRIP_STILL_CM = 0.02  # a gripper whose width changed less than this in a control step is still
    # a gripper still for this many control steps has stopped: open, closed or on an object
    GRIP_STILL_STEP_N = 3
    MAX_ACTION_STEP_N = 100  # the control steps of one action's moves at most
    # the longest wait of an action (its change of the clock's time, seconds): a call keeps within the env's
    # STEP_TIMEOUT_S on a busy GPU, and a longer wait takes several actions
    MAX_WAIT_S = 30.0
    STEP_ROUNDING = 1e-9  # a distance of a whole number of steps up to float rounding takes that many
    # galaxea_dojo's gripper conventions (ActionChannel.convention): the end of the channel's bounds that opens it
    OPEN_AT_LOW = ("zero_open_one_closed", "minus_one_open_plus_one_closed")
    OPEN_AT_HIGH = ("zero_closed_one_open", "minus_one_closed_plus_one_open")
    # the frame of the tool poses (RobotBinding.tool_pose) of each frame of the action layout's channels
    POSE_FRAME_BY_CHANNEL_FRAME = {"robot/base": "base", "environment": "environment"}
    # the action layout's channel names of a tool's position and orientation, by action mode: the tool pose (abs_eef,
    # and eef_pose of the galaxea_dojo checkouts before 4b82a12's rename, the ARX's) or the velocity (vel_eef)
    POSE_CHANNELS_BY_MODE = {
        "abs_eef": ("position", "orientation"),
        "eef_pose": ("position", "orientation"),
        "vel_eef": ("translation", "rotation"),
    }

    def __init__(self, env: Any, robot: type[GalaxeaDojoRobot]) -> None:
        self.env = env  # the episode's galaxea_dojo env (gym.make, one world), reset
        self.robot = robot
        unwrapped = env.unwrapped
        layout = unwrapped.action_layout
        self.mode = layout.mode
        if self.mode not in self.POSE_CHANNELS_BY_MODE:
            raise ValueError(f"the action mode {self.mode} sets no tool pose")
        if self.mode == "vel_eef" and not robot.EEF_FROM_MEASURED_POSE:
            raise ValueError(f"{robot.TYPE}'s velocity action integrates its targets: its tasks need the tool pose")
        tools = [tool.name for tool in unwrapped.robot_definition.tools]
        if sorted(tools) != sorted(robot.TOOL_BY_SIDE.values()):
            raise ValueError(f"the robot's tools {tools} are not {robot.TYPE}'s {list(robot.TOOL_BY_SIDE.values())}")
        self.dt = float(unwrapped.step_dt)
        self.device = unwrapped.device
        self.low = np.asarray(env.action_space.low, dtype=np.float64).reshape(-1)
        self.high = np.asarray(env.action_space.high, dtype=np.float64).reshape(-1)

        # per tool its position, orientation and gripper channels, and its gripper's (open, closed) commands
        self.slices: dict[str, tuple[slice, slice, slice]] = {}
        self.grip_values: dict[str, tuple[float, float]] = {}
        position_name, orientation_name = self.POSE_CHANNELS_BY_MODE[self.mode]
        for tool in tools:
            prefix = "" if len(tools) == 1 else f"{tool}."
            self.slices[tool] = tuple(
                layout.slice(prefix + name) for name in (position_name, orientation_name, "gripper")
            )
            frame = self.POSE_FRAME_BY_CHANNEL_FRAME[layout.channel(prefix + position_name).frame]
            if frame != robot.POSE_FRAME:
                raise ValueError(f"{tool}'s actions are in the {frame} frame, not {robot.TYPE}'s {robot.POSE_FRAME}")
            grip, convention = self.slices[tool][2].start, layout.channel(prefix + "gripper").convention
            if convention in self.OPEN_AT_LOW:
                self.grip_values[tool] = (float(self.low[grip]), float(self.high[grip]))
            elif convention in self.OPEN_AT_HIGH:
                self.grip_values[tool] = (float(self.high[grip]), float(self.low[grip]))
            else:
                raise ValueError(f"unknown gripper convention {convention!r}")

        # the commands, at the start where the reset left the robot: each gripper's the reset's own (a staged start
        # may hold an object of any width), its gripper target in the action's units, the nearer of open and closed;
        # a task whose reset sets none (RoboDojo's) left it open or closed as its width is; the orientation the
        # actions ask of each tool and the position each tool holds while an action does not move it (where its last
        # move reached or stopped)
        self.grip_commands = {}
        for tool in tools:
            target = unwrapped.robot_targets[tool].gripper
            if target is None:
                closed = robot.width_cm(unwrapped, tool) < robot.OPEN_WIDTH_CM / 2
            else:
                opened, shut = self.grip_values[tool]
                closed = abs(float(target[0]) - shut) < abs(float(target[0]) - opened)
            self.grip_commands[tool] = self.grip_values[tool][1 if closed else 0]
        poses = {tool: self._measured_pose(tool) for tool in tools}
        self.turn_targets = {tool: rotation for tool, (_, rotation) in poses.items()}
        self.hold_positions = {tool: position for tool, (position, _) in poses.items()}
        self.observation: dict[str, Any] | None = None  # the observation of the last control step
        self.info: dict[str, Any] | None = None  # the info of the last control step
        # called with the observation of each control step but one that ended the episode (its frames are the next
        # world's: galaxea_dojo reset it in that step), while set (the env records its calls' videos with it)
        self.on_step: Callable[[dict[str, Any]], None] | None = None

    def move(self, action: dict[str, dict[str, float]]) -> str:
        """Carries out the model's ``action`` from the robot as it is now and returns "reached", "stopped" (an arm or a
        gripper stopped short) or "done" (the episode ended in it: galaxea_dojo reset the world in that control step,
        and nothing more is read of it). A positive change of the clock's time makes the action last at least that
        long, up to MAX_WAIT_S (time never goes back: a negative change waits for nothing)."""
        quantities = self.quantities()
        goals: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # the moved tools' goal poses
        grip_tools = []
        for side, tool in self.robot.TOOL_BY_SIDE.items():
            arm, gripper = self.robot.part_names(side)
            changes = {quantity: float(value) for quantity, value in action[arm].items()}
            if any(value != 0.0 for value in changes.values()):
                position, rotation = self.robot.pose_of_quantities(
                    {quantity: quantities[arm][quantity] + changes[quantity] for quantity in quantities[arm]}
                )
                # a turn the action asks for counts from the orientation the model read; otherwise the tool keeps the
                # one asked before: a press or a load turns the arm a little, and a goal from the orientation it reads
                # would keep that turn and add the next one
                if any(changes[quantity] != 0.0 for quantity in ("roll", "pitch", "yaw")):
                    self.turn_targets[tool] = rotation
                goals[tool] = (position, self.turn_targets[tool])
            width_change = float(action[gripper]["width"])
            if width_change != 0.0:  # all the way the width's change points: open for a positive one
                self.grip_commands[tool] = self.grip_values[tool][0 if width_change > 0.0 else 1]
                grip_tools.append(tool)

        # every moved tool's waypoints from where it is (the first): the next one each control step while the tool
        # keeps within the lead of the current one, so a blocked arm is never pressed far; the other tools hold (an
        # action that changes nothing still takes its control step)
        holds = {
            tool: (self.hold_positions[tool], self.turn_targets[tool]) for tool in self.slices if tool not in goals
        }
        starts = {tool: self._measured_pose(tool) for tool in goals}
        waypoints, waypoint_numbers = dict(starts), dict.fromkeys(goals, 0)
        waypoint_ns = {
            tool: max(
                1,
                math.ceil(
                    max(
                        float(np.linalg.norm(goal[0] - starts[tool][0])) / self.STEP_M,
                        Rotations.angle_between(starts[tool][1], goal[1]) / self.STEP_RAD,
                    )
                    - self.STEP_ROUNDING
                ),
            )
            for tool, goal in goals.items()
        }
        # per moved tool its least distances to its goal and the control steps since they last shrank; per set gripper
        # its width and the control steps it has been still
        least_distances, stall_step_ns = dict.fromkeys(goals, (math.inf, math.inf)), dict.fromkeys(goals, 0)
        wait_s = min(self.MAX_WAIT_S, max(0.0, float(action["clock"]["time"])))
        wait_step_n = math.ceil(wait_s / self.dt - self.STEP_ROUNDING)
        reached, stopped = set(), set()
        widths = {tool: self.robot.width_cm(self.env.unwrapped, tool) for tool in grip_tools}
        still_step_ns = dict.fromkeys(grip_tools, 0)

        # (every action takes at least one control step; a wait may outlast MAX_ACTION_STEP_N, its moves going on)
        for step_n in range(1, max(self.MAX_ACTION_STEP_N, wait_step_n) + 1):
            moving = [tool for tool in goals if tool not in reached | stopped]
            for tool in moving:
                position, rotation = self._measured_pose(tool)
                waypoint = waypoints[tool]
                if (
                    waypoint_numbers[tool] < waypoint_ns[tool]
                    and float(np.linalg.norm(position - waypoint[0])) <= self.LEAD_M
                    and Rotations.angle_between(rotation, waypoint[1]) <= self.LEAD_RAD
                ):
                    waypoint_numbers[tool] += 1
                    waypoints[tool] = self.interpolate(
                        starts[tool], goals[tool], waypoint_numbers[tool] / waypoint_ns[tool]
                    )
            if self._step({**holds, **{tool: waypoints[tool] for tool in moving}}):
                return "done"

            for tool in moving:
                position, rotation = self._measured_pose(tool)
                distance = float(np.linalg.norm(position - goals[tool][0]))
                angle = Rotations.angle_between(rotation, goals[tool][1])
                least_distance, least_angle = least_distances[tool]
                if distance <= self.POS_TOL_M and angle <= self.ROT_TOL_RAD:
                    reached.add(tool)
                    holds[tool] = goals[tool]
                    self.hold_positions[tool] = goals[tool][0]
                elif distance < least_distance - self.PROGRESS_M or angle < least_angle - self.PROGRESS_RAD:
                    stall_step_ns[tool] = 0
                else:
                    stall_step_ns[tool] += 1
                    if stall_step_ns[tool] >= self.STALL_STEP_N:  # it stops where it is, not pressing on
                        stopped.add(tool)
                        holds[tool] = (position, self.turn_targets[tool])
                        self.hold_positions[tool] = position
                least_distances[tool] = (min(least_distance, distance), min(least_angle, angle))

            for tool in grip_tools:
                width = self.robot.width_cm(self.env.unwrapped, tool)
                still_step_ns[tool] = still_step_ns[tool] + 1 if abs(width - widths[tool]) < self.GRIP_STILL_CM else 0
                widths[tool] = width
            grippers_done = all(still_step_ns[tool] >= self.GRIP_STILL_STEP_N for tool in grip_tools)
            if len(reached | stopped) == len(goals) and grippers_done and step_n >= wait_step_n:
                break
        else:  # out of steps short of the goals: stop there, not pressing on
            for tool in set(goals) - reached - stopped:
                stopped.add(tool)
                self.hold_positions[tool] = self._measured_pose(tool)[0]

        return "reached" if not stopped and grippers_done else "stopped"

    def quantities(self) -> dict[str, dict[str, float]]:
        """The robot's unrounded quantities as it is now, by part, and the clock's: the episode's time so far (its
        control steps, seconds)."""
        unwrapped, exact = self.env.unwrapped, {}
        for side, tool in self.robot.TOOL_BY_SIDE.items():
            arm, gripper = self.robot.part_names(side)
            exact[arm] = self.robot.quantities_of_pose(*self._measured_pose(tool))
            exact[gripper] = {"width": self.robot.width_cm(unwrapped, tool)}
        exact["clock"] = {"time": int(unwrapped.episode_length_buf[0]) * self.dt}

        return exact

    def _measured_pose(self, tool: str) -> tuple[np.ndarray, np.ndarray]:
        """The measured pose (position in metres, rotation matrix) of ``tool`` in the robot's POSE_FRAME."""
        position, rotation = self.env.unwrapped.robot_state.tool_pose(tool, frame=self.robot.POSE_FRAME)

        return position[0].double().cpu().numpy(), rotation[0].double().cpu().numpy()

    def _step(self, targets: dict[str, tuple[np.ndarray, np.ndarray]]) -> bool:
        """One control step toward every tool's target pose, its gripper at its command; returns whether the episode
        ended in it."""
        import torch

        row = np.zeros(self.low.shape[0])
        for tool, (position, rotation) in targets.items():
            position_part, orientation_part, gripper_part = self.slices[tool]
            if self.mode != "vel_eef":  # the tool pose
                row[position_part] = position
                row[orientation_part] = Rotations.matrix_to_axis_angle(rotation)
            else:  # the velocities that take the measured pose to the target in one control step, scaled into bounds
                measured_position, measured_rotation = self._measured_pose(tool)
                for part, velocity in (
                    (position_part, (position - measured_position) / self.dt),
                    (orientation_part, Rotations.matrix_to_axis_angle(rotation @ measured_rotation.T) / self.dt),
                ):
                    bound = np.where(velocity >= 0.0, self.high[part], -self.low[part])
                    row[part] = velocity / max(1.0, float(np.max(np.abs(velocity) / bound)))
            row[gripper_part] = self.grip_commands[tool]

        action = torch.as_tensor(row, dtype=torch.float32, device=self.device).reshape(1, -1)
        self.observation, _, terminated, truncated, self.info = self.env.step(action)
        ended = bool(terminated[0]) or bool(truncated[0])
        if not ended and self.on_step is not None:
            self.on_step(self.observation)

        return ended

    @staticmethod
    def interpolate(
        start: tuple[np.ndarray, np.ndarray], goal: tuple[np.ndarray, np.ndarray], t: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The pose a fraction ``t`` of the way from ``start`` to ``goal``, turning along the shorter arc."""
        turn = Rotations.matrix_to_axis_angle(goal[1] @ start[1].T)

        return start[0] + t * (goal[0] - start[0]), Rotations.axis_angle_to_matrix(t * turn) @ start[1]
