from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from pear.envs.robouniverse.panda import Panda, Rotations

# numpy only: the verl side imports this module through env.py (its env class's OUTCOMES); the backend it steps is the
# task's own, in the simulator process


class MotionController:
    """Moves a RoboUniverse task's Franka through one episode as the model's actions say, in the task's control steps,
    each one absolute joint-position target of 9 (the arm's 7 joints, then each finger's travel) through the task's
    backend. An action that changes the arm moves its tool point along a straight line from where it is to its goal
    (Panda's frame and tool point) at LINEAR_SPEED_M_S and ANGULAR_SPEED_RAD_S at most whatever the task's control rate,
    its joints solved by IK from the current joint targets each control step, until it reaches the goal or stops short;
    a width change sets both fingers' targets, and the action lasts at least its change of the clock's time (the robot
    holding still once its moves are done). The arm's joint targets carry an integral correction of gravity's sag
    (bias), as the suite's reference controllers' do, of each control step's error of the arm's own targets. Only the action's last control step renders (the task's render gate): after the
    moves, one more control step holds the targets with rendering on, and its frames are the turn's."""

    # how an action ended: its goals reached, the arm or the fingers stopped short of them, the episode's control
    # steps (the task's max_steps) used up in it
    OUTCOMES = ("reached", "stopped", "done")
    # the tool point's speed along an action's path at most, whatever the task's control rate (10-30 Hz): the suite's
    # reference controllers move their palm at about 0.1-0.2 m/s
    LINEAR_SPEED_M_S = 0.15
    ANGULAR_SPEED_RAD_S = 0.6
    # an arm joint's target moves at most this fast (Franka's own limits: 2.2-2.6 rad/s): near a singularity, where a
    # waypoint's IK would jump, the arm falls behind its path instead
    JOINT_SPEED_RAD_S = 1.5
    # the next waypoint is taken once the tool is within this of the current one: a blocked arm is never pressed
    # farther than this past where it is (must exceed steady-state PD gravity sag, measured up to ~3.8 cm in gate 7)
    LEAD_M = 0.06
    LEAD_RAD = 0.30
    POS_TOL_M = 0.005  # a goal's position is reached within this
    ROT_TOL_RAD = 0.03  # a goal's orientation is reached within this
    PROGRESS_M = 0.001  # the least a tool's distance to its goal must shrink to count as progress
    PROGRESS_RAD = 0.005  # the least a tool's angle to its goal must shrink to count as progress
    # the arm without progress this long is blocked (a contact) or out of reach: it stops where it is, its correction
    # back to the last free-space progress step (keeping learned gravity compensation while discarding stall windup)
    STALL_S = 0.5
    GRIP_STILL_M = 0.0005  # the jaw's opening changed less than this in a control step: the fingers are still
    GRIP_STILL_S = 0.2  # the fingers still this long have stopped: at their targets, or on an object
    MAX_MOVE_S = 8.0  # an action's moves at most (simulated seconds); a longer wait goes on holding
    # the longest wait of an action (its change of the clock's time, seconds): a call keeps within the env's
    # STEP_TIMEOUT_S, and a longer wait takes several actions
    MAX_WAIT_S = 30.0
    # integral gravity-sag correction per arm joint (bias += BIAS_GAIN * dt * (target - measured), clipped)
    BIAS_GAIN = 1.5
    BIAS_LIMIT_RAD = 0.20
    STEP_ROUNDING = 1e-9  # a span of a whole number of control steps up to float rounding takes that many

    def __init__(self, backend: Any, spec: dict[str, Any], observation: dict[str, Any], max_steps: int, gate: Path):
        for names in (spec["action"]["names"], spec["observation"]["joint_names"]):
            if tuple(names) != Panda.JOINTS:
                raise ValueError(f"a task of joints {names}, not the Franka's {Panda.JOINTS}")
        self.backend = backend  # the task's backend, reset
        self.dt = float(spec["timing"]["control_dt_s"])
        self.lower = np.asarray(spec["action"]["lower"], dtype=np.float64)  # the task's bounds of a joint target
        self.upper = np.asarray(spec["action"]["upper"], dtype=np.float64)
        self.max_steps = max_steps  # the episode's control steps (the task's max_steps)
        self.gate = gate  # the render gate's file: b"1" renders the control steps that follow, b"0" skips their frames
        self.observation = observation  # the backend's observation after the last control step

        # the targets, at the start where the reset left the robot: the arm's joints (an IK solution, before the
        # correction), the fingers', and the orientation the actions ask of the tool (where its last turn went)
        measured = self.measured()
        self.arm_target = measured[:7].copy()
        self.finger_targets = measured[7:].copy()
        self.bias = np.zeros(7)
        self.turn_target = Panda.tool_pose(measured[:7])[1]

    def measured(self) -> np.ndarray:
        """The robot's measured joints (Panda.JOINTS) after the last control step."""
        return np.asarray(self.observation["proprio"]["joint_position"], dtype=np.float64)

    def step_n(self) -> int:
        """The control steps of the episode so far."""
        return int(self.observation["step_index"])

    def quantities(self) -> dict[str, dict[str, float]]:
        """The robot's unrounded quantities as it is now, by part: the tool point's pose in the base frame (cm,
        fixed-axis roll, pitch and yaw), the jaw's opening (cm), the episode's time so far (its control steps,
        seconds), and the episode's finish (0 while it goes on)."""
        measured = self.measured()
        position, rotation = Panda.tool_pose(measured[:7])

        return {
            "arm": dict(
                zip(("x", "y", "z", "roll", "pitch", "yaw"), [*(100.0 * position), *Rotations.matrix_to_rpy(rotation)])
            ),
            "gripper": {"width": 100.0 * float(measured[7] + measured[8])},
            "clock": {"time": self.step_n() * self.dt},
            "episode": {"finish": 0.0},
        }

    def move(self, action: dict[str, dict[str, float]]) -> str:
        """Carries out the model's ``action`` from the robot as it is now and returns "reached", "stopped" (the arm or
        the fingers stopped short) or "done" (the episode's control steps ran out in it). A positive change of the
        clock's time makes the action last at least that long, up to MAX_WAIT_S (a negative one waits for nothing)."""
        steps_left = self.max_steps - self.step_n()
        if steps_left < 1:
            raise RuntimeError(f"the episode's {self.max_steps} control steps are used up")
        measured = self.measured()
        start = Panda.tool_pose(measured[:7])

        # the arm's goal: the measured pose changed by the action; a turn the action asks for counts from the
        # orientation the model read, otherwise the tool keeps the one asked before (a press or a load turns the arm a
        # little, and a goal from the orientation it reads would keep that turn)
        arm = {quantity: float(value) for quantity, value in action["arm"].items()}
        goal = waypoint_n = turn = None
        if any(value != 0.0 for value in arm.values()):
            if any(arm[quantity] != 0.0 for quantity in ("roll", "pitch", "yaw")):
                rpy = Rotations.matrix_to_rpy(start[1]) + np.array([arm["roll"], arm["pitch"], arm["yaw"]])
                self.turn_target = Rotations.rpy_to_matrix(rpy)
            goal = (start[0] + np.array([arm["x"], arm["y"], arm["z"]]) / 100.0, self.turn_target)
            turn = Rotations.matrix_to_axis_angle(goal[1] @ start[1].T)
            spans = (
                float(np.linalg.norm(goal[0] - start[0])) / (self.LINEAR_SPEED_M_S * self.dt),
                float(np.linalg.norm(turn)) / (self.ANGULAR_SPEED_RAD_S * self.dt),
            )
            waypoint_n = max(1, math.ceil(max(spans) - self.STEP_ROUNDING))
        # the jaw's opening: the measured one changed by the action, half of it each finger's target; applied once the
        # arm move ends so combined "reach + grasp" or "place + release" actions never close/open mid-transit
        width_change = float(action["gripper"]["width"]) / 100.0
        pending_fingers = None
        if width_change != 0.0:
            width = float(measured[7] + measured[8]) + width_change
            pending_fingers = np.clip(np.full(2, width / 2.0), self.lower[7:], self.upper[7:])

        wait_n = math.ceil(
            min(self.MAX_WAIT_S, max(0.0, float(action["clock"]["time"]))) / self.dt - self.STEP_ROUNDING
        )
        # the moves' control steps at most: the action's cap (a wait may outlast it), within the episode's steps but
        # one, its hold step's
        move_cap = min(max(math.ceil(self.MAX_MOVE_S / self.dt - self.STEP_ROUNDING), wait_n), steps_left - 1)
        bias_at_progress = self.bias.copy()
        arm_end = "reached" if goal is None else None
        if arm_end is not None and pending_fingers is not None:
            self.finger_targets, pending_fingers = pending_fingers, None
        grip_settled = width_change == 0.0
        waypoint_number, waypoint = 0, start
        least_distance = least_angle = math.inf
        stalled_s = still_s = 0.0
        width = float(measured[7] + measured[8])

        step_n = 0
        while not (arm_end is not None and grip_settled and step_n >= wait_n) and step_n < move_cap:
            if arm_end is None:  # the next waypoint once the tool keeps within the lead of the current one
                position, rotation = Panda.tool_pose(self.measured()[:7])
                if (
                    waypoint_number < waypoint_n
                    and float(np.linalg.norm(position - waypoint[0])) <= self.LEAD_M
                    and Rotations.angle_between(rotation, waypoint[1]) <= self.LEAD_RAD
                ):
                    waypoint_number += 1
                    fraction = waypoint_number / waypoint_n
                    waypoint = (
                        start[0] + fraction * (goal[0] - start[0]),
                        Rotations.axis_angle_to_matrix(fraction * turn) @ start[1],
                    )
                # the joint targets toward the waypoint, from where they are, at the joints' speed at most
                change = Panda.solve_ik(self.arm_target, *waypoint, self.lower[:7], self.upper[:7]) - self.arm_target
                largest = max(float(np.max(np.abs(change))), self.JOINT_SPEED_RAD_S * self.dt)
                self.arm_target = self.arm_target + change * (self.JOINT_SPEED_RAD_S * self.dt / largest)
            self._step(render=False)
            step_n += 1

            measured = self.measured()
            if arm_end is None:
                position, rotation = Panda.tool_pose(measured[:7])
                distance = float(np.linalg.norm(position - goal[0]))
                angle = Rotations.angle_between(rotation, goal[1])
                if waypoint_number == waypoint_n and distance <= self.POS_TOL_M and angle <= self.ROT_TOL_RAD:
                    arm_end = "reached"
                elif distance < least_distance - self.PROGRESS_M or angle < least_angle - self.PROGRESS_RAD:
                    stalled_s = 0.0
                    bias_at_progress = self.bias.copy()
                else:
                    stalled_s += self.dt
                    if stalled_s >= self.STALL_S - self.STEP_ROUNDING:
                        arm_end = "stopped"
                        self._stop(measured, bias_at_progress)
                least_distance, least_angle = min(least_distance, distance), min(least_angle, angle)
                if arm_end is not None and pending_fingers is not None:
                    self.finger_targets, pending_fingers = pending_fingers, None
                    still_s = 0.0
                    width = float(measured[7] + measured[8])
            elif not grip_settled:
                still_s = (
                    still_s + self.dt if abs(float(measured[7] + measured[8]) - width) < self.GRIP_STILL_M else 0.0
                )
                width = float(measured[7] + measured[8])
                grip_settled = still_s >= self.GRIP_STILL_S - self.STEP_ROUNDING
        if arm_end is None:  # out of steps short of the goal: it stops there, not pressing on
            arm_end = "stopped"
            self._stop(self.measured(), bias_at_progress)

        self._step(render=True)  # the hold step: the targets as they are, its frames the turn's
        if self.step_n() >= self.max_steps:
            return "done"

        return "reached" if arm_end == "reached" and grip_settled else "stopped"

    def _stop(self, measured: np.ndarray, bias: np.ndarray) -> None:
        """Holds the arm where it is (``measured``, its joints) with the correction ``bias`` from last progress."""
        self.arm_target = measured[:7].copy()
        self.bias = bias.copy()

    def _step(self, render: bool) -> None:
        """One control step of the task: the arm's joint targets with the correction, the fingers' targets, all within
        the task's bounds (``render``: whether its frames are rendered); then the correction integrates the error the
        step left of the arm's targets."""
        target = np.clip(np.concatenate([self.arm_target + self.bias, self.finger_targets]), self.lower, self.upper)
        self.gate.write_bytes(b"1" if render else b"0")
        self.observation = self.backend.step(target)
        error = self.arm_target - self.measured()[:7]
        self.bias = np.clip(
            self.bias + self.BIAS_GAIN * self.dt * error, -self.BIAS_LIMIT_RAD, self.BIAS_LIMIT_RAD
        )
