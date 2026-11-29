from __future__ import annotations

import math

import numpy as np
import pytest

from pear.envs.robouniverse.controller import MotionController
from pear.envs.robouniverse.panda import Panda, Rotations

LOWER = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973, 0.0, 0.0]
UPPER = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973, 0.04, 0.04]
READY = [0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4]  # pointing down at (30.7, 0, 48.7)
STILL = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}


def spec(control_dt: float) -> dict:
    """A Franka task's env_spec.json as the controller reads it."""
    return {
        "timing": {"control_dt_s": control_dt},
        "action": {"names": list(Panda.JOINTS), "lower": LOWER, "upper": UPPER},
        "observation": {"joint_names": list(Panda.JOINTS)},
    }


def action(width: float = 0.0, time: float = 0.0, **arm: float) -> dict:
    return {"arm": {**STILL, **arm}, "gripper": {"width": width}, "clock": {"time": time}, "episode": {"finish": 0.0}}


class Backend:
    """A task's backend of a kinematic Franka: each control step the joints go ``follow`` of the way to their targets,
    the arm's sagging by ``sag`` (rad, gravity under a position drive), its tool point never below ``floor_z`` (m: the
    joints stay where they were) and each finger's travel never below ``finger_floor`` (m: an object between the
    fingers). It refuses a target out of the task's bounds, as the tasks do, and records each step's target and what
    the render gate said."""

    def __init__(self, gate, follow=1.0, sag=None, floor_z=-math.inf, finger_floor=0.0, fingers=0.04) -> None:
        self.gate, self.follow, self.floor_z, self.finger_floor = gate, follow, floor_z, finger_floor
        self.sag = np.zeros(7) if sag is None else np.asarray(sag)
        self.q = np.array([*READY, fingers, fingers])
        self.index = 0
        self.targets: list[np.ndarray] = []
        self.renders: list[bool] = []

    def observation(self) -> dict:
        frame = np.zeros((4, 4, 3), np.uint8)
        return {"step_index": self.index, "proprio": {"joint_position": self.q.copy()}, "rgb": {"external": frame}}

    def step(self, target):
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (9,) or np.any(target < LOWER) or np.any(target > UPPER):
            raise ValueError("Action outside joint target bounds")
        self.targets.append(target)
        self.renders.append(self.gate.read_bytes() == b"1")
        q = self.q + self.follow * (target - self.q)
        q[:7] -= self.follow * self.sag
        q[7:] = np.maximum(q[7:], self.finger_floor)
        if Panda.tool_pose(q[:7])[0][2] >= self.floor_z:
            self.q[:7] = q[:7]
        self.q[7:] = q[7:]
        self.index += 1
        return self.observation()


@pytest.fixture
def gate(tmp_path):
    path = tmp_path / "render_gate"
    path.write_bytes(b"1")
    return path


def controller(backend: Backend, control_dt: float = 0.05, max_steps: int = 3000) -> MotionController:
    return MotionController(backend, spec(control_dt), backend.observation(), max_steps, backend.gate)


def tool(backend: Backend) -> tuple[np.ndarray, np.ndarray]:
    return Panda.tool_pose(backend.q[:7])


def test_a_move_goes_to_the_measured_pose_changed_by_the_action_and_renders_its_last_control_step_alone(gate):
    backend = Backend(gate)
    motion = controller(backend)
    start = tool(backend)

    outcome = motion.move(action(x=10.0, y=-5.0, z=-8.0))

    position, rotation = tool(backend)
    assert outcome == "reached"
    assert np.linalg.norm(position - (start[0] + [0.10, -0.05, -0.08])) <= MotionController.POS_TOL_M
    assert Rotations.angle_between(rotation, start[1]) <= MotionController.ROT_TOL_RAD
    # the moves' steps skip their frames; one more step holds the targets and renders the turn's frames
    assert backend.renders[-1] and not any(backend.renders[:-1])
    assert backend.targets[-1] == pytest.approx(backend.targets[-2])
    assert motion.quantities()["arm"]["x"] == pytest.approx(100 * position[0])


@pytest.mark.parametrize("control_dt", [1 / 10, 1 / 20])
def test_the_tool_moves_at_its_speed_whatever_the_task_s_control_rate(gate, control_dt):
    backend = Backend(gate)
    motion = controller(backend, control_dt)

    motion.move(action(x=-15.0))

    positions = [Panda.tool_pose(target[:7])[0] for target in backend.targets]
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    assert steps.max() <= MotionController.LINEAR_SPEED_M_S * control_dt + 2 * Panda.IK_POS_TOL_M
    # 15 cm at 15 cm/s: about a second, its steps at the task's rate
    assert len(backend.targets) * control_dt == pytest.approx(1.0, abs=3 * control_dt)


def test_a_turn_turns_at_its_angular_speed_about_the_tool_point(gate):
    backend = Backend(gate)
    motion = controller(backend)
    start = tool(backend)

    outcome = motion.move(action(yaw=0.6))

    position, rotation = tool(backend)
    assert outcome == "reached" and np.linalg.norm(position - start[0]) <= MotionController.POS_TOL_M
    assert Rotations.matrix_to_rpy(rotation)[2] == pytest.approx(0.6, abs=MotionController.ROT_TOL_RAD)
    assert len(backend.targets) >= round(1.0 / 0.05)  # 0.6 rad at 0.6 rad/s


def test_the_joint_targets_move_at_the_joints_speed_at_most_and_catch_up_with_the_path(gate, monkeypatch):
    monkeypatch.setattr(MotionController, "JOINT_SPEED_RAD_S", 0.2)  # slower than the path needs
    backend = Backend(gate)
    motion = controller(backend)
    start = tool(backend)

    outcome = motion.move(action(yaw=0.5))

    changes = np.abs(np.diff([target[:7] for target in backend.targets], axis=0)).max(axis=1)
    assert changes.max() <= 0.2 * 0.05 + 1e-9
    assert outcome == "reached"
    assert Rotations.angle_between(tool(backend)[1], Rotations.rpy_to_matrix([math.pi, 0.0, 0.5])) <= 0.03
    assert np.linalg.norm(tool(backend)[0] - start[0]) <= MotionController.POS_TOL_M


def test_the_integral_correction_takes_out_gravity_s_sag(gate):
    # ~4 cm gravity sag (larger than 3 cm) converges without deadlocking LEAD_M and settles onto sag
    sag = np.array([0.0, 0.05, 0.0, -0.03, 0.0, 0.015, 0.0])
    backend = Backend(gate, follow=0.5, sag=sag)
    motion = controller(backend)
    start = tool(backend)

    outcome = motion.move(action(z=-10.0))
    assert outcome == "reached"
    assert np.linalg.norm(tool(backend)[0] - (start[0] + [0.0, 0.0, -0.10])) <= MotionController.POS_TOL_M

    # holding settles any moving-lag transient straight onto steady-state gravity sag
    assert motion.move(action(time=2.0)) == "reached"
    assert motion.bias == pytest.approx(sag, abs=2e-3)
    assert np.all(np.abs(motion.bias) <= MotionController.BIAS_LIMIT_RAD)


def test_an_arm_blocked_short_of_its_goal_stops_where_it_is_without_pressing_on(gate):
    floor = Panda.tool_pose(READY)[0][2] - 0.05  # a table 5 cm below the tool point
    backend = Backend(gate, floor_z=floor)
    motion = controller(backend)

    outcome = motion.move(action(z=-10.0))

    assert outcome == "stopped"
    assert tool(backend)[0][2] >= floor and tool(backend)[0][2] < floor + 0.01
    # pressed at most a waypoint past the lead, which the correction integrates for STALL_S, and held where
    # it stopped without retaining stall windup
    pressed = [Panda.tool_pose(target[:7])[0][2] for target in backend.targets]
    reach = MotionController.LEAD_M + MotionController.LINEAR_SPEED_M_S * 0.05
    assert min(pressed) >= floor - reach * (1 + MotionController.BIAS_GAIN * MotionController.STALL_S) - 0.01
    assert backend.targets[-1][:7] == pytest.approx(backend.q[:7], abs=1e-3)
    # the stall decided it: about STALL_S after the arm reached the table
    assert len(backend.targets) < round(
        (0.05 / MotionController.LINEAR_SPEED_M_S + 2 * MotionController.STALL_S) / 0.05
    )


def test_a_width_change_sets_both_fingers_to_the_new_opening(gate):
    backend = Backend(gate, fingers=0.015)  # 3 cm open
    motion = controller(backend)

    outcome = motion.move(action(width=2.0))

    assert outcome == "reached"
    assert backend.targets[-1][7:] == pytest.approx([0.025, 0.025])
    assert motion.quantities()["gripper"]["width"] == pytest.approx(5.0)


def test_a_combined_arm_and_gripper_action_finishes_moving_before_closing(gate):
    backend = Backend(gate, fingers=0.04)  # 8 cm open
    motion = controller(backend)
    start = tool(backend)

    outcome = motion.move(action(z=-10.0, width=-8.0))

    assert outcome == "reached"
    assert np.linalg.norm(tool(backend)[0] - (start[0] + [0.0, 0.0, -0.10])) <= MotionController.POS_TOL_M
    assert motion.quantities()["gripper"]["width"] == pytest.approx(0.0)
    # first control steps move the arm with fingers still fully open; fingers only close once arm arrives
    assert backend.targets[0][7:] == pytest.approx([0.04, 0.04])
    assert backend.targets[-1][7:] == pytest.approx([0.0, 0.0])


def test_a_closing_stops_where_an_object_stops_the_fingers_and_never_targets_past_their_bounds(gate):
    backend = Backend(gate, finger_floor=0.012)  # an object 2.4 cm wide
    motion = controller(backend)

    outcome = motion.move(action(width=-20.0))

    assert outcome == "reached"
    assert backend.targets[-1][7:] == pytest.approx([0.0, 0.0])  # clipped to the bounds: pressing on the object
    assert motion.quantities()["gripper"]["width"] == pytest.approx(2.4)
    assert motion.move(action(width=20.0)) == "reached" and backend.targets[-1][7:] == pytest.approx([0.04, 0.04])


def test_an_action_lasts_at_least_its_wait_and_at_most_its_cap_of_it(gate):
    backend = Backend(gate)
    motion = controller(backend, 1 / 20)

    motion.move(action(time=1.0))
    assert len(backend.targets) == 20 + 1  # its wait, then the hold step

    backend.targets.clear()
    motion.move(action(time=1000.0))
    assert len(backend.targets) == round(MotionController.MAX_WAIT_S * 20) + 1

    backend.targets.clear()
    assert motion.move(action(time=-5.0)) == "reached" and len(backend.targets) == 1  # the hold step alone


def test_a_move_that_uses_up_the_episode_s_control_steps_ends_it(gate):
    backend = Backend(gate)
    motion = controller(backend, max_steps=10)

    outcome = motion.move(action(x=20.0))

    assert outcome == "done" and backend.index == 10 and backend.renders[-1]


def test_an_action_without_a_turn_keeps_the_orientation_asked_before(gate):
    backend = Backend(gate)
    motion = controller(backend)
    motion.move(action(yaw=0.3))
    asked = motion.turn_target.copy()
    backend.q[6] += 0.05  # a contact turned the hand a little

    motion.move(action(z=-3.0))

    assert Rotations.angle_between(tool(backend)[1], asked) <= MotionController.ROT_TOL_RAD


def test_every_target_keeps_within_the_task_s_bounds_at_a_joint_s_limit(gate):
    backend = Backend(gate)
    backend.q[3] = UPPER[3]  # the elbow at its limit
    motion = controller(backend)

    motion.move(action(x=20.0, z=20.0))  # the backend refuses a target out of bounds

    assert all(np.all(target >= LOWER) and np.all(target <= UPPER) for target in backend.targets)


def test_a_task_of_another_robot_is_refused(gate):
    task = spec(0.05)
    task["action"]["names"] = [*Panda.ARM_JOINTS, "panda_finger_joint1"]

    with pytest.raises(ValueError, match="not the Franka's"):
        MotionController(Backend(gate), task, Backend(gate).observation(), 100, gate)
