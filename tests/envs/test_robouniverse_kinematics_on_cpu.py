import math

import numpy as np
import pytest

from pear.envs.robouniverse.panda import Panda, Rotations

# the bounds of a Franka task's arm joint targets (000095_rotate_twist's env_spec.json, Franka's documented limits)
LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
READY = np.array([0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4])  # libfranka's


def random_configurations(n: int, seed: int) -> np.ndarray:
    """``n`` arm configurations within the joints' limits, away from them by 0.2 rad."""
    return np.random.default_rng(seed).uniform(LOWER + 0.2, UPPER - 0.2, size=(n, 7))


def test_the_tool_point_of_the_zero_configuration_is_below_the_flange_on_the_vertical_arm():
    position, rotation = Panda.tool_pose(np.zeros(7))

    # the arm straight up (0.333 + 0.316 + 0.384 m), joint 7's 8.8 cm forward, the flange (10.7 cm) and the tool point
    # (10.34 cm) down from it
    assert position == pytest.approx([0.088, 0.0, 1.033 - 0.107 - 0.1034], abs=1e-9)
    # pointing down, the hand turned 45 degrees about the flange's axis: x and y of the hand between the base's
    assert rotation[:, 2] == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)
    assert rotation[:, 0] == pytest.approx([math.sqrt(0.5), math.sqrt(0.5), 0.0], abs=1e-9)


def test_the_ready_configuration_points_the_gripper_straight_down_in_front_of_the_base():
    position, rotation = Panda.tool_pose(READY)

    # libfranka's end effector (the hand's tool point) at its ready pose
    assert position == pytest.approx([0.3069, 0.0, 0.4867], abs=5e-4)
    assert rotation == pytest.approx(np.diag([1.0, -1.0, -1.0]), abs=1e-9)
    assert Rotations.matrix_to_rpy(rotation) == pytest.approx([math.pi, 0.0, 0.0], abs=1e-9)


def test_the_jacobian_is_the_tool_point_s_motion_per_joint():
    for q in random_configurations(5, seed=0):
        position, rotation = Panda.tool_pose(q)
        numerical = np.zeros((6, 7))
        for joint in range(7):
            moved = q.copy()
            moved[joint] += 1e-7
            moved_position, moved_rotation = Panda.tool_pose(moved)
            numerical[:3, joint] = (moved_position - position) / 1e-7
            numerical[3:, joint] = Rotations.matrix_to_axis_angle(moved_rotation @ rotation.T) / 1e-7

        assert np.abs(Panda.jacobian(q) - numerical).max() < 1e-5


def test_ik_finds_the_joints_of_a_pose_from_nearby_joints():
    for q in random_configurations(20, seed=1):
        position, rotation = Panda.tool_pose(q)
        start = np.clip(q + np.random.default_rng(2).uniform(-0.05, 0.05, 7), LOWER, UPPER)

        solved = Panda.solve_ik(start, position, rotation, LOWER, UPPER)

        reached_position, reached_rotation = Panda.tool_pose(solved)
        assert np.linalg.norm(reached_position - position) <= Panda.IK_POS_TOL_M
        assert Rotations.angle_between(reached_rotation, rotation) <= Panda.IK_ROT_TOL_RAD


def test_ik_keeps_every_joint_within_its_limits_and_gets_as_near_as_it_can_to_a_pose_out_of_reach():
    position, rotation = Panda.tool_pose(READY)
    far = position + np.array([1.5, 0.0, 0.0])  # beyond the arm's 0.855 m reach

    solved = Panda.solve_ik(READY, far, rotation, LOWER, UPPER)

    assert np.all(solved >= LOWER) and np.all(solved <= UPPER)
    assert Panda.tool_pose(solved)[0][0] > position[0] + 0.2  # stretched out toward it


def test_ik_on_a_limit_holds_the_joint_there():
    upper = UPPER.copy()
    upper[0] = 0.0  # joint 1 may not turn left
    position, rotation = Panda.tool_pose(READY)
    left = position + np.array([0.0, 0.2, 0.0])

    solved = Panda.solve_ik(READY, left, rotation, LOWER, upper)

    assert solved[0] <= 0.0


@pytest.mark.parametrize("rpy", [(0.3, -0.4, 2.0), (math.pi, 0.0, -0.5), (-2.9, 1.2, 0.1)])
def test_rpy_and_axis_angle_round_trip(rpy):
    rotation = Rotations.rpy_to_matrix(rpy)

    assert Rotations.matrix_to_rpy(rotation) == pytest.approx(rpy, abs=1e-9)
    assert Rotations.axis_angle_to_matrix(Rotations.matrix_to_axis_angle(rotation)) == pytest.approx(rotation, abs=1e-9)


def test_a_half_turn_s_axis_angle_round_trips():
    rotation = Rotations.rpy_to_matrix([math.pi, 0.0, 0.0])

    assert Rotations.axis_angle_to_matrix(Rotations.matrix_to_axis_angle(rotation)) == pytest.approx(rotation, abs=1e-9)
