from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

# numpy only: the verl side imports this module through env.py and controller.py (the env class's SCHEMA and OUTCOMES)


class Rotations:
    """The rotation conversions of the controller and the env: fixed-axis roll, pitch, yaw (REP 103) and axis-angle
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
    def matrix_to_rpy(cls, rotation: np.ndarray) -> np.ndarray:
        """The inverse of rpy_to_matrix: at pitch +-90 degrees roll and yaw turn about one axis, and yaw takes it."""
        sp = min(1.0, max(-1.0, -float(rotation[2, 0])))
        if abs(sp) < 1.0 - cls.GIMBAL_LOCK_TOL:
            return np.array(
                [
                    math.atan2(rotation[2, 1], rotation[2, 2]),
                    math.asin(sp),
                    math.atan2(rotation[1, 0], rotation[0, 0]),
                ]
            )

        return np.array([0.0, math.asin(sp), math.atan2(-rotation[0, 1], rotation[1, 1])])

    @classmethod
    def matrix_to_axis_angle(cls, rotation: np.ndarray) -> np.ndarray:
        """The axis-angle vector (the axis times the angle, in [0, pi]) of a rotation matrix."""
        angle = math.acos(min(1.0, max(-1.0, (float(np.trace(rotation)) - 1.0) / 2.0)))
        if angle < cls.SMALL_ANGLE_RAD:
            return np.zeros(3)
        if angle > math.pi - cls.HALF_TURN_TOL_RAD:  # sin(angle) is ~0: the axis from R + R^T = 2 a a^T (+ ...)
            axis = np.sqrt(np.clip((np.diag(rotation) + 1.0) / 2.0, 0.0, None))
            i = int(np.argmax(axis))
            signs = np.sign(rotation[i] + rotation[:, i])
            signs[i] = 1.0
            return axis * signs * angle

        axis = np.array(
            [rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]]
        ) / (2.0 * math.sin(angle))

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


class Panda:
    """The Franka Panda's arm as RoboUniverse's Franka tasks build it (Isaac Sim 5.1's franka.usd): its forward
    kinematics, geometric Jacobian and damped-least-squares inverse kinematics in numpy, in the frame of its base link
    (panda_link0). Its tool point is midway between the fingertips: the panda_hand frame moved TCP_M along its z."""

    # the arm's joints, then its two fingers' (prismatic, metres: the jaw's opening is their sum), the order of a
    # task's 9-D joint-position action and of its measured joints
    ARM_JOINTS = tuple(f"panda_joint{number}" for number in range(1, 8))
    FINGER_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")
    JOINTS = (*ARM_JOINTS, *FINGER_JOINTS)
    # Franka's kinematic parameters (Craig's modified Denavit-Hartenberg), a row per arm joint: a (m), d (m), alpha
    # (rad); joint i's frame is Rx(alpha) Tx(a) Rz(q_i) Tz(d) from joint i-1's, and it turns about its z
    DH = (
        (0.0, 0.333, 0.0),
        (0.0, 0.0, -math.pi / 2),
        (0.0, 0.316, math.pi / 2),
        (0.0825, 0.0, math.pi / 2),
        (-0.0825, 0.384, -math.pi / 2),
        (0.0, 0.0, math.pi / 2),
        (0.088, 0.0, math.pi / 2),
    )
    FLANGE_M = 0.107  # the flange (panda_link8) along joint 7's z
    HAND_YAW_RAD = -math.pi / 4  # the hand (panda_hand) about the flange's z
    TCP_M = 0.1034  # the tool point along the hand's z: midway between the fingertips
    # the damped-least-squares solve (solve_ik): its damping (metres and radians alike), its iterations at most, the
    # residual at which it stops, and the largest joint change of one iteration
    IK_DAMPING = 0.02
    IK_MAX_ITERATIONS = 30
    IK_POS_TOL_M = 1e-4
    IK_ROT_TOL_RAD = 1e-3
    IK_MAX_STEP_RAD = 0.2

    @classmethod
    def frames(cls, q: Sequence[float]) -> list[np.ndarray]:
        """The homogeneous transforms in the base frame of the arm's joints 1-7 (each joint turning about its z) and
        of the tool point, for the arm's joint positions ``q`` (7, radians)."""
        frame, frames = np.eye(4), []
        for (a, d, alpha), angle in zip(cls.DH, q, strict=True):
            ca, sa, cq, sq = math.cos(alpha), math.sin(alpha), math.cos(angle), math.sin(angle)
            frame = frame @ np.array(
                [
                    [cq, -sq, 0.0, a],
                    [sq * ca, cq * ca, -sa, -d * sa],
                    [sq * sa, cq * sa, ca, d * ca],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            frames.append(frame)
        ch, sh = math.cos(cls.HAND_YAW_RAD), math.sin(cls.HAND_YAW_RAD)
        tool = np.array(
            [[ch, -sh, 0.0, 0.0], [sh, ch, 0.0, 0.0], [0.0, 0.0, 1.0, cls.FLANGE_M + cls.TCP_M], [0.0, 0.0, 0.0, 1.0]]
        )

        return [*frames, frame @ tool]

    @classmethod
    def tool_pose(cls, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """The tool point's position (metres) and rotation matrix in the base frame for the arm's joints ``q``."""
        tool = cls.frames(q)[-1]

        return tool[:3, 3].copy(), tool[:3, :3].copy()

    @classmethod
    def jacobian(cls, q: Sequence[float]) -> np.ndarray:
        """The tool point's geometric Jacobian (6 x 7: its linear velocity over its angular velocity, both in the base
        frame) at the arm's joints ``q``."""
        return cls._jacobian(cls.frames(q))

    @staticmethod
    def _jacobian(frames: list[np.ndarray]) -> np.ndarray:
        """The Jacobian of the joints' and the tool point's ``frames`` (frames)."""
        *joints, tool = frames
        columns = [np.concatenate([np.cross(j[:3, 2], tool[:3, 3] - j[:3, 3]), j[:3, 2]]) for j in joints]

        return np.stack(columns, axis=1)

    @classmethod
    def solve_ik(
        cls, q: Sequence[float], position: np.ndarray, rotation: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> np.ndarray:
        """The arm's joints (7) that put the tool point at ``position`` (metres) with ``rotation`` in the base frame,
        by damped least squares from the joints ``q``, each within its ``lower`` and ``upper`` limit: the nearest it
        gets in IK_MAX_ITERATIONS when the pose is out of reach."""
        q = np.clip(np.asarray(q, dtype=np.float64), lower, upper)
        damping = cls.IK_DAMPING**2 * np.eye(6)
        for _ in range(cls.IK_MAX_ITERATIONS):
            frames = cls.frames(q)
            tool = frames[-1]
            error = np.concatenate([position - tool[:3, 3], Rotations.matrix_to_axis_angle(rotation @ tool[:3, :3].T)])
            if np.linalg.norm(error[:3]) <= cls.IK_POS_TOL_M and np.linalg.norm(error[3:]) <= cls.IK_ROT_TOL_RAD:
                break
            jacobian = cls._jacobian(frames)
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping, error)
            step *= min(1.0, cls.IK_MAX_STEP_RAD / max(float(np.max(np.abs(step))), 1e-12))
            q = np.clip(q + step, lower, upper)

        return q
