from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pear.envs.galaxea_dojo.controller import Rotations

# numpy only: the verl side imports this module through env.py (its env classes' SCHEMA); the methods that read the
# simulator take galaxea_dojo's env, in the simulator process


class GalaxeaDojoRobot:
    """What PEAR knows of one of galaxea_dojo's robots, past what its action layout says: its parts as the model reads
    them, the frame of their quantities, its grippers' widths and its cameras, with the facts the model is told of
    them."""

    TYPE: str  # galaxea_dojo's robot_type
    # the robot's tools (galaxea_dojo's names) by the side its parts are named after ("" for a robot of one arm)
    TOOL_BY_SIDE: dict[str, str]
    # the parts and the quantities an action sets: the robot's, then the clock (MotionController: an action lasts at
    # least its change of the time)
    SCHEMA: dict[str, tuple[str, ...]]
    CLOCK_SCHEMA = {"clock": ("time",)}
    POSE_FRAME: str  # the frame of its tool poses in its tool-pose and velocity actions (RobotBinding.tool_pose)
    # whether its velocity action (vel_eef) steps from the measured tool pose: one that integrates its orientation
    # target takes the tool-pose action only
    EEF_FROM_MEASURED_POSE: bool
    OPEN_WIDTH_CM: float  # a gripper's width when open
    CAMERA_NAME_BY_KEY: dict[str, str]  # its cameras' frames in a task's observation -> the names the model reads
    DECIMAL_N_BY_QUANTITY = {"x": 1, "y": 1, "z": 1, "roll": 2, "pitch": 2, "yaw": 2, "width": 1, "time": 1}
    # the facts of the model's ENVIRONMENT section: {cameras} takes a line per camera of the episode, {time_limit} the
    # task's time limit (seconds) and {max_wait} the longest wait of an action
    PROMPT_PATH: Path
    CAMERA_PROMPTS: dict[str, str]  # per camera name its line of the prompt

    @staticmethod
    def part_names(side: str) -> tuple[str, str]:
        """The names of the arm and the gripper of ``side``."""
        return (f"{side}_arm", f"{side}_gripper") if side else ("arm", "gripper")

    @classmethod
    def quantities_of_pose(cls, position: np.ndarray, rotation: np.ndarray) -> dict[str, float]:
        """An arm's unrounded quantities of a tool pose (metres, rotation matrix) in POSE_FRAME."""
        raise NotImplementedError

    @classmethod
    def pose_of_quantities(cls, values: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """The tool pose (metres, rotation matrix) in POSE_FRAME of an arm's quantities."""
        raise NotImplementedError

    @classmethod
    def width_cm(cls, env: Any, tool: str) -> float:
        """The measured width of ``tool``'s gripper in galaxea_dojo's env ``env`` (its one world)."""
        raise NotImplementedError

    @classmethod
    def state_of_quantities(cls, exact: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        """The quantities as the model reads them: rounded to DECIMAL_N_BY_QUANTITY, a value that rounds to zero as 0.0
        (never -0.0)."""
        return {
            part: {
                quantity: round(float(v), cls.DECIMAL_N_BY_QUANTITY[quantity]) + 0.0 for quantity, v in values.items()
            }
            for part, values in exact.items()
        }

    @classmethod
    def environment_prompt(cls, cameras: list[str], time_limit_s: float, max_wait_s: float) -> str:
        """The facts of the model's ENVIRONMENT section for an episode with ``cameras`` and a time limit of
        ``time_limit_s`` seconds, an action waiting at most ``max_wait_s``."""
        values = {
            "{cameras}": "\n".join(cls.CAMERA_PROMPTS[camera] for camera in cameras),
            "{time_limit}": f"{time_limit_s:g}",
            "{max_wait}": f"{max_wait_s:g}",
        }
        prompt = cls.PROMPT_PATH.read_text().strip()
        for placeholder, value in values.items():
            prompt = prompt.replace(placeholder, value)

        return prompt


class FrankaRobot(GalaxeaDojoRobot):
    """galaxea_dojo's Franka with a Robotiq 2F-85 (franka_robotiq): its one tool, the pinch point midway between the
    finger pads, in the robot's base frame, whose rotation is the gripper's (z where it points, the fingers pinching
    along y)."""

    TYPE = "franka_robotiq"
    TOOL_BY_SIDE = {"": "pinch"}
    SCHEMA = {"arm": ("x", "y", "z", "roll", "pitch", "yaw"), "gripper": ("width",), **GalaxeaDojoRobot.CLOCK_SCHEMA}
    POSE_FRAME = "base"
    EEF_FROM_MEASURED_POSE = True  # its vel_eef action is one IK step from the measured pose (FrankaRelativeMotion)
    PAD_BODIES = ("left_pad", "right_pad")  # the finger pads' bodies
    PAD_GAP_CLOSED_M = 0.015  # the pad bodies' distance with the fingers closed on nothing: a width of 0
    OPEN_WIDTH_CM = 8.4
    CAMERA_NAME_BY_KEY = {"rgb": "over_shoulder", "wrist_rgb": "wrist"}
    PROMPT_PATH = Path(__file__).with_name("environment_prompt_franka.md")
    CAMERA_PROMPTS = {
        "over_shoulder": "- over_shoulder: fixed behind the robot on its right, looking forward, to the left and down "
        "across the table; +x points toward the upper right of the image and +y toward its upper left.",
        "wrist": "- wrist: on the gripper, behind the fingers and to their right, looking down past them; with the "
        "gripper pointing down at yaw 0, +x points toward the bottom of the image and +y toward its right.",
    }

    @classmethod
    def quantities_of_pose(cls, position: np.ndarray, rotation: np.ndarray) -> dict[str, float]:
        return dict(zip(cls.SCHEMA["arm"], [*(100.0 * position), *Rotations.matrix_to_rpy(rotation)]))

    @classmethod
    def pose_of_quantities(cls, values: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        position = np.array([values["x"], values["y"], values["z"]]) / 100.0

        return position, Rotations.rpy_to_matrix([values["roll"], values["pitch"], values["yaw"]])

    @classmethod
    def width_cm(cls, env: Any, tool: str) -> float:
        robot = env.scene["robot"]
        names = list(robot.body_names)
        positions = robot.data.body_link_pose_w.torch[0, :, :3]
        left, right = (positions[names.index(name)] for name in cls.PAD_BODIES)

        return 100.0 * max(0.0, float((left - right).norm()) - cls.PAD_GAP_CLOSED_M)


class ArxX5Robot(GalaxeaDojoRobot):
    """galaxea_dojo's two ARX X5 arms (arx_x5, its RoboDojo tasks'): per arm its tool point midway between the finger
    pads, read in a robot frame of x forward, y left and z up whose origin is midway between the arms' bases."""

    TYPE = "arx_x5"
    TOOL_BY_SIDE = {"left": "left", "right": "right"}
    SCHEMA = {
        "left_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
        "right_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
        "left_gripper": ("width",),
        "right_gripper": ("width",),
        **GalaxeaDojoRobot.CLOCK_SCHEMA,
    }
    POSE_FRAME = "environment"
    EEF_FROM_MEASURED_POSE = False  # its velocity action integrates its orientation target
    # takes the environment's vectors to the robot frame's: its x (forward) is the environment's +y, its y (left) -x
    ENV_TO_ROBOT = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    # the robot frame's origin in robot axes: midway between the arms' bases (galaxea_dojo's DEFAULT_X5_MOUNTS)
    ORIGIN_CM = np.array([-45.0, 0.0, 76.5])
    # the gripper frame's axes in the tool's (link6's): x the fingers' closing direction, z against where it points
    GRIPPER_FRAME = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    OPEN_WIDTH_CM = 8.8
    CAMERA_NAME_BY_KEY = {"cam_head": "head", "cam_left_wrist": "left_wrist", "cam_right_wrist": "right_wrist"}
    PROMPT_PATH = Path(__file__).with_name("environment_prompt_arx.md")
    CAMERA_PROMPTS = {
        "head": "- head: fixed above the robot, looking forward and down. Up in the image is +x (farther from the "
        "robot), left is +y.",
        "left_wrist": "- left_wrist: on the left gripper, looking along its fingers, which show at the left and right "
        "edges of the image. With the gripper pointing straight down at yaw 1.57, up in the image is +x and left is "
        "+y.",
        "right_wrist": "- right_wrist: the same on the right gripper.",
    }

    @classmethod
    def quantities_of_pose(cls, position: np.ndarray, rotation: np.ndarray) -> dict[str, float]:
        xyz = cls.ENV_TO_ROBOT @ position * 100.0 - cls.ORIGIN_CM
        frame = cls.ENV_TO_ROBOT @ rotation @ cls.GRIPPER_FRAME

        return dict(zip(cls.SCHEMA["left_arm"], [*xyz, *Rotations.matrix_to_rpy(frame)]))

    @classmethod
    def pose_of_quantities(cls, values: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        xyz = np.array([values["x"], values["y"], values["z"]])
        frame = Rotations.rpy_to_matrix([values["roll"], values["pitch"], values["yaw"]])

        return cls.ENV_TO_ROBOT.T @ ((xyz + cls.ORIGIN_CM) / 100.0), cls.ENV_TO_ROBOT.T @ frame @ cls.GRIPPER_FRAME.T

    @classmethod
    def width_cm(cls, env: Any, tool: str) -> float:
        # the two prismatic fingers' travel from closed (m)
        fingers = env.robot_state.joint_positions(f"{tool}_gripper")[0]

        return 100.0 * float(fingers.abs().sum())
