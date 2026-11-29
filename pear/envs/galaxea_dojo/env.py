from __future__ import annotations

import io
import os
import shutil
import socket
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pear.envs.galaxea_dojo.controller import MotionController
from pear.envs.galaxea_dojo.robots import ArxX5Robot, FrankaRobot, GalaxeaDojoRobot
from pear.sim.env import EpisodeLost, InvalidStart, StatefulEnv
from pear.sim.schemas import EnvResult, ServerContext
from pear.utils.system_utils import host_pid

if TYPE_CHECKING:  # an annotation only
    from pear.sim.process import SimulatorProcess

# galaxea_dojo, gymnasium, torch, PIL and av are imported inside the methods: the verl side (the env classes' facts)
# and the servers (Ray and numpy only) import this module too


class CallVideo:
    """The video of one call: each of its control steps' frames (the cameras side by side, at their rendered size), as
    H.264 in an MP4 at the control rate, built as the steps come (PyAV, one encoder thread)."""

    OPTIONS = {"preset": "veryfast", "crf": "23"}  # ~6 ms of a core and ~4 KB a 1280x360 frame

    def __init__(self, fps: int) -> None:
        self.fps = fps
        self.buffer = io.BytesIO()
        self.container: Any = None  # opened at the first frame: a call whose first step ended the episode has none
        self.stream: Any = None

    def add(self, frame: Any) -> None:
        """One control step's frame (height x width x 3, uint8)."""
        import av

        if self.container is None:
            self.container = av.open(self.buffer, "w", format="mp4")
            self.stream = self.container.add_stream("libx264", rate=self.fps)
            self.stream.height, self.stream.width = frame.shape[:2]
            self.stream.pix_fmt, self.stream.options, self.stream.thread_count = "yuv420p", self.OPTIONS, 1
        for packet in self.stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            self.container.mux(packet)

    def finish(self) -> bytes | None:
        """The MP4's bytes, or None for a call without a frame."""
        if self.container is None:
            return None
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        return self.buffer.getvalue()


class GalaxeaDojoEnv(StatefulEnv):
    """The env class of one robot of galaxea_dojo (its tasks are its registry's Gym IDs): one task's episode in this
    process's Isaac Lab, built with one world at the episode's reset point and seed, judged by the task, and each action
    of the protocol carried out by a MotionController in the task's tool-pose or velocity action."""

    ROBOT: type[GalaxeaDojoRobot]  # the robot of the class's tasks
    # the episodes a server's warm-up builds and steps into its Warp kernel cache (GalaxeaDojoProcesses): one per action
    # mode the robot's tasks take, whose motion compiles kernels of its own
    WARM_UP_EPISODES: tuple[dict[str, Any], ...]
    # a server: the processes of one GPU of a machine whose Ray offers its GPUs as galaxea_dojo
    # (scripts/start_ray_node.sh galaxea_dojo)
    SERVER_RESOURCES = {"num_cpus": 0, "num_gpus": 1, "resources": {"galaxea_dojo": 1}}
    # a server's start: its simulator machine joined the launch and a warm-up compiled Warp's kernels
    START_TIMEOUT_S = 1800.0
    # past this a process hangs in an open: a scene's build (tens of seconds, minutes from cold caches) and reset
    OPEN_TIMEOUT_S = 900.0
    # past this a process hangs in a step: an action of at most MotionController.MAX_ACTION_STEP_N rendered control
    # steps on a GPU shared by the server's processes
    STEP_TIMEOUT_S = 600.0
    OUTCOMES = MotionController.OUTCOMES
    LOG_KEYS = ("env_end_reason", "env_failure_flags")
    FAILURE_FLAGS = ("affordance_violation", "collision_violation", "fallen")
    # galaxea_dojo's renderer options by the name a server's tool config picks (renderer, GalaxeaDojoProcesses), which
    # reaches its processes as GALAXEA_DOJO_RENDERER: Newton's Warp raytracer, fast and on any GPU (1.0-2.4 GB a
    # process); or RTX real-time path tracing at DLSS quality, truer light at 1.5-7x the step's time and 4-5 GB a process
    RENDERERS = {"warp": {"renderer": "warp"}, "rtx": {"renderer": "rtx-rtpt", "dlss": "quality"}}
    # the opens a server runs at once, by renderer: an rtx open's first frame takes about 50 CPU seconds, and 32 at once
    # on one GPU took up to 10 min (one 1,600 CPU seconds) where 16 at once took about a minute; warp's are not capped
    MAX_CONCURRENT_OPEN_N = {"warp": None, "rtx": 8}
    # the episodes a process hosts one after another, by renderer: an rtx process's start (its CUDA context and renderer)
    # and exit take ~11,000 NVIDIA RM calls, which the driver serializes on one lock for the whole machine, so a machine
    # of 8 GPUs x 16 processes opened a median 99 s against 22 s on one GPU; a reused process's next episodes take
    # ~4,500 (a median 44 s there, 11 s on one GPU). Its host and GPU memory grow ~70 and ~120 MB an episode, and the
    # processes of a machine start together, so they age together: it starts anew after 8, at most ~1 GB more each (32
    # processes a GPU take ~130 GB of the B20Z's 183 at their start). warp's processes make few RM calls (~650 a start,
    # ~20 an episode after) and keep a process each
    EPISODES_PER_PROCESS = {"warp": 1, "rtx": 8}
    # the action modes the class drives, by preference: the tool pose, else the velocity (MotionController), by
    # galaxea_dojo's names since 4b82a12
    ACTION_MODES = ("abs_eef", "vel_eef")
    # galaxea_dojo's run records (RunSession) go to the checkout's outputs/, where each process keeps its own until its
    # close
    RUN_DIR = "outputs/pear"
    # how an episode ended, by the first of galaxea_dojo's info flags that is set; an end that is not the model's doing
    # loses the episode instead (the simulation diverged: bad_physics), or refuses its start (the task invalidated its
    # world: reset_invalid) (step)
    END_REASON_BY_FLAG = {
        "success": "success",
        "failure": "failure",
        "timeout": "time_limit",
    }

    def __init__(self, task: str, reset_point: int | str, seed: int, **overrides: Any) -> None:
        self.task = task  # a Gym ID of galaxea_dojo's registry
        self.reset_point = reset_point  # one of the task's reset points (ResetContract), by index or name
        self.seed = int(seed)
        # the episode's settings of its task's EnvCfg, by field (Manipulate's mode, the subtask kind its world plays)
        self.overrides = overrides

        self.env: Any = None  # the episode's galaxea_dojo env (open)
        self.run_dir: Path | None = None
        self.controller: MotionController | None = None
        self.instruction: str | None = None
        self.camera_keys: list[str] = []  # the robot's cameras the task renders, in CAMERA_NAME_BY_KEY order
        self.time_limit_s: float | None = None  # the world's time limit (open)
        self.world_invalidated = False  # whether the task invalidated the world as the episode ended (open)
        # failure sub-cause flags captured in _get_dones before the world resets on done (None until done)
        self.end_failure_flags: dict[str, bool] | None = None

    @classmethod
    def session_cap(cls, config: dict[str, Any]) -> int:
        # an episode holds a process from its open to its close: the processes of every server, a GPU's each
        return int(config["server_n"]) * int(config["processes_per_gpu"])

    @classmethod
    def max_concurrent_open_n(cls, config: dict[str, Any]) -> int | None:
        return cls.MAX_CONCURRENT_OPEN_N[config["renderer"]]

    @classmethod
    def episodes_per_process(cls, config: dict[str, Any]) -> int:
        return cls.EPISODES_PER_PROCESS[config["renderer"]]

    @classmethod
    def setup_env(cls, context: ServerContext) -> tuple[list[SimulatorProcess], int]:
        """Sets up the server's processes with their Warp kernel cache and MPS daemons (GalaxeaDojoProcesses), from its
        tool config and the simulator machine's GALAXEA_DOJO_* settings."""
        # processes.py imports this module for the classes its processes run, so this module imports it only here
        from pear.envs.galaxea_dojo.processes import GalaxeaDojoProcesses

        return GalaxeaDojoProcesses(context, cls).setup()

    @classmethod
    def task_name(cls, env_args: dict[str, Any]) -> str:
        # a task's kinds apart (Manipulate-v0's mode, NIST's task_mode, a connector's subtask or plug), and its staged
        # starts (a reset point past the task's first, e.g. Manipulate's grasped): success differs
        kinds = [
            str(env_args[k]) for k in ("mode", "task_mode", "subtask", "profile", "power_profile") if k in env_args
        ]
        stage = [] if env_args["reset_point"] in ("initial", "episode_start") else [str(env_args["reset_point"])]
        return "/".join([env_args["task"], *kinds, *stage])

    @classmethod
    def stage_note(cls, env_args: dict[str, Any]) -> str | None:
        """The sentence that follows the instruction of a start partway through its task (None: a start the instruction
        describes as it is). RoboDojo's reset points (the ARX's: init, object_0, eval_layout) start their tasks."""
        return None

    @classmethod
    def cameras(cls, result: EnvResult) -> tuple[str, ...]:
        # those of the robot's cameras the episode's task renders
        return tuple(result["cameras"])

    @classmethod
    def environment_prompt(cls, result: EnvResult) -> str:
        return cls.ROBOT.environment_prompt(result["cameras"], result["time_limit"], MotionController.MAX_WAIT_S)

    def open(self) -> EnvResult:
        """Builds the task's scene with one world at the episode's reset point and seed, resets it and returns the
        result of its initial observation."""
        import galaxea_dojo
        import gymnasium

        note = self.stage_note({"task": self.task, "reset_point": self.reset_point, **self.overrides})
        configuration = galaxea_dojo.make_config(self.task, 1, **self.overrides)
        if configuration.robot_type != self.ROBOT.TYPE:
            raise ValueError(f"{self.task} runs {configuration.robot_type}, not {self.ROBOT.TYPE}")
        modes = [mode for mode in self.ACTION_MODES if mode in configuration.action_modes]
        if not modes:
            raise ValueError(f"{self.task} takes none of {self.ACTION_MODES} (its modes: {configuration.action_modes})")

        # galaxea_dojo writes a run record per env, at a path of its checkout's outputs/ that must not exist yet. A process
        # killed before its close leaves its record behind: remove those of this host's dead processes, and the one at our
        # path (pids come back), lest they fill the machine's memory or refuse our env.
        records = Path(galaxea_dojo.__file__).resolve().parents[1] / self.RUN_DIR
        host = socket.gethostname()
        for record in records.glob(f"{host}-*"):
            pid = record.name[len(host) + 1 :]
            if pid.isdigit() and (int(pid) == os.getpid() or not Path(f"/proc/{pid}").exists()):
                # the host's other processes clean up at their opens too: what one removed first is gone, not an error
                shutil.rmtree(record, onexc=self._raise_unless_gone)
        run_dir = Path(self.RUN_DIR) / host_pid()
        self.run_dir = records / host_pid()
        self.env = gymnasium.make(
            self.task,
            num_envs=1,
            seed=self.seed,
            render=True,
            **self.RENDERERS[os.environ["GALAXEA_DOJO_RENDERER"]],
            action_mode=modes[0],
            reset_point=self.reset_point,
            run_dir=str(run_dir),
            **self.overrides,
        )
        observation, info = self.env.reset(seed=self.seed)

        # the task's instruction: a task names it in its env's instructions (an attribute or a method) or its info
        instructions = getattr(self.env.unwrapped, "instructions", None)
        if callable(instructions):
            instructions = instructions()
        if instructions is None and "instruction" in info:
            instructions = info["instruction"]
        if not instructions or not str(instructions[0]).strip():
            raise ValueError(f"{self.task} gives no instruction (env.instructions or info['instruction'])")
        # the instruction names the whole task: a staged start says, after it, what is done and what remains
        instruction = str(instructions[0]).strip()
        self.instruction = instruction if note is None else f"{instruction}\n\n{note}"

        self.camera_keys = [key for key in self.ROBOT.CAMERA_NAME_BY_KEY if key in observation["policy"]]
        if not self.camera_keys:
            raise ValueError(
                f"{self.task} renders none of {self.ROBOT.TYPE}'s cameras {list(self.ROBOT.CAMERA_NAME_BY_KEY)}"
            )
        self.controller = MotionController(self.env, self.ROBOT)
        self.controller.observation, self.controller.info = observation, info
        # a RoboDojo layout that would not settle: galaxea_dojo builds the same one from the same env args
        if "reset_invalid" in info and bool(info["reset_invalid"][0]):
            raise InvalidStart(f"{self.task} reset point {self.reset_point} seed {self.seed}: invalid initial scene")
        # a staged start galaxea_dojo could not build (its IK or clearance failed there) falls back to the task's
        # first reset point: the episode would not start where its env args say, and the same args fall back again
        reset = info.get("episode_reset")
        if reset is not None and bool(reset["index_changed"][0]):
            realized = reset["point_ids"][int(reset["reported_point"][0])]
            raise InvalidStart(f"{self.task} reset point {self.reset_point} seed {self.seed}: fell back to {realized}")

        # RoboDojo's task may invalidate its world mid-episode (reset_invalid: e.g. MakeKong's scripted opponent failed
        # its move), which truncates the episode as galaxea_dojo's timeout; the world's reset in the same control step
        # then sets the flag anew for the next world, so it is read as the episode ends, in the env's _get_dones
        unwrapped = self.env.unwrapped
        get_dones = unwrapped._get_dones

        def get_dones_reading_invalid() -> Any:
            dones = get_dones()
            self.world_invalidated = "reset_invalid" in unwrapped.extras and bool(unwrapped.extras["reset_invalid"][0])
            flags = {}
            for flag in self.FAILURE_FLAGS:
                value = unwrapped.extras.get(flag, getattr(unwrapped, flag, None))
                if value is not None:
                    flags[flag] = bool(value[0])
            self.end_failure_flags = flags or None
            return dones

        unwrapped._get_dones = get_dones_reading_invalid
        self.world_invalidated = False
        self.end_failure_flags = None

        # the world's time limit: the families that set one per world (Manipulate by its reset point, the contact-rich
        # tasks) keep it in world_max_steps, the others' is their episode length
        steps = unwrapped.world_max_steps[0] if hasattr(unwrapped, "world_max_steps") else unwrapped.max_episode_length
        self.time_limit_s = int(steps) * self.controller.dt

        return self._result(None, None)

    def step(self, action: dict[str, dict[str, float]]) -> EnvResult:
        """Carries out the model's ``action`` (the parts' quantity changes) in the episode and returns its result, with
        the call's video (CallVideo: what its cameras rendered at each control step, the dashboard's episode video)."""
        import torch

        fps = round(1.0 / self.controller.dt)
        if abs(fps * self.controller.dt - 1.0) > 1e-6:
            raise ValueError(f"{self.task}'s control step of {self.controller.dt} s is no whole frame rate")
        video = CallVideo(fps)
        self.controller.on_step = lambda observation: video.add(
            torch.cat([observation["policy"][key][0][..., :3] for key in self.camera_keys], dim=1).cpu().numpy()
        )
        try:
            outcome = self.controller.move(action)
        finally:
            self.controller.on_step = None
            # closed here, also when the call raises: an open container the garbage collector frees writes its trailer
            # to its buffer, which the collector may have freed first (a crash, then minutes of the crash reporter)
            clip = video.finish()
        # an end that is not the model's doing: the task invalidated its world, whose scripted part failed (MakeKong's
        # opponent, in every episode of its start), which refuses the start (InvalidStart); or the simulation diverged,
        # or the episode ended with none of the task's flags set, which lose the episode, and its trajectory starts
        # over in a new one
        if outcome == "done":
            where = f"{self.task} reset point {self.reset_point} seed {self.seed}"
            if self.world_invalidated:
                raise InvalidStart(f"{where}: the task invalidated its world (reset_invalid)")
            if bool(self.controller.info["bad_physics"][0]):
                raise EpisodeLost(f"{where}: the simulation diverged (bad_physics)")
            if not any(bool(self.controller.info[flag][0]) for flag in self.END_REASON_BY_FLAG):
                raise EpisodeLost(f"{where}: the episode ended with none of the task's flags set")

        return self._result(action, outcome, clip)

    @staticmethod
    def _raise_unless_gone(function: Any, path: str, error: BaseException) -> None:
        """shutil.rmtree's onexc: an entry that another process removed first is skipped, any other error raised."""
        if not isinstance(error, FileNotFoundError):
            raise error

    def close(self) -> None:
        """The episode's galaxea_dojo env closed and its run record removed, if it was built."""
        if self.env is not None:
            self.env.close()
        if self.run_dir is not None:
            shutil.rmtree(self.run_dir, ignore_errors=True)

    def _result(self, action: dict[str, Any] | None, outcome: str | None, video: bytes | None = None) -> EnvResult:
        """The result of the call that carried out ``action`` with ``outcome`` (both None: the initial observation) and
        recorded ``video`` (CallVideo's)."""
        from PIL import Image

        done = outcome == "done"
        info = self.controller.info
        success = done and bool(info["success"][0])
        env_end_reason = (
            next(reason for flag, reason in self.END_REASON_BY_FLAG.items() if bool(info[flag][0])) if done else None
        )
        actions = [] if action is None else [action]
        frames = self.controller.observation["policy"]

        # galaxea_dojo reset the world in the control step that ended the episode: nothing of it is read after
        return {
            "images": None if done else [Image.fromarray(frames[key][0].cpu().numpy()) for key in self.camera_keys],
            "state": None if done else self.ROBOT.state_of_quantities(self.controller.quantities()),
            "actions": actions,
            "rewards": [float(success)] * len(actions),
            "done": done,
            "executed": len(actions),
            "outcome": outcome,
            "instruction": self.instruction,
            "env_end_reason": env_end_reason,
            "env_failure_flags": self.end_failure_flags if env_end_reason == "failure" else None,
            "cameras": [self.ROBOT.CAMERA_NAME_BY_KEY[key] for key in self.camera_keys],
            "time_limit": self.time_limit_s,  # seconds
            # the call's control steps as its cameras rendered them, side by side (CallVideo's MP4; None: the open, or
            # a call whose first step ended the episode); for the episode's frames file, never the model's prompt
            "video": video,
        }


_PARTWAY, _NEAR_END = "This episode starts partway through the task: ", "This episode starts near the end of the task: "
_RECLOSE = (
    _NEAR_END + "the food has already been put in, heated and taken back out onto the plate, and the {part} is still "
    "{state}; what remains is to return the {part} to its original position."
)
_MANIPULATE = {
    "pre_grasp": _PARTWAY + "the open gripper has already been brought to the object to pick up; what remains is "
    "to pick it up and do the rest of the task.",
    "grasped": _PARTWAY + "the object has already been grasped and lifted above where it lay; what remains is the rest "
    "of the task.",
    "pre_place": _NEAR_END + "the object has already been grasped and carried to a few centimeters above its goal "
    "position; what remains is to finish the task there.",
}
_PLUG_IN = {
    "pre_grasp": _PARTWAY + "the open gripper has already been brought near the plug; what remains is to pick it up "
    "and do the rest of the task.",
    "pre_plugin": _PARTWAY + "the plug has already been picked up and is held a few centimeters in front of where it "
    "plugs in; what remains is to plug it in.",
    "engaged": _NEAR_END + "the plug is already held a few millimeters in front of where it plugs in, lined up with "
    "it; what remains is to plug it in fully.",
}


class GalaxeaDojoFrankaEnv(GalaxeaDojoEnv):
    """galaxea_dojo's tasks of its Franka with a Robotiq 2F-85 (Manipulate, Appliance-*, Connector-*, NIST)."""

    # A staged start (a reset point past its task's first) begins partway through the task its instruction names: the
    # sentence after the instruction says what is done and what remains, from galaxea_dojo's description of the reset
    # point (ResetPoint, and Manipulate's rotate turn at pre_place: 65-85% of the target's), as the start's first frames
    # show it. By task, its kind (STAGE_KINDS; None: the task's kinds start alike) and reset point.
    STAGE_KINDS = {"Manipulate-v0": "mode", "Assembly-NIST-Single-v0": "task_mode", "Connector-RJ45-v0": "subtask"}
    STAGE_NOTES = {
        ("Appliance-Microwave-v0", None, "pre_reclose"): _RECLOSE.format(part="door", state="open"),
        ("Appliance-Oven-v0", None, "pre_reclose"): _RECLOSE.format(part="door", state="open"),
        ("Appliance-AirFryer-v0", None, "pre_reclose"): _RECLOSE.format(part="basket", state="pulled out"),
        ("Appliance-RiceCooker-v0", None, "pre_reclose"): _RECLOSE.format(part="lid", state="open"),
        ("Appliance-Toaster-v0", None, "pre_serve"): _PARTWAY + "the toast has already been put into the toaster and "
        "toasted, and it stands popped up in the slots; what remains is to return all of it to the original plate.",
        **{("Manipulate-v0", mode, point): note for mode in ("move", "offset") for point, note in _MANIPULATE.items()},
        ("Manipulate-v0", "offset_above", "pre_grasp"): _MANIPULATE["pre_grasp"],
        ("Manipulate-v0", "offset_above", "grasped"): _MANIPULATE["grasped"],
        ("Manipulate-v0", "offset_above", "pre_place"): _NEAR_END + "the object has already been grasped and carried "
        "to a few centimeters above the position where it is to be held; what remains is to finish the task there.",
        ("Manipulate-v0", "rotate", "pre_grasp"): _MANIPULATE["pre_grasp"],
        ("Manipulate-v0", "rotate", "grasped"): _MANIPULATE["grasped"],
        ("Manipulate-v0", "rotate", "pre_place"): _NEAR_END + "the object has already been grasped, turned in the "
        "requested direction by about 65 to 85 percent of the requested angle and carried to a few centimeters above "
        "where it is to be set down; what remains is to finish the task there.",
        ("Assembly-NIST-Single-v0", "assemble", "pre_grasp"): _PARTWAY + "the open gripper has already been brought "
        "just above the part; what remains is to pick it up and do the rest of the task.",
        ("Assembly-NIST-Single-v0", "assemble", "pre_engage"): _PARTWAY + "the part has already been picked up and is "
        "held above its place on the board, roughly lined up with it; what remains is the rest of the task.",
        ("Assembly-NIST-Single-v0", "assemble", "near_goal"): _NEAR_END + "the part is already held lined up at the "
        "entry of its place on the board; what remains is the rest of the task.",
        ("Assembly-NIST-Single-v0", "disassemble", "pre_grasp"): _PARTWAY + "the open gripper has already been brought "
        "just above the part on the board; what remains is to grasp it and do the rest of the task.",
        ("Assembly-NIST-Single-v0", "disassemble", "pre_engage"): _PARTWAY + "the gripper has already closed on the "
        "part, which is still mounted on the board; what remains is the rest of the task.",
        ("Assembly-NIST-Single-v0", "disassemble", "near_goal"): _NEAR_END + "the part has already been taken off the "
        "board and is held in the gripper; what remains is the rest of the task.",
        **{("Connector-IO-v0", None, point): note for point, note in _PLUG_IN.items()},
        **{("Connector-PowerPlug-v0", None, point): note for point, note in _PLUG_IN.items()},
        **{("Connector-RJ45-v0", "insert", point): note for point, note in _PLUG_IN.items()},
        ("Connector-RJ45-v0", "extract", "pre_grasp"): _PARTWAY + "the open gripper has already been brought near the "
        "plug, which is still in its port; what remains is to unplug it.",
        ("Connector-RJ45-v0", "extract", "pre_plugin"): _PARTWAY + "the gripper has already been brought to a few "
        "centimeters from the plug, which is still in its port; what remains is to unplug it.",
        ("Connector-RJ45-v0", "extract", "engaged"): _PARTWAY + "the gripper is already at the plug, which is still in "
        "its port, with the plug between its fingers; what remains is to unplug it.",
    }

    ROBOT = FrankaRobot
    SCHEMA = FrankaRobot.SCHEMA
    CAMERAS = tuple(FrankaRobot.CAMERA_NAME_BY_KEY.values())  # those a task may render; a result names its own
    # its tasks take the tool pose; one episode of each family, whose physics compile kernels of their own, the wrist
    # camera on where the task's own scene lacks it (a connector's has it)
    WARM_UP_EPISODES = (
        {"task": "Manipulate-v0", "reset_point": "initial", "seed": 0, "mode": "move", "enable_wrist_camera": True},
        {"task": "Appliance-TableLamp-v0", "reset_point": "episode_start", "seed": 0, "enable_wrist_camera": True},
        {"task": "Connector-RJ45-v0", "reset_point": "initial", "seed": 0, "subtask": "insert"},
        {"task": "Connector-PowerPlug-v0", "reset_point": "initial", "seed": 0, "power_profile": "gb_2p"},
        {"task": "Assembly-NIST-Single-v0", "reset_point": "initial", "seed": 0, "enable_wrist_camera": True},
    )

    @classmethod
    def stage_note(cls, env_args: dict[str, Any]) -> str | None:
        """STAGE_NOTES' sentence for a staged start, None for a task's first reset point; a staged start without one
        raises (its instruction would name steps already done as still to do)."""
        if env_args["reset_point"] in ("initial", "episode_start"):
            return None
        task = env_args["task"]
        key = (task, env_args[cls.STAGE_KINDS[task]] if task in cls.STAGE_KINDS else None, env_args["reset_point"])
        if key not in cls.STAGE_NOTES:
            raise ValueError(f"{cls.task_name(env_args)}: a staged start without a note (STAGE_NOTES {key})")
        return cls.STAGE_NOTES[key]


class GalaxeaDojoArxEnv(GalaxeaDojoEnv):
    """galaxea_dojo's tasks of its two ARX X5 arms (Robodojo-*)."""

    ROBOT = ArxX5Robot
    SCHEMA = ArxX5Robot.SCHEMA
    CAMERAS = tuple(ArxX5Robot.CAMERA_NAME_BY_KEY.values())  # those a task may render; a result names its own
    WARM_UP_EPISODES = ({"task": "Robodojo-StackBowls-v0", "reset_point": "eval_layout", "seed": 0},)  # eef_pose
    # its tasks are on galaxea_dojo's dev-pear-yty, before the action modes' rename: its tool pose is eef_pose
    ACTION_MODES = ("eef_pose",)
    LOG_KEYS = ("env_end_reason", "env_failure_flags", "process_score")

    def _result(self, action: dict[str, Any] | None, outcome: str | None, video: bytes | None = None) -> EnvResult:
        """The result, with the task's partial progress (``process_score``, 0 to 1) as of its last control step (None
        for the initial observation: the task scores its control steps)."""
        score = None if action is None else float(self.controller.info["process_score"][0])

        return {**super()._result(action, outcome, video), "process_score": score}
