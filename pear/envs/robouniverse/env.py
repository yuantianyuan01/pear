from __future__ import annotations

import csv
import importlib
import importlib.util
import json
import math
import os
import shutil
import signal
import sys
import threading
import traceback
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from pear.envs.robouniverse.controller import MotionController
from pear.sim.env import EpisodeLost, StatefulEnv
from pear.sim.schemas import EnvResult, ServerContext

if TYPE_CHECKING:  # an annotation only
    from pear.sim.process import SimulatorProcess

# the task's own modules (its backend, scene, verifier), Isaac Sim and PIL are imported inside the methods: the verl
# side (the env class's facts) and the servers (Ray and numpy only) import this module too


class RoboUniverseFrankaEnv(StatefulEnv):
    """The env class of RoboUniverse-10K's Franka tasks: one task (its case) per episode, materialized from its archive
    into this process's directory and run on its own backend (the task's bespoke Isaac Sim scene, 9-D absolute
    joint-position actions), each action of the protocol carried out by a MotionController, and the episode graded once
    at its end as Harbor grades it: the backend's evidence, the task's evaluator, then the task's own tests/grade.py,
    whose reward (0 or 1) is the episode's. It ends when the model sets episode.finish or when the task's max_steps
    control steps are used up.

    A process hosts up to ``episodes_per_process`` sequential episodes of the same case (reusing its warm Kit backend
    via ``reset(seed=0)``; different tasks' modules share names like ``env_backend`` / ``scene`` / ``verify``, so a
    process never switches cases). Its end (process_context) kills the rest of its process group, a Kit child the task
    spawned among them, and exits at once: Kit can hang an interpreter's exit, and a backend's close
    (BACKEND_CLOSE_TIMEOUT_S)."""

    SCHEMA = {
        "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
        "gripper": ("width",),
        "clock": ("time",),
        "episode": ("finish",),
    }
    OUTCOMES = MotionController.OUTCOMES
    CAMERAS = ("external", "wrist")  # the backend's frames (its observation's rgb), in a result's order
    # the case, the grade's verdict, how the episode ended (finish | step_budget) and the grade's failed conditions and
    # reasons (the task's own words, for the diagnosis of a pool's failures), None until it ends
    LOG_KEYS = ("case", "verdict", "end_reason", "grade_reasons")
    GRADE_REASON_N = 8  # a grade's failed conditions and reasons logged at most
    GRADE_REASON_CHARS = 200  # each at most this long
    DECIMAL_N_BY_QUANTITY = {
        "x": 1,
        "y": 1,
        "z": 1,
        "roll": 2,
        "pitch": 2,
        "yaw": 2,
        "width": 1,
        "time": 1,
        "finish": 0,
    }
    PROMPT_PATH = Path(__file__).with_name("environment_prompt.md")
    # a server: the processes of one GPU of a machine whose Ray offers its GPUs as robouniverse
    # (scripts/start_ray_node.sh robouniverse)
    SERVER_RESOURCES = {"num_cpus": 0, "num_gpus": 1, "resources": {"robouniverse": 1}}
    # a server's start: its machine joined the launch and copied the Kit seed for its processes
    START_TIMEOUT_S = 1800.0
    # past this a process hangs in an open: the task's materialization, its Kit's start and its reset (about 100 s on a
    # busy machine, a task's own init timeouts up to 600 s)
    OPEN_TIMEOUT_S = 900.0
    # past this a process hangs in a step: an action of at most MAX_MOVE_S or MAX_WAIT_S of control steps on a GPU of
    # 16 processes (about 2 control steps a second each), or the episode's grade: the evidence's export, up to 1650 s
    # in Harbor's own window for 3000 steps (10-26 s a 60 steps measured), and the evaluator
    STEP_TIMEOUT_S = 2400.0
    # past this a backend's close hangs: the process ends (_end_process) as its episode's close would have it end; a
    # spawned Kit child's close is joined for up to 60 s by the tasks' own backends
    BACKEND_CLOSE_TIMEOUT_S = 90.0
    # the episode's end by its cause, the LOG_KEY end_reason, and the name Harbor's Session gives it in result.json
    HARBOR_REASONS = {"finish": "agent_finish", "step_budget": "step_budget"}
    VERDICTS = ("success", "failure", "inconclusive")  # an evaluator's and a grade's
    # the policy note's direction tokens (WORLD directions, R/b1/notes_v3) and the words of each axis of the robot's base
    # frame, which replace them
    DIRECTION_TOKENS = {
        "{+x}": (0, 1.0),
        "{-x}": (0, -1.0),
        "{+y}": (1, 1.0),
        "{-y}": (1, -1.0),
        "{+z}": (2, 1.0),
        "{-z}": (2, -1.0),
    }
    AXIS_WORDS = {
        (0, 1.0): "the far side, away from the robot (+x)",
        (0, -1.0): "the robot (-x)",
        (1, 1.0): "the robot's left (+y)",
        (1, -1.0): "the robot's right (-y)",
        (2, 1.0): "up (+z)",
        (2, -1.0): "down (-z)",
    }
    # a world direction within this of an axis of the base frame takes its words alone; farther, its words name the
    # nearest axis turned toward the next
    ALIGNED_RAD = math.radians(1.0)
    BASE_POSE_FILE = "base_pose.json"  # the render gate's record of the base's world pose, next to its file
    NOTE_HEADING = "Success conditions (checked once, when the episode ends):"

    def __init__(self, category: str, case: str) -> None:
        # the task's id (e.g. 000095_rotate_twist) and its category (its id without its number), by which the episode
        # files key their data sources
        if case.split("_", 1)[1] != category:
            raise ValueError(f"the case {case} is no task of the category {category}")
        self.case = case

        self.work_dir: Path | None = None  # the materialized task, its evidence and grade (open)
        self.backend: Any = None
        self.controller: MotionController | None = None
        self.spec: dict[str, Any] | None = None  # the task's env_spec.json
        self.max_steps: int | None = None
        self.instruction: str | None = None
        self.time_limit_s: float | None = None
        self.children: dict[int, str] = {}  # the backend's processes after its reset: pid -> start time (open)

    @classmethod
    def task_name(cls, env_args: dict[str, Any]) -> str:
        # the case's category: the metrics group the 20 categories' cases (the case is a LOG_KEY)
        return env_args["category"]

    @classmethod
    def process_affinity_key(cls, env_args: dict[str, Any]) -> str:
        # same-case episodes reuse a warm Kit process via backend.reset(seed=0) (~2 s vs ~114 s cold open)
        return env_args["case"]

    @classmethod
    def episodes_per_process(cls, config: dict[str, Any]) -> int:
        # episodes one warm Kit process hosts for its case across groups before restarting fresh (default 8)
        return int(config["episodes_per_process"])

    @classmethod
    def max_processes_per_key(cls, config: dict[str, Any]) -> int:
        # concurrent cold/warm processes per case across the pool (default 8: full 8-way parallel within a GRPO group)
        return int(config["processes_per_case"])

    @classmethod
    def session_cap(cls, config: dict[str, Any]) -> int:
        # physical Kit process count across all simulator GPUs, optionally oversubscribed (>1.0) via
        # session_cap_multiplier so each warm case keeps a small queue to refill freed warm processes immediately
        base = int(config["server_n"]) * int(config["processes_per_gpu"])
        multiplier = float(config["session_cap_multiplier"]) if "session_cap_multiplier" in config else 1.0
        if multiplier <= 0.0:
            raise ValueError(f"session_cap_multiplier={multiplier}: must be > 0")
        return max(1, round(base * multiplier))

    @classmethod
    def server_resources(cls, config: dict[str, Any], index: int) -> dict[str, Any]:
        # When colocated on trainer/rollout GPUs (colocated_gpus > 0), claim a per-GPU custom slot without num_gpus so
        # each GPU hosts exactly one RoboUniverse server alongside the hybrid actor/rollout workers.
        colocated_gpus = int(config["colocated_gpus"]) if "colocated_gpus" in config else 0
        if colocated_gpus > 0:
            return {"num_cpus": 0, "num_gpus": 0, "resources": {f"robouniverse_gpu{index % colocated_gpus}": 1}}
        return cls.SERVER_RESOURCES

    @classmethod
    def server_gpu_ids(cls, config: dict[str, Any], index: int) -> list[int] | None:
        colocated_gpus = int(config["colocated_gpus"]) if "colocated_gpus" in config else 0
        if colocated_gpus > 0:
            return [index % colocated_gpus]
        return None

    @classmethod
    def max_concurrent_open_n(cls, config: dict[str, Any]) -> int:
        # a machine opens 8 tasks at once at most: 24 at once overloaded a 180-core machine (load 500-600) and tripped
        # tasks' own 180 s init timeouts
        return int(config["opens_per_server"])

    @classmethod
    def setup_env(cls, context: ServerContext) -> tuple[list[SimulatorProcess], int]:
        """Sets up the server's processes (RoboUniverseProcesses) from its tool config and the simulator machine's
        ROBOUNIVERSE_* settings."""
        # processes.py imports this module for the class its processes run, so this module imports it only here
        from pear.envs.robouniverse.processes import RoboUniverseProcesses

        return RoboUniverseProcesses(context, cls).setup()

    @classmethod
    @contextmanager
    def process_context(cls, context_args: list[str]) -> Iterator[None]:
        """The process's end (_end_process) after its episode: 0, or 1 when its requests' loop raised."""
        status = 1
        try:
            yield
            status = 0
        except BaseException:
            traceback.print_exc()
        finally:
            cls._end_process(status)

    @classmethod
    def _end_process(cls, status: int) -> None:
        """Ends this process at once with ``status``, the rest of its process group killed first when it leads one (as
        a simulator process does: its server starts it in a session of its own): a Kit can hang the interpreter's exit,
        and a Kit child the task spawned outlive it."""
        sys.stdout.flush()
        sys.stderr.flush()
        if os.getpgrp() == os.getpid():
            for pid, (_, group, _) in cls._process_table().items():
                if group == os.getpid() and pid != os.getpid():
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:  # it ended since the table was read
                        pass
        os._exit(status)

    @classmethod
    def environment_prompt(cls, result: EnvResult) -> str:
        values = {
            "{time_limit}": f"{result['time_limit']:g}",
            "{max_wait}": f"{MotionController.MAX_WAIT_S:g}",
            "{max_move}": f"{MotionController.MAX_MOVE_S:g}",
            "{linear_speed}": f"{100.0 * MotionController.LINEAR_SPEED_M_S:g}",
            "{angular_speed}": f"{MotionController.ANGULAR_SPEED_RAD_S:g}",
        }
        prompt = cls.PROMPT_PATH.read_text().strip()
        for placeholder, value in values.items():
            prompt = prompt.replace(placeholder, value)

        return prompt

    def open(self) -> EnvResult:
        """Materializes the task into this process's directory, starts its backend on this process's GPU, resets it
        (seed 0, the tasks' one start) and returns the result of its initial observation; on a warm process already
        holding the same case's backend, skips materialization and Kit startup and directly calls reset(seed=0). Raises
        EpisodeLost when the backend fails to start or reset."""
        gate = Path(os.environ["RU_RENDER_GATE"])
        if self.backend is not None:
            shutil.rmtree(self.work_dir / "run", ignore_errors=True)
            # b"2" forces RU_RENDER_FLUSH extra captures on the first orchestrator.step() after reset(seed=0)
            # so RTX clears temporal history from the previous episode and converges fresh render products
            gate.write_bytes(b"2")
            try:
                observation = self._call(lambda: self.backend.reset(seed=0))
            except Exception as exc:
                traceback.print_exc()
                raise EpisodeLost(f"{self.case}: its backend did not reset: {exc!r}") from exc
            # some tasks respawn their Kit worker subprocess inside reset(seed=0); refresh child PIDs for _call()
            self.children = {
                pid: start for pid, (parent, _, start) in self._process_table().items() if parent == os.getpid()
            }
            self.controller = MotionController(self.backend, self.spec, observation, self.max_steps, gate)
            return self._result(None, None)

        root = Path(os.environ["ROBOUNIVERSE_ROOT"])  # the data root: dataset/, asset_cache/, b1/notes_v3/, tools/
        process_dir = Path(os.environ["ROBOUNIVERSE_PROCESS_DIR"])  # this process's, in the machine's local directory
        base_pose_file = gate.with_name(self.BASE_POSE_FILE)

        # what an earlier start of this process left (killed before its close): its task, Kit's portable root, the
        # gate's base pose
        self.work_dir = process_dir / "work"
        kit_cache = Path(os.environ["OMNI_KIT_USER_CACHE"])
        for directory in (self.work_dir, kit_cache):
            if directory.exists():
                shutil.rmtree(directory)
        base_pose_file.unlink(missing_ok=True)
        # Kit's portable root, a copy of the warm seed each episode: every episode starts from the same caches
        shutil.copytree(os.environ["ROBOUNIVERSE_KIT_SEED"], kit_cache)

        # the task's archive by the catalog, extracted, and its upstream assets from the content-addressed cache
        # (RoboUniverse-10K's evaluate.py:materialize without its network)
        with (root / "dataset" / "catalog.csv").open() as catalog:
            [archive] = [row["archive"] for row in csv.DictReader(catalog) if row["case"] == self.case]
        package = self.work_dir / "pkg"
        with zipfile.ZipFile(root / "dataset" / archive) as task_zip:
            task_zip.extractall(package)
        for name, (_, sha256) in json.loads((package / "upstream.json").read_text()).items():
            (package / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / "asset_cache" / sha256, package / name)
        sim = package / "environment" / "sim"
        workspace, runtime = sim / "workspace", sim / "runtime"
        self.spec = json.loads((workspace / "env_spec.json").read_text())
        self.max_steps = int(json.loads((sim / "instance.json").read_text())["max_steps"])
        task_instruction = (workspace / self.spec["instruction_path"]).read_text().strip()
        note = json.loads((root / "b1" / "notes_v3" / f"{self.case}.json").read_text())["note"]

        # the task's modules from its workspace and bridge (embody_data), first on the path, as Harbor's sidecar runs
        # them; a child the task starts finds the bridge and the workspace by the variables its build tools read
        os.chdir(workspace)
        sys.path[:0] = [str(workspace), str(sim / "bridge")]
        importlib.invalidate_caches()  # drops what Python's finders cached of these paths before they existed
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [os.environ.get("PYTHONPATH"), str(sim / "bridge")]))
        os.environ["EMBODY_REPO_ROOT"], os.environ["EMBODY_TASK_WORKSPACE"] = str(runtime), str(workspace)

        gate.write_bytes(b"1")  # the start and the reset render
        try:
            create_backend = self._entrypoint(self.spec["backend_entrypoint"])
            # the GPU by its NVML index: the task passes it to Kit as its active and physics GPU, and Vulkan ignores
            # CUDA_VISIBLE_DEVICES
            self.backend = create_backend(
                workspace=workspace, runtime_root=runtime, device=int(os.environ["ROBOUNIVERSE_GPU"])
            )
            observation = self.backend.reset(seed=0)
        except Exception as exc:
            traceback.print_exc()
            raise EpisodeLost(f"{self.case}: its backend did not start: {exc!r}") from exc
        self.children = {
            pid: start for pid, (parent, _, start) in self._process_table().items() if parent == os.getpid()
        }

        record = json.loads(base_pose_file.read_text())  # written by the gate at the reset's frames
        if "error" in record:
            raise RuntimeError(f"{self.case}: the render gate could not read the base's pose:\n{record['error']}")
        if not record["prims"]:
            raise RuntimeError(f"{self.case}: the render gate found no panda_link0 prim in the stage")
        # a few tasks place duplicate panda_link0 prims in their USD stage; pick the shallowest path deterministically
        base = min(record["prims"], key=lambda prim: (prim["path"].count("/"), prim["path"]))
        self.instruction = f"{task_instruction}\n\n{self.NOTE_HEADING}\n{self.robot_note(note, base['matrix'])}"
        self.controller = MotionController(self.backend, self.spec, observation, self.max_steps, gate)
        self.time_limit_s = self.max_steps * self.controller.dt

        return self._result(None, None)

    def step(self, action: dict[str, dict[str, float]]) -> EnvResult:
        """Carries out the model's ``action``: a positive change of episode.finish ends and grades the episode at once,
        anything else is the controller's move, and a move that used up the episode's control steps ends and grades
        it too."""
        if float(action["episode"]["finish"]) > 0.0:
            return self._end(action, "finish")
        outcome = self._call(self.controller.move, action)
        if outcome == "done":
            return self._end(action, "step_budget")

        return self._result(action, outcome)

    def close_episode(self) -> None:
        """Ends the current episode while keeping the Kit backend warm for the next episode of the same case."""
        if self.work_dir is not None:
            shutil.rmtree(self.work_dir / "run", ignore_errors=True)
        self.controller = None

    def close(self) -> None:
        """The backend closed, then the materialized task removed, its evidence with it; a backend's close that
        outlasts BACKEND_CLOSE_TIMEOUT_S ends the process (1), which its next start's open clears after."""
        try:
            if self.backend is not None:
                watchdog = threading.Timer(self.BACKEND_CLOSE_TIMEOUT_S, self._end_process, args=(1,))
                watchdog.daemon = True
                watchdog.start()
                try:
                    self.backend.close()
                finally:
                    watchdog.cancel()
        finally:
            if self.work_dir is not None and self.work_dir.exists():
                shutil.rmtree(self.work_dir)

    @classmethod
    def robot_note(cls, note: str, base_matrix: list[list[float]]) -> str:
        """``note`` with each of its direction tokens (a world direction) in the words of the robot's base frame, the
        base's world pose ``base_matrix`` (USD's: row vectors, so its rows are the base's axes in the world)."""
        axes = np.asarray(base_matrix, dtype=np.float64)[:3, :3]
        axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)  # without the prim's scale
        if np.abs(axes @ axes.T - np.eye(3)).max() > 1e-6:
            raise ValueError(f"the base's pose {base_matrix} has no orthogonal axes")
        # the prompt's +z is up: a base turned about the vertical alone, whose z is the world's
        if axes[2, 2] < math.cos(cls.ALIGNED_RAD):
            raise ValueError(f"the base's pose {base_matrix} tilts its z off the vertical")
        for token, (world_axis, sign) in cls.DIRECTION_TOKENS.items():
            direction = sign * axes[:, world_axis]  # the world direction in the base's axes
            first, second, _ = (int(axis) for axis in np.argsort(-np.abs(direction)))
            words = cls.AXIS_WORDS[first, float(np.sign(direction[first]))]
            turn = math.atan2(abs(direction[second]), abs(direction[first]))
            if turn > cls.ALIGNED_RAD:
                words += (
                    f", turned {math.degrees(turn):.0f} degrees toward "
                    + cls.AXIS_WORDS[second, float(np.sign(direction[second]))]
                )
            note = note.replace(token, words)

        return note

    def _end(self, action: dict[str, Any], reason: str) -> EnvResult:
        """Ends the episode for ``reason`` (finish | step_budget) and grades it as Harbor does: the backend's evidence
        exported (every file it names in the evidence directory), the task's evaluator on it, its verdict as Harbor's
        Session writes it into result.json, then the task's own tests/grade.py on the run, whose reward.txt is the
        reward (a task's grade may revise the evaluator's verdict)."""
        run = self.work_dir / "run"  # laid out as Harbor's run directory: evidence/, result.json, verifier/
        shutil.rmtree(run, ignore_errors=True)
        evidence = run / "evidence"
        exported = self._call(self.backend.export_evidence, evidence)
        if not exported["files"]:
            raise ValueError(f"{self.case}: its backend exported no evidence")
        for name in exported["files"]:
            path = (evidence / name).resolve()
            if Path(name).is_absolute() or not path.is_relative_to(evidence.resolve()) or not path.is_file():
                raise ValueError(f"{self.case}: its evidence file {name} is missing or outside the evidence")
        verdict = self._entrypoint(self.spec["evaluator_entrypoint"])(run_dir=evidence)
        if verdict["verdict"] not in self.VERDICTS:
            raise ValueError(f"{self.case}: its evaluator's verdict {verdict['verdict']!r}")
        session_result = {
            "reward": int(verdict["verdict"] == "success"),
            "verdict": verdict["verdict"],
            "details": verdict.get("details"),
            "steps": self.controller.step_n(),
            "reason": self.HARBOR_REASONS[reason],
        }
        (run / "result.json").write_text(json.dumps(session_result, indent=2, default=str) + "\n")
        grade_spec = importlib.util.spec_from_file_location("task_grade", self.work_dir / "pkg" / "tests" / "grade.py")
        task_grade = importlib.util.module_from_spec(grade_spec)
        grade_spec.loader.exec_module(task_grade)
        graded = task_grade.grade(source=run, output=run / "verifier")
        if graded["verdict"] not in self.VERDICTS:
            raise ValueError(f"{self.case}: its grade's verdict {graded['verdict']!r}")
        reward = int((run / "verifier" / "reward.txt").read_text())
        if reward not in (0, 1):
            raise ValueError(f"{self.case}: its grade's reward {reward}")

        # the grade's details: the evaluator's (or the task's grade's revision of them), whose conditions and reasons
        # each task names in its own way
        details = graded["details"] if isinstance(graded.get("details"), dict) else {}
        conditions = details["conditions"] if isinstance(details.get("conditions"), dict) else {}
        reasons = details["reasons"] if isinstance(details.get("reasons"), list) else []
        grade_reasons = [name for name, held in conditions.items() if held is False] + [str(text) for text in reasons]
        grade_reasons = [text[: self.GRADE_REASON_CHARS] for text in grade_reasons[: self.GRADE_REASON_N]]

        return self._result(
            action, "done", reward=float(reward), verdict=graded["verdict"], end_reason=reason, grade_reasons=grade_reasons
        )

    def _call(self, function: Any, *args: Any) -> Any:
        """``function`` of the backend called with ``args``; raises EpisodeLost when it raised after one of the
        backend's processes ended (a crashed Kit child), and its own error otherwise (a bug of the task's or ours)."""
        try:
            return function(*args)
        except Exception as exc:
            table = self._process_table()
            ended = [pid for pid, start in self.children.items() if pid not in table or table[pid][2] != start]
            if not ended:
                raise
            traceback.print_exc()
            raise EpisodeLost(f"{self.case}: its backend's process {ended} ended: {exc!r}") from exc

    @staticmethod
    def _entrypoint(entrypoint: str) -> Any:
        """The function of a task's entrypoint, module:function, from its workspace."""
        module, function = entrypoint.split(":")

        return getattr(importlib.import_module(module), function)

    @staticmethod
    def _process_table() -> dict[int, tuple[int, int, str]]:
        """The machine's live processes (not zombies): pid -> its parent, its process group and its start time (in
        clock ticks since boot: a pid that came back is another process)."""
        table = {}
        for stat in Path("/proc").glob("[0-9]*/stat"):
            try:
                fields = stat.read_text().rsplit(")", 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):  # it ended since the listing
                continue
            if fields[0] != "Z":
                table[int(stat.parent.name)] = (int(fields[1]), int(fields[2]), fields[19])

        return table

    def _result(
        self,
        action: dict[str, Any] | None,
        outcome: str | None,
        reward: float = 0.0,
        verdict: str | None = None,
        end_reason: str | None = None,
        grade_reasons: list[str] | None = None,
    ) -> EnvResult:
        """The result of the call that carried out ``action`` with ``outcome`` (both None: the initial observation);
        an episode's end carries its grade's ``reward``, ``verdict`` and ``end_reason``."""
        from PIL import Image

        done = outcome == "done"
        actions = [] if action is None else [action]
        frames = self.controller.observation["rgb"]
        state = {
            part: {
                quantity: round(float(value), self.DECIMAL_N_BY_QUANTITY[quantity]) + 0.0
                for quantity, value in values.items()
            }
            for part, values in self.controller.quantities().items()
        }  # (+ 0.0: a value that rounds to zero reads 0.0, never -0.0)

        return {
            "images": None
            if done
            else [Image.fromarray(np.asarray(frames[camera])[..., :3]) for camera in self.CAMERAS],
            "state": None if done else state,
            "actions": actions,
            "rewards": [reward] * len(actions),
            "done": done,
            "executed": len(actions),
            "outcome": outcome,
            "instruction": self.instruction,
            "case": self.case,
            "verdict": verdict,
            "end_reason": end_reason,
            "grade_reasons": grade_reasons,
            "time_limit": self.time_limit_s,  # seconds: the task's max_steps control steps
        }
