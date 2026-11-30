from __future__ import annotations

import ctypes
import functools
import json
import os
import socket
import subprocess
import traceback
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing.connection import Connection
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pear.sim.schemas import EnvResult, ServerContext

if TYPE_CHECKING:  # an annotation only: its module imports this one
    from pear.sim.process import SimulatorProcess

# the function that names the kernel an OpenBLAS runs, by its build: numpy 1.x's (libopenblas64_, ILP64), an LP64 one,
# numpy 2.x's (libscipy_openblas64_) and scipy's (libscipy_openblas, the copy robosuite's numba OSC calls through
# scipy.linalg.cython_blas); each library exports one of them
OPENBLAS_CORENAME_FUNCTIONS = (
    "openblas_get_corename64_",
    "openblas_get_corename",
    "scipy_openblas_get_corename64_",
    "scipy_openblas_get_corename",
)


@functools.cache
def simulator_facts() -> dict[str, Any]:
    """Returns the facts of this simulator process that every episode's open carries back (its result's ``simulator``,
    which the call log writes, by which a replay runs the same kernels): the host it runs on (``sim_host``), its CPU
    (``cpu_model``) and the kernel OpenBLAS runs in it (``openblas_cores``), numpy's and scipy's, each asked of the
    library the process loaded. Read once per process, at its first open: a family's simulator loads its packages
    lazily (one loads scipy's OpenBLAS only as its controller first runs, in the open's reset), so a read at the
    process's start would miss them. scipy's is None in a process that never loaded it (a family whose simulator does
    not use scipy's BLAS); numpy's must be loaded (numpy is imported here) and raises if it is not numpy.libs' own."""
    import numpy  # noqa: F401  (its OpenBLAS, loaded with it)

    maps = Path("/proc/self/maps").read_text().splitlines()
    libraries = {Path(line.split()[-1]) for line in maps if "openblas" in line}
    cores: dict[str, str | None] = {}
    for package in ("numpy", "scipy"):
        loaded = [path for path in libraries if path.parent.name == f"{package}.libs"]
        if not loaded:
            cores[package] = None
            continue
        [path] = loaded
        library = ctypes.CDLL(str(path))  # the loaded library's handle: a library loaded already is not loaded again
        [name] = [name for name in OPENBLAS_CORENAME_FUNCTIONS if hasattr(library, name)]
        corename = getattr(library, name)
        corename.restype = ctypes.c_char_p
        cores[package] = corename().decode()
    if cores["numpy"] is None:
        raise RuntimeError(f"numpy's OpenBLAS (numpy.libs) is not loaded in the simulator process: {sorted(libraries)}")

    lscpu = subprocess.run(
        ["lscpu"], capture_output=True, text=True, check=True, env={**os.environ, "LC_ALL": "C"}
    ).stdout
    cpu_model = [line.partition(":")[2].strip() for line in lscpu.splitlines() if line.startswith("Model name:")][0]

    return {"sim_host": socket.gethostname(), "cpu_model": cpu_model, "openblas_cores": cores}


class BaseEnv(ABC):
    """The base of every family's env class: how a server sets up and runs its simulator processes, what a server needs
    from Ray, and the facts of its conversation that the environment tool shows the model."""

    # the dotted name of its kind's client class (the class itself would import Ray into the simulator processes)
    CLIENT_CLASS_PATH: str
    # what Ray reserves for each server: Ray places the servers on the machines that offer it
    SERVER_RESOURCES: dict[str, Any]
    # how long the servers may take to start all their processes (past it the run's start fails), and so any one start
    # of a process (past it the process counts as hung: it is killed and started again)
    START_TIMEOUT_S: float
    # the family's conversation (EnvironmentTool)
    SCHEMA: dict[str, tuple[str, ...]]  # the parts and the quantities an action sets
    # how an action ends, every outcome a result names but None (an action no controller ran): its controller's
    OUTCOMES: tuple[str, ...]
    # the frames' names, in the order of a result's images; a family whose episodes render different cameras names
    # those of each result (cameras)
    CAMERAS: tuple[str, ...]
    ENVIRONMENT_PROMPT: str  # the facts the protocol leaves out, in the family's words; empty: no ENVIRONMENT section
    LOG_KEYS: tuple[str, ...] = ()  # the keys of its results the call log records besides the protocol's

    @classmethod
    def server_n(cls, config: dict[str, Any], cluster_resources: dict[str, float]) -> int:
        """Returns how many servers a run with the tool config ``config`` starts on a Ray cluster that offers
        ``cluster_resources`` (by default the tool config's ``server_n``)."""
        return int(config["server_n"])

    @classmethod
    def server_resources(cls, config: dict[str, Any], index: int) -> dict[str, Any]:
        """Ray actor resource options for server ``index`` (by default ``SERVER_RESOURCES``)."""
        return cls.SERVER_RESOURCES

    @classmethod
    def server_gpu_ids(cls, config: dict[str, Any], index: int) -> list[int] | None:
        """Explicit NVML GPU indices for server ``index`` when it shares GPUs without claiming Ray ``num_gpus``
        (None: use ``ray.get_gpu_ids()``)."""
        return None

    @classmethod
    def session_cap(cls, config: dict[str, Any]) -> int | None:
        """Returns how many of a run's sessions the servers of the tool config ``config`` take at once (by default
        None: the family sets no cap)."""
        return None

    @classmethod
    def max_concurrent_open_n(cls, config: dict[str, Any]) -> int | None:
        """Returns how many episode opens a server of the tool config ``config`` runs at once; the others wait for one
        to end, before their own timeout starts (by default None: as many as the server has processes)."""
        return None

    @classmethod
    def episodes_per_process(cls, config: dict[str, Any]) -> int:
        """Returns how many episodes of a stateful env one start of a simulator process hosts, one after another,
        before its server starts it anew (by default 1: a process an episode)."""
        return 1

    @classmethod
    def process_affinity_key(cls, env_args: dict[str, Any]) -> str | None:
        """Optional affinity key of an episode's ``env_args``: when set, the pool keeps idle processes warm under
        their key and routes later episodes of the same key back to them (None: no affinity)."""
        return None

    @classmethod
    def max_processes_per_key(cls, config: dict[str, Any]) -> int | None:
        """Maximum concurrent episodes of the same affinity key across the pool (None: no per-key cap)."""
        return None

    @classmethod
    @abstractmethod
    def setup_env(cls, context: ServerContext) -> tuple[list[SimulatorProcess], int]:
        """Sets up the env for the server of ``context`` from the machine's variables: its simulator processes (each
        logging into context.log_dir) and what they share; returns the processes with how many of them may start at
        once."""

    @classmethod
    @contextmanager
    def process_context(cls, context_args: list[str]) -> Iterator[None]:
        """Starts what a simulator process needs before its first episode and stops it after its last (by default
        nothing); ``context_args`` are the process's command-line arguments after ``--``."""
        yield

    @classmethod
    @abstractmethod
    def run(cls, conn: Connection) -> None:
        """Replies to the server's requests on ``conn`` with envs of the class until the server closes the pipe."""

    @classmethod
    @abstractmethod
    def task_name(cls, env_args: dict[str, Any]) -> str:
        """Returns the task of an episode's env args, under which the progress panel counts its successes."""

    @classmethod
    def environment_prompt(cls, result: EnvResult) -> str:
        """Returns the family's facts for the episode of ``result``."""
        return cls.ENVIRONMENT_PROMPT

    @classmethod
    def cameras(cls, result: EnvResult) -> tuple[str, ...]:
        """Returns the names of the frames of ``result``, in the order of its images (by default CAMERAS)."""
        return cls.CAMERAS


class StatelessEnv(BaseEnv):
    """The base of an env whose process keeps nothing of an episode between calls: each call rebuilds the episode from
    its env args, replays its native actions and carries out one more action."""

    CLIENT_CLASS_PATH = "pear.sim.client.StatelessClient"
    ROLLOUT_TIMEOUT_S: float  # how long one call (a replay and an action) may take before its process counts as hung

    @abstractmethod
    def rollout(self, history: list[Any], action: Any) -> EnvResult:
        """Replays ``history`` (the native actions so far), carries out ``action`` (None: no action, the episode's
        initial observation) and returns the result."""

    @classmethod
    def run(cls, conn: Connection) -> None:
        env_by_args: dict[str, StatelessEnv] = {}  # each built when its first call comes
        conn.send("ready")

        while True:
            try:
                request = conn.recv()
            except EOFError:  # the server closed the pipe
                break

            try:
                args_key = json.dumps(request["env_args"], sort_keys=True)
                if args_key not in env_by_args:
                    env_by_args[args_key] = cls(**request["env_args"])
                reply = env_by_args[args_key].rollout(request["history"], request["action"])
                if request["action"] is None:  # an episode's open: with the facts of the process that simulates it
                    reply["simulator"] = simulator_facts()
            except InvalidStart as exc:  # reported to the client: the trajectory fails with it, its group dropped
                reply = {"invalid_start": str(exc)}
            except Exception:  # reported to the client: the trajectory fails with it
                reply = {"error": traceback.format_exc()}

            conn.send(reply)


class StatefulEnv(BaseEnv):
    """The base of an env that keeps one episode in its process from the open to the close; it raises EpisodeLost when
    the episode cannot go on."""

    CLIENT_CLASS_PATH = "pear.sim.client.StatefulClient"
    # the ops of the requests: a warm-up request (SimulatorProcess.warm_up) builds an episode as an open does, and its
    # reply holds nothing of it; a close request ends the episode of a process its server reuses (episodes_per_process)
    OPEN_OP = "open"
    STEP_OP = "step"
    WARM_UP_OP = "warm"
    CLOSE_OP = "close"
    # how long an open and a step may take before the server kills the process and the episode is lost (the wait for an
    # idle process does not count)
    OPEN_TIMEOUT_S: float
    STEP_TIMEOUT_S: float
    CLOSE_TIMEOUT_S = 300.0  # past this a close hangs: the process is killed and started again

    @abstractmethod
    def open(self) -> EnvResult:
        """Builds the episode and returns its initial observation."""

    @abstractmethod
    def step(self, action: Any) -> EnvResult:
        """Carries out ``action`` in the episode and returns its result."""

    @abstractmethod
    def close(self) -> None:
        """Releases the episode's scene, if it was built."""

    def close_episode(self) -> None:
        """Ends the current episode while keeping the env instance warm for another episode of the same affinity key;
        by default closes the env outright."""
        self.close()

    @classmethod
    def run(cls, conn: Connection) -> None:
        # the episodes of the process, one at a time: the env its open builds, until a close request closes it (the
        # server reuses the process) or the server closes the pipe; a warm-up request builds the episode, and its reply
        # holds nothing of it
        env = None
        env_key: str | None = None
        failed = False  # a request raised in the process: its state may be broken, so it ends at its episode's close
        conn.send("ready")  # past its start: its server may start the next process

        try:
            while True:
                try:
                    request = conn.recv()
                except EOFError:  # the episode's end: the server closed the pipe
                    break

                if request["op"] == cls.CLOSE_OP:  # the episode's end in a process the server reuses
                    if failed:
                        break
                    if request["keep_env"]:
                        env.close_episode()
                    else:
                        closing, env, env_key = env, None, None
                        closing.close()  # (raising: the process ends, and its server starts it anew)
                    conn.send({})
                    continue
                try:
                    if request["op"] == cls.STEP_OP:
                        reply = env.step(request["action"])
                    else:  # open or warm up
                        key = cls.process_affinity_key(request["env_args"])
                        if env is not None:
                            if key is None or key != env_key:
                                raise RuntimeError(
                                    f"warm process holds affinity key {env_key!r}, cannot open {key!r} without restart"
                                )
                        else:
                            env = cls(**request["env_args"])
                            env_key = key
                        result = env.open()  # an open's reply: with the facts of the process that simulates it
                        reply = {**result, "simulator": simulator_facts()} if request["op"] == cls.OPEN_OP else {}
                except EpisodeLost:  # the env cannot go on: the process ends, and its episode is lost
                    break
                except InvalidStart as exc:  # reported to the client, whose trajectory fails with it, its group dropped
                    failed = True
                    reply = {"invalid_start": str(exc)}
                except Exception:  # reported to the client, whose trajectory fails with it
                    failed = True
                    reply = {"error": traceback.format_exc()}

                conn.send(reply)
        finally:
            if env is not None:
                env.close()


class EpisodeLost(RuntimeError):
    """Raised when an episode cannot go on (its simulator process or server is gone, or its env gave up on it); its
    trajectory starts over in a new episode."""


class InvalidStart(RuntimeError):
    """Raised by an env that refuses the start its episode was given (its env args): every episode of them would be
    refused, so its trajectory fails at once, without the new episode a lost one starts over in, and with it its
    group, whose sessions share the start; the training's replay buffer drops the group for another start
    (PearAgentLoop.run). The client raises it with the env's message, and the process goes on."""
