from __future__ import annotations

import os
import pickle
import re
import shutil
import socket
import subprocess
import time
from pathlib import Path

from pear.envs.galaxea_dojo.env import GalaxeaDojoEnv
from pear.envs.galaxea_dojo.mps import MPSDaemon
from pear.sim.env import StatefulEnv
from pear.sim.process import SimulatorProcess
from pear.sim.schemas import ServerContext


class GalaxeaDojoProcesses:
    """A server's simulator processes (GalaxeaDojoEnv.setup_env), set up from its tool config and the GALAXEA_DOJO_*
    variables of its machine: each runs galaxea_dojo's checkout in its Python, sharing the server's Warp kernel cache
    (filled by its warm-up) and its GPUs' MPS daemons; under rtx each has a driver shader cache of its own, a copy of
    the warm-up's, and opens its own GPU's device file alone."""

    MAX_CONCURRENT_START_N = 8  # the processes of a server that may be starting at once
    # the processes of one MPS daemon, by renderer: its MPS server takes 48 client contexts ("Maximum number of clients
    # (48) reached" refuses the next), a warp process opens one and an rtx process two (its renderer's, compute and
    # graphics, besides the simulation's); 32 contexts a daemon leave room for the processes a server restarts after
    # their episodes, whose new contexts may come before the old ones are gone
    PROCESSES_PER_MPS_DAEMON = {"warp": 32, "rtx": 16}
    WARP_CACHE_DIR_NAME = "warp"  # the server's Warp kernel cache (WARP_CACHE_PATH)
    # the rtx processes' driver shader caches (OVRTX_SHADER_CACHE_PATH), the warm-up's and one a process: the driver
    # gives a cache file to one process at a time, and a process that finds it taken starts an empty one and compiles
    # the renderer's ray-tracing pipelines anew (a Microwave build's first frame: 121 s, 941 CPU s and 6 GB more host
    # memory, against 2.7 s and 3 CPU s warm; 32 processes of a GPU building at once on one cache: 1 built in 20
    # minutes, on copies of it: all 32 in 105 s). A process starts again only after its last start ended, so it never
    # meets itself on its cache
    RTX_SHADER_CACHE_DIR_NAME = "rtx_shader_cache"
    # the rtx processes' cache of the renderer's derived assets (DOJO_RTX_CACHE_DIR: compact PBR textures, binary .usdc
    # visual mesh banks and normal overlays), the server's on the machine's own disk, filled by its warm-up (its
    # writes are atomic): galaxea_dojo puts it in the checkout's .tmp otherwise, one directory for every machine
    RTX_CACHE_DIR_NAME = "rtx_cache"
    # the rtx processes' derived-data store (UJITSO_DATASTORE_CONFIG), one a GPU on the machine's own disk: ovrtx keeps
    # it in the checkout's .runtime otherwise, one store for every machine's processes, which holds 256 of them at
    # most ("Failed to acquire exclusive lock to data store (256>=256)": the others run without it)
    RTX_DATASTORE_DIR_NAME = "rtx_datastore"
    # an rtx process opens its own GPU's device file alone: the NVIDIA driver's Vulkan otherwise opens every GPU of the
    # machine and keeps objects on each, and the driver serializes the calls of all of a machine's processes on one
    # lock (its RM API lock, the GPUs' firmware RPCs under it): 256 rtx processes of a machine opening 64 at once
    # waited on it, a median 267 s from a process's start to its renderer's devices (4 s on a quiet machine), and 154
    # of the 256 opened in 20 minutes. The shim, compiled at the server's setup and preloaded, refuses the other GPUs'
    # files as a device cgroup granting one GPU does
    NVIDIA_ONE_GPU_SHIM = Path(__file__).with_name("nvidia_one_gpu.c")
    NVIDIA_GPUS_DIR = Path("/proc/driver/nvidia/gpus")  # the driver's facts of each GPU, by its PCI bus id
    NVIDIA_VERSION_FILE = Path("/proc/driver/nvidia/version")  # the kernel driver's version
    # the warm caches' seeds on the shared disk (GALAXEA_DOJO_CACHE_SEEDS; unset: none), one by renderer, GPU model,
    # driver and galaxea_dojo commit: a server copies its seed into its caches instead of warming up (Warp's kernels,
    # the rtx pipelines and derived assets: 8 minutes cold, seconds from a seed), and once warmed up one server publishes
    # its caches as the seed (_publish_seed), whose complete file says it is whole
    CACHE_SEEDS_VARIABLE = "GALAXEA_DOJO_CACHE_SEEDS"
    SEED_COMPLETE = "complete"  # a seed's last file: its host and time
    OMP_THREAD_N = 1  # a process's OpenMP threads
    # a process's OpenUSD (pxr.Work) threads: unset, its TBB pool takes every core of the machine (179 workers on 180
    # cores) and spins between USD's small tasks, 85-90% of a build's CPU (a Microwave build alone: warp 152 CPU s, 13
    # with 4; rtx 96, 21), so a machine's processes building at once starve each other
    USD_THREAD_N = 4
    # the CPU code path of torch's MKL, the same on every machine: it picks one by the CPU otherwise, and the
    # controller's arithmetic would differ in its last bits between machines (SimulatorProcess pins OpenBLAS's kernel);
    # galaxea_dojo's assets read where the checkout links them (its NAS tree), never staged into the checkout's .tmp by
    # a machine's processes at once
    PINNED_VARIABLES = {"MKL_CBWR": "COMPATIBLE", "GALAXEA_DOJO_ASSET_STAGE": "nas"}
    # the ovrtx the rtx renderer takes, first on the processes' path: the Python's own with its DLSS ray reconstruction
    # library pinned to 310.1.0, in the checkout (scripts/galaxea_dojo_rtx_site.sh makes it); the library ovrtx ships
    # fails at every frame on these machines' driver
    RTX_SITE = ".runtime/ovrtx_dlss_rr"

    def __init__(self, context: ServerContext, env_class: type[GalaxeaDojoEnv]) -> None:
        self.context = context
        self.env_class = env_class

        self.root = Path(os.environ["GALAXEA_DOJO_ROOT"])  # galaxea_dojo's checkout, its assets linked
        self.python = Path(os.environ["GALAXEA_DOJO_PYTHON"])  # the Python of its Isaac Lab, Newton and torch
        self.processes_per_gpu = int(context.config["processes_per_gpu"])  # each hosting one episode
        self.renderer = context.config["renderer"]  # one of the env class's RENDERERS
        if self.renderer not in env_class.RENDERERS:
            raise ValueError(f"renderer {self.renderer!r} in the tool config: one of {list(env_class.RENDERERS)}")
        self.python_path = str(self.root)  # galaxea_dojo's checkout, after the rtx renderer's ovrtx
        if self.renderer == "rtx":
            site = self.root / self.RTX_SITE
            if not (site / "ovrtx").is_dir():
                raise FileNotFoundError(
                    f"{site}/ovrtx, the rtx renderer's: make it with scripts/galaxea_dojo_rtx_site.sh"
                )
            self.python_path = f"{site}:{self.root}"
            # the GPUs' device minors by their index in NVML's order (the GPU ids'), which is their PCI bus ids' order
            self.gpu_minors = [
                re.search(r"Device Minor:\s*(\d+)", (bus / "information").read_text()).group(1)
                for bus in sorted(self.NVIDIA_GPUS_DIR.iterdir())
            ]
        self.host = socket.gethostname().split(".")[0]
        # the server's caches on the machine's own disk, named by its GPUs: a server started on them later clears what
        # this one leaves
        self.local_dir = (
            Path(os.environ["GALAXEA_DOJO_LOCAL_DIR"]) / f"gpu{'-'.join(str(gpu) for gpu in context.gpu_ids)}"
        )

    def setup(self) -> tuple[list[SimulatorProcess], int]:
        """Returns the server's processes with how many of them may start at once, their cache filled first."""
        self.context.log(
            f"processes on GPUs {self.context.gpu_ids} x {self.processes_per_gpu}, renderer {self.renderer}, "
            f"{self.MAX_CONCURRENT_START_N} starting at once"
        )

        shutil.rmtree(self.local_dir, ignore_errors=True)  # an earlier server's on these GPUs: died with it
        (self.local_dir / self.WARP_CACHE_DIR_NAME).mkdir(parents=True)
        if self.renderer == "rtx":
            (self.local_dir / self.RTX_SHADER_CACHE_DIR_NAME / "warm-up").mkdir(parents=True)
            for gpu in self.context.gpu_ids:
                (self.local_dir / self.RTX_DATASTORE_DIR_NAME / str(gpu)).mkdir(parents=True)
            subprocess.run(
                [
                    "gcc",
                    "-shared",
                    "-fPIC",
                    "-O2",
                    "-o",
                    str(self.local_dir / "nvidia_one_gpu.so"),
                    str(self.NVIDIA_ONE_GPU_SHIM),
                    "-ldl",
                ],
                check=True,
            )
        # where galaxea_dojo writes its run records: the checkout's outputs/, or the machine's directory it links to
        (self.root / "outputs").resolve().mkdir(parents=True, exist_ok=True)
        seed = self._cache_seed()
        if seed is not None and (seed / self.SEED_COMPLETE).exists():
            for name in self._seeded_caches():
                if (seed / name).is_dir():
                    shutil.copytree(seed / name, self.local_dir / name, dirs_exist_ok=True)
            self.context.log(f"seeded the caches from {seed}")
        else:
            self._warm_up()
            if seed is not None:
                self._publish_seed(seed)

        return self._processes(), self.MAX_CONCURRENT_START_N

    def _seeded_caches(self) -> list[str]:
        """The caches a seed holds, by their paths under the server's local directory."""
        if self.renderer == "rtx":
            return [self.WARP_CACHE_DIR_NAME, f"{self.RTX_SHADER_CACHE_DIR_NAME}/warm-up", self.RTX_CACHE_DIR_NAME]
        return [self.WARP_CACHE_DIR_NAME]

    def _cache_seed(self) -> Path | None:
        """The seed of the server's caches (renderer, GPU model, driver, galaxea_dojo commit), None without seeds."""
        if self.CACHE_SEEDS_VARIABLE not in os.environ:
            return None
        bus = sorted(self.NVIDIA_GPUS_DIR.iterdir())[self.context.gpu_ids[0]]  # NVML's order: the PCI bus ids'
        model = re.search(r"Model:\s*(.+)", (bus / "information").read_text()).group(1).strip().replace(" ", "_")
        driver = re.search(r"Kernel Module.*?\s(\d+\.\d+(?:\.\d+)?)\s", self.NVIDIA_VERSION_FILE.read_text()).group(1)
        commit = subprocess.run(
            ["git", "-C", str(self.root), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        return Path(os.environ[self.CACHE_SEEDS_VARIABLE]) / f"{self.renderer}-{model}-{driver}-{commit}"

    def _publish_seed(self, seed: Path) -> None:
        """Publishes the server's warm caches as ``seed``, unless another server publishes it: the one whose mkdir of
        the seed's lock directory succeeds writes the seed in place, its complete file last (no rename: on RapidFS a
        renamed directory's old name comes back, and a directory holding it cannot be removed). A server that dies
        while publishing leaves the lock: nobody publishes that seed until the lock is removed, and servers warm up. A
        failed publish costs the next start its seed, never this server its start."""
        lock = seed.with_name(f"{seed.name}.lock")
        try:
            lock.mkdir(parents=True)
        except FileExistsError:  # another server publishes it, or did
            return
        try:
            for name in self._seeded_caches():
                if (self.local_dir / name).is_dir():
                    shutil.copytree(self.local_dir / name, seed / name, dirs_exist_ok=True)
            (seed / self.SEED_COMPLETE).write_text(f"{self.host} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        except OSError as exc:
            self.context.log(f"could not publish the caches as {seed}: {exc!r}")
            return
        self.context.log(f"published the caches as {seed}")

    def variables(self, gpu: int, mps_daemon: MPSDaemon | None) -> dict[str, str]:
        """The variables of a process on GPU ``gpu`` (with the MPS daemon ``mps_daemon``, if any); raises ValueError
        when the machine set one of PINNED_VARIABLES to another value."""
        for name, value in self.PINNED_VARIABLES.items():
            if name in os.environ and os.environ[name] != value:
                raise ValueError(f"{name}={os.environ[name]} in the environment: the simulators run with {value}")

        variables = {
            **self.PINNED_VARIABLES,
            **(mps_daemon.variables() if mps_daemon else os.environ),
            # the GPU by its index in NVML's order, which Ray's GPU ids follow (Warp finds no device by a GPU's UUID); a
            # daemon's MPS server exposes its one GPU as device 0, and so does the driver to an rtx process, which opens
            # its GPU's device file alone (CUDA numbers the GPUs it can open)
            "CUDA_VISIBLE_DEVICES": "0" if mps_daemon or self.renderer == "rtx" else str(gpu),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "WARP_CACHE_PATH": str(self.local_dir / self.WARP_CACHE_DIR_NAME),
            # the Python's environment first: its tools (ninja among them) as its own
            "PATH": f"{self.python.parent}:{os.environ['PATH']}",
            "PYTHONPATH": self.python_path,
            "GALAXEA_DOJO_RENDERER": self.renderer,  # the env's renderer option (GalaxeaDojoEnv.RENDERERS)
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": str(self.OMP_THREAD_N),
            "PXR_WORK_THREAD_LIMIT": str(self.USD_THREAD_N),
            # galaxea_dojo records its checkout's git status at every build: without the index's lock, which the
            # processes of a machine would contend for and one killed in its build would leave behind
            "GIT_OPTIONAL_LOCKS": "0",
        }
        if self.renderer == "rtx":
            variables["DOJO_RTX_CACHE_DIR"] = str(self.local_dir / self.RTX_CACHE_DIR_NAME)
            variables["UJITSO_DATASTORE_CONFIG"] = f"local://{self.local_dir / self.RTX_DATASTORE_DIR_NAME / str(gpu)}"
            variables["LD_PRELOAD"] = str(self.local_dir / "nvidia_one_gpu.so")
            variables["GALAXEA_DOJO_NVIDIA_MINOR"] = self.gpu_minors[gpu]
        return variables

    def _warm_up(self) -> None:
        """Fills the server's Warp kernel cache in processes of its own on the server's first GPU: each builds one of
        the env class's warm-up episodes (WARM_UP_EPISODES) and takes one action that changes nothing, whose control
        step and frames compile the kernels the build does not; raises RuntimeError if one failed."""
        hold = {part: dict.fromkeys(quantities, 0.0) for part, quantities in self.env_class.SCHEMA.items()}
        variables = self.variables(self.context.gpu_ids[0], None)
        if self.renderer == "rtx":  # its frames fill the shader cache the server's processes start from
            variables["OVRTX_SHADER_CACHE_PATH"] = str(self.local_dir / self.RTX_SHADER_CACHE_DIR_NAME / "warm-up")
        start_time = time.monotonic()
        for number, env_args in enumerate(self.env_class.WARM_UP_EPISODES):
            process = SimulatorProcess(
                f"{self.host}-warm-up{number}",
                self.env_class,
                str(self.python),
                [],
                variables,
                self.root,
                self.context.log_dir,
            )
            requests = [
                {"op": StatefulEnv.WARM_UP_OP, "env_args": env_args},
                {"op": StatefulEnv.STEP_OP, "action": hold},
            ]

            process.start()
            try:
                error = None if process.wait_ready(None) else "it ended in its start"
                for request in requests:
                    if error is None:
                        error = pickle.loads(process.call(request, None)).get("error")
            except (EOFError, OSError):  # it ended in a request
                error = f"it ended in a request ({process.poll()})"
            finally:
                process.close()
                process.wait_or_kill(None)  # it closes the episode and exits
            if error is not None:
                raise RuntimeError(f"the warm-up of {env_args} failed: {error}; see {process.log_path}")
        caches = "Warp's kernel cache and the shader cache" if self.renderer == "rtx" else "Warp's kernel cache"
        self.context.log(f"warmed up {caches} in {time.monotonic() - start_time:.0f}s")

    def _processes(self) -> list[SimulatorProcess]:
        """The server's processes, its GPUs' MPS daemons started for them (and under rtx their shader caches copied
        from the warm-up's)."""
        processes, per_daemon = [], self.PROCESSES_PER_MPS_DAEMON[self.renderer]
        for gpu in self.context.gpu_ids:
            for number in range(self.processes_per_gpu):
                # without MPS the GPU time-slices among the processes' contexts and every control step waits its turn
                if number % per_daemon == 0:
                    label = f"{self.host}-g{gpu}-{number // per_daemon}"
                    mps_daemon = MPSDaemon(
                        self.local_dir / "mps" / label, self.context.log_dir / f"mps-{label}.log", gpu
                    )
                    mps_daemon.start()
                name = f"{self.host}-g{gpu}-p{number}"
                variables = self.variables(gpu, mps_daemon)
                if self.renderer == "rtx":
                    shader_cache = self.local_dir / self.RTX_SHADER_CACHE_DIR_NAME / name
                    shutil.copytree(self.local_dir / self.RTX_SHADER_CACHE_DIR_NAME / "warm-up", shader_cache)
                    variables["OVRTX_SHADER_CACHE_PATH"] = str(shader_cache)
                processes.append(
                    SimulatorProcess(
                        name, self.env_class, str(self.python), [], variables, self.root, self.context.log_dir
                    )
                )

        return processes
