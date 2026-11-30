from __future__ import annotations

import os
import shutil
import socket
from pathlib import Path

from pear.envs.robouniverse.env import RoboUniverseFrankaEnv
from pear.sim.process import SimulatorProcess
from pear.sim.schemas import ServerContext


class RoboUniverseProcesses:
    """A server's simulator processes (RoboUniverseFrankaEnv.setup_env), set up from its tool config and the
    ROBOUNIVERSE_* variables of its machine: each runs RoboUniverse's tasks in the robouni environment's Python (Isaac
    Sim 5.1) on its GPU, with a directory of its own on the machine's local disk (its task, its Kit portable root
    copied from the server's copy of the warm Kit seed, its render gate) and the render gate on its path."""

    # the processes of a server that may be starting at once: a start imports numpy and PEAR's modules alone, the
    # task's Kit starts in the open (whose number the tool config caps: opens_per_server)
    MAX_CONCURRENT_START_N = 16
    KIT_SEED = Path("tools") / "kit_seed" / "cache"  # the warm Kit portable root under ROBOUNIVERSE_ROOT
    GATE_DIR = Path(__file__).with_name("kit_hooks")  # the render gate's sitecustomize.py, on the processes' path
    # the frames the gate renders before a rendered capture that follows skipped ones: they clear RTX's temporal
    # history (the gated screen's oracle verdicts and steps matched the native's on 10 tasks with 2)
    RENDER_FLUSH = 2
    KIT_THREAD_N = 4  # Kit/TBB/USD/OpenBLAS threads per proc: avoids oversubscribing 180 cores across 48 Kit procs
    USD_THREAD_N = 4  # a process's OpenUSD (pxr.Work) threads: unset, one a core of the machine
    OMP_THREAD_N = 4
    # the variables of the server's environment a process goes without: the proxies (a task never reaches the
    # network: its assets come from the cache) and the GPU Ray gave the server (a task gives Kit its GPU by its NVML
    # index, ROBOUNIVERSE_GPU, among all of the machine's)
    DROPPED_VARIABLES = (
        "ALL_PROXY",
        "all_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "NO_PROXY",
        "no_proxy",
        "CUDA_VISIBLE_DEVICES",
    )

    def __init__(self, context: ServerContext, env_class: type[RoboUniverseFrankaEnv]) -> None:
        self.context = context
        self.env_class = env_class

        self.root = Path(os.environ["ROBOUNIVERSE_ROOT"])  # dataset/, asset_cache/, b1/notes_v3/, tools/kit_seed/
        self.python = Path(os.environ["ROBOUNIVERSE_PYTHON"])  # the robouni environment's
        self.processes_per_gpu = int(context.config["processes_per_gpu"])  # each hosting one episode at a time
        self.host = socket.gethostname().split(".")[0]
        # the server's directory on the machine's own disk, named by its GPUs: a server started on them later clears
        # what this one leaves
        self.local_dir = (
            Path(os.environ["ROBOUNIVERSE_LOCAL_DIR"]) / f"gpu{'-'.join(str(gpu) for gpu in context.gpu_ids)}"
        )

    def setup(self) -> tuple[list[SimulatorProcess], int]:
        """Returns the server's processes with how many of them may start at once, the Kit seed copied first."""
        self.context.log(
            f"processes on GPUs {self.context.gpu_ids} x {self.processes_per_gpu}, "
            f"{self.MAX_CONCURRENT_START_N} starting at once"
        )
        shutil.rmtree(self.local_dir, ignore_errors=True)  # an earlier server's on these GPUs: died with it
        # once from the shared disk; each episode's open copies it into its process's portable root
        shutil.copytree(self.root / self.KIT_SEED, self.local_dir / "kit_seed")

        processes = []
        for gpu in self.context.gpu_ids:
            for number in range(self.processes_per_gpu):
                name = f"{self.host}-g{gpu}-p{number}"
                process_dir = self.local_dir / name
                process_dir.mkdir()
                processes.append(
                    SimulatorProcess(
                        name,
                        self.env_class,
                        str(self.python),
                        [],
                        self.variables(gpu, process_dir),
                        process_dir,
                        self.context.log_dir,
                    )
                )

        return processes, self.MAX_CONCURRENT_START_N

    def variables(self, gpu: int, process_dir: Path) -> dict[str, str]:
        """The variables of a process on GPU ``gpu`` (its NVML index) with its directory ``process_dir``."""
        variables = {name: value for name, value in os.environ.items() if name not in self.DROPPED_VARIABLES}
        variables.update(
            {
                # the Python's environment first: its tools as its own
                "PATH": f"{self.python.parent}:{os.environ['PATH']}",
                "PYTHONPATH": str(self.GATE_DIR),  # its sitecustomize: in every interpreter of the task
                # CUDA numbers the GPUs as NVML does, by their PCI bus ids: the task's device is NVML's index
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "OMNI_KIT_USER_CACHE": str(process_dir / "kit_cache"),  # Kit's portable root, the process's own
                "OMNI_KIT_ACCEPT_EULA": "YES",
                "OMNI_KIT_ALLOW_ROOT": "1",
                "PXR_WORK_THREAD_LIMIT": str(self.USD_THREAD_N),
                "OMP_NUM_THREADS": str(self.OMP_THREAD_N),
                "RU_RENDER_GATE": str(process_dir / "render_gate"),
                "RU_RENDER_FLUSH": str(self.RENDER_FLUSH),
                "RU_KIT_THREADS": str(self.KIT_THREAD_N),
                "ROBOUNIVERSE_ROOT": str(self.root),
                "ROBOUNIVERSE_GPU": str(gpu),
                "ROBOUNIVERSE_PROCESS_DIR": str(process_dir),
                "ROBOUNIVERSE_KIT_SEED": str(self.local_dir / "kit_seed"),
            }
        )

        return variables
