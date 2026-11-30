from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from pear.envs.robouniverse.env import RoboUniverseFrankaEnv
from pear.envs.robouniverse.processes import RoboUniverseProcesses
from pear.sim.schemas import ServerContext
from repository import REPO

GATE_DIR = REPO / "pear" / "envs" / "robouniverse" / "kit_hooks"


class Setup:
    """A robouniverse server's side on this machine: the data root with its Kit seed, the robouni Python, the
    machine's local directory, and a server environment with the proxies and the GPU Ray gave it."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        self.root = tmp_path / "robouniverse"
        (self.root / "tools" / "kit_seed" / "cache" / "Kit").mkdir(parents=True)
        (self.root / "tools" / "kit_seed" / "cache" / "Kit" / "shaders.bin").write_text("warm")
        self.python = tmp_path / "robouni" / "bin" / "python"
        self.local_dir = tmp_path / "local" / "gpu1"  # in the machine's local directory, named by the server's GPU
        self.log: list[str] = []
        self.context = ServerContext({"processes_per_gpu": 3}, tmp_path / "logs", [1], self.log.append)
        for name, value in {
            "ROBOUNIVERSE_ROOT": str(self.root),
            "ROBOUNIVERSE_PYTHON": str(self.python),
            "ROBOUNIVERSE_LOCAL_DIR": str(tmp_path / "local"),
            "PATH": "/usr/bin",
            "CUDA_VISIBLE_DEVICES": "1",  # Ray's, for the server's GPU
            "http_proxy": "http://proxy:3128",
            "ALL_PROXY": "socks5://proxy:1080",
        }.items():
            monkeypatch.setenv(name, value)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    return Setup(tmp_path, monkeypatch)


def test_every_process_runs_the_robouni_python_with_a_directory_of_its_own_and_the_render_gate(setup):
    (setup.local_dir / "host-g1-p0" / "work").mkdir(parents=True)  # an earlier server's on this GPU

    processes, max_concurrent_start_n = RoboUniverseFrankaEnv.setup_env(setup.context)

    host = socket.gethostname().split(".")[0]
    assert [process.name for process in processes] == [f"{host}-g1-p{number}" for number in range(3)]
    assert max_concurrent_start_n == RoboUniverseProcesses.MAX_CONCURRENT_START_N
    # the Kit seed, copied once from the shared disk into the server's directory
    seed = setup.local_dir / "kit_seed"
    assert (seed / "Kit" / "shaders.bin").read_text() == "warm"
    process = processes[2]
    process_dir = setup.local_dir / process.name
    assert (
        process.command[0] == str(setup.python)
        and process.command[-1] == f"{RoboUniverseFrankaEnv.__module__}.RoboUniverseFrankaEnv"
    )
    assert (process.cwd, process.context_args) == (process_dir, []) and process_dir.is_dir()
    assert not (setup.local_dir / "host-g1-p0" / "work").exists()
    variables = process.variables
    assert variables["PYTHONPATH"] == f"{REPO}:{GATE_DIR}" and (GATE_DIR / "sitecustomize.py").is_file()
    assert variables["PATH"] == f"{setup.python.parent}:/usr/bin"  # the environment's tools first
    assert variables["ROBOUNIVERSE_GPU"] == "1" and variables["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert variables["ROBOUNIVERSE_PROCESS_DIR"] == str(process_dir)
    assert variables["ROBOUNIVERSE_ROOT"] == str(setup.root) and variables["ROBOUNIVERSE_KIT_SEED"] == str(seed)
    assert variables["OMNI_KIT_USER_CACHE"] == str(process_dir / "kit_cache")  # its own portable root
    assert variables["RU_RENDER_GATE"] == str(process_dir / "render_gate") and variables["RU_RENDER_FLUSH"] == "2"
    assert (variables["OMNI_KIT_ACCEPT_EULA"], variables["OMNI_KIT_ALLOW_ROOT"]) == ("YES", "1")
    assert (variables["PXR_WORK_THREAD_LIMIT"], variables["OMP_NUM_THREADS"], variables["RU_KIT_THREADS"]) == (
        "4",
        "4",
        "4",
    )
    assert variables["OPENBLAS_CORETYPE"] in ("Prescott", "ARMV8")  # as SimulatorProcess pins it


def test_no_process_gets_the_server_s_gpu_restriction_or_its_proxies(setup):
    processes, _ = RoboUniverseFrankaEnv.setup_env(setup.context)

    for process in processes:
        # Kit's Vulkan sees every GPU whatever CUDA_VISIBLE_DEVICES says: the task's device is the NVML index
        assert "CUDA_VISIBLE_DEVICES" not in process.variables
        assert not any(name.lower().endswith("_proxy") for name in process.variables)
    assert len({process.variables["OMNI_KIT_USER_CACHE"] for process in processes}) == len(processes)


def run_process_context(body: str) -> subprocess.CompletedProcess:
    """A simulator process's end (process_context) in a process of its own, in a session of its own as its server
    starts it, after ``body``; it prints the pid of a Kit child it started first."""
    script = textwrap.dedent(
        f"""
        import subprocess
        from pear.envs.robouniverse.env import RoboUniverseFrankaEnv
        kit = subprocess.Popen(["sleep", "600"])  # a task's Kit child, in the process's group
        print(kit.pid, flush=True)
        with RoboUniverseFrankaEnv.process_context([]):
            {body}
        print("after the context", flush=True)
        """
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )


def ended(pid: int) -> bool:
    """Whether ``pid`` ended: gone, or a zombie no one reaped yet."""
    stat = Path(f"/proc/{pid}/stat")
    try:
        return stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


@pytest.mark.skipif(sys.platform != "linux", reason="the process's end reads /proc")
def test_a_process_s_end_kills_its_group_s_kit_child_and_exits_at_once():
    done = run_process_context("pass")

    assert done.returncode == 0 and "after the context" not in done.stdout
    assert ended(int(done.stdout.split()[0]))


@pytest.mark.skipif(sys.platform != "linux", reason="the process's end reads /proc")
def test_a_process_whose_requests_loop_raised_exits_1_with_its_traceback():
    done = run_process_context("raise OSError('the pipe broke')")

    assert done.returncode == 1 and "OSError: the pipe broke" in done.stderr
    assert ended(int(done.stdout.split()[0]))


# Kit's modules as the render gate meets them: SimulationApp, whose start puts Kit's own finder first on the import
# path (it loads the extensions' modules itself, as here through the path finder, past the gate's hook if that came
# second), SimulationContext and Replicator's orchestrator, and the stage of omni.usd and pxr's transforms
FAKE_KIT = {
    "isaacsim/__init__.py": "",
    "isaacsim/simulation_app.py": """
        import importlib.machinery
        import sys

        class OmniFinder:
            def find_spec(self, name, path=None, target=None):
                if name.startswith(("omni.replicator", "isaacsim.core")):
                    return importlib.machinery.PathFinder.find_spec(name, path)
                return None

        class SimulationApp:
            def __init__(self, config):
                sys.meta_path.insert(0, OmniFinder())
    """,
    "isaacsim/core/__init__.py": "",
    "isaacsim/core/api/__init__.py": "",
    "isaacsim/core/api/simulation_context/__init__.py": "",
    "isaacsim/core/api/simulation_context/simulation_context.py": """
        CALLS = []

        class SimulationContext:
            def render(self, mode="default"):
                CALLS.append(mode)
    """,
    "omni/__init__.py": "",
    "omni/replicator/__init__.py": "",
    "omni/replicator/core/__init__.py": "",
    "omni/replicator/core/scripts/__init__.py": "",
    "omni/replicator/core/scripts/orchestrator.py": """
        CALLS = []

        def step(delta_time=None, rt_subframes=-1, pause_timeline=True):
            CALLS.append(rt_subframes)
    """,
    "omni/usd/__init__.py": """
        class Prim:
            def __init__(self, path):
                self.path = path

            def GetName(self):
                return self.path.rsplit("/", 1)[1]

            def GetPath(self):
                return self.path

        class Stage:
            PATHS = ["/World", "/World/Franka", "/World/Franka/panda_link0", "/World/Franka/panda_link0/visuals",
                     "/World/Franka/panda_link0/visuals/panda_link0", "/World/Table"]

            def Traverse(self):
                return [Prim(path) for path in self.PATHS]

            def GetPrimAtPath(self, path):
                return Prim(path)

        STAGE = [None]

        class Context:
            def get_stage(self):
                return STAGE[0]

        def get_context():
            return Context()
    """,
    "pxr/__init__.py": """
        MATRICES = {"/World/Franka/panda_link0": [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0.4, -0.3, 0.8, 1]]}

        class Usd:
            class TimeCode:
                @staticmethod
                def Default():
                    return "default"

        class UsdGeom:
            class Xformable:
                def __init__(self, prim):
                    self.prim = prim

                def ComputeLocalToWorldTransform(self, time):
                    return MATRICES[self.prim.path]
    """,
}
GATE_PROBE = """
import inspect
import json
import sys
from pathlib import Path

gate = Path(sys.argv[1])
base_pose = gate.with_name("base_pose.json")
from isaacsim.simulation_app import SimulationApp

SimulationApp({"headless": True})
from isaacsim.core.api.simulation_context import simulation_context
import omni.replicator.core.scripts.orchestrator as orchestrator
import omni.usd

context = simulation_context.SimulationContext()
out = {"signature": str(inspect.signature(orchestrator.step)), "first_finder": type(sys.meta_path[0]).__name__}
gate.write_bytes(b"0")
context.render()
orchestrator.step(rt_subframes=4)
out["skipped"] = [list(simulation_context.CALLS), list(orchestrator.CALLS)]
gate.write_bytes(b"1")
orchestrator.step(rt_subframes=4)
out["rendered"] = list(orchestrator.CALLS)
out["base_pose_without_a_stage"] = base_pose.exists()
omni.usd.STAGE[0] = omni.usd.Stage()
context.render()
out["base_pose"] = json.loads(base_pose.read_text())
out["counts"] = gate.with_name(gate.name + ".counts").read_text()
print(json.dumps(out))
"""


def test_the_render_gate_skips_kit_s_renders_flushes_after_them_and_records_the_base_pose(tmp_path):
    for name, text in FAKE_KIT.items():
        (tmp_path / "kit" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "kit" / name).write_text(textwrap.dedent(text))
    gate = tmp_path / "process" / "render_gate"
    gate.parent.mkdir()
    gate.write_bytes(b"1")

    done = subprocess.run(
        [sys.executable, "-c", GATE_PROBE, str(gate)],
        env={
            **os.environ,
            "PYTHONPATH": f"{GATE_DIR}:{tmp_path / 'kit'}",  # the gate's sitecustomize first, as a process has it
            "RU_RENDER_GATE": str(gate),
            "RU_RENDER_FLUSH": "2",
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )

    out = json.loads(done.stdout)
    # its hook back in front of Kit's finder, which would load the modules unpatched; their signatures kept
    assert (
        out["first_finder"] == "Hook" and out["signature"] == "(delta_time=None, rt_subframes=-1, pause_timeline=True)"
    )
    assert out["skipped"] == [[], []]  # b"0": neither ran
    assert out["rendered"] == [4, 4, 4]  # b"1" after a skipped one: 2 flushes, then the capture
    # a render's record of the base, once a stage holds it: the robot's link, not a visual inside it named alike
    assert not out["base_pose_without_a_stage"]
    assert out["base_pose"] == {
        "prims": [
            {
                "path": "/World/Franka/panda_link0",
                "matrix": [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0.4, -0.3, 0.8, 1]],
            }
        ]
    }
    assert out["counts"] == "2 2\n"  # the wrapped calls executed and skipped


def test_the_render_gate_does_nothing_in_a_process_without_its_file():
    done = subprocess.run(
        [sys.executable, "-c", "import sys; print(type(sys.meta_path[0]).__name__)"],
        env={**{k: v for k, v in os.environ.items() if k != "RU_RENDER_GATE"}, "PYTHONPATH": str(GATE_DIR)},
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )

    assert done.stdout.strip() != "Hook"
