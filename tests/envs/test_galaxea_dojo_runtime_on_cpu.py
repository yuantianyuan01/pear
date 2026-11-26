from __future__ import annotations

import os
import pickle
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from pear.envs.galaxea_dojo import processes as galaxea_dojo_processes
from pear.envs.galaxea_dojo.env import GalaxeaDojoArxEnv, GalaxeaDojoFrankaEnv
from pear.envs.galaxea_dojo.processes import GalaxeaDojoProcesses
from pear.sim.process import SimulatorProcess
from pear.sim.schemas import ServerContext
from repository import REPO

PROCESSES_PER_GPU = 40  # a server's processes in the tests' tool config: three rtx MPS daemons' worth, two warp ones'


class FakeMps:
    """An MPS control daemon as GalaxeaDojoProcesses starts it: the GPUs of those started, in order."""

    started: list[int] = []

    def __init__(self, pipe_dir: Path, log_path: Path, gpu: int) -> None:
        self.pipe_dir, self.gpu = pipe_dir, gpu

    def start(self) -> None:
        self.started.append(self.gpu)

    def variables(self) -> dict[str, str]:
        return {"CUDA_MPS_PIPE_DIRECTORY": str(self.pipe_dir), "PATH": "/usr/bin"}


class Setup:
    """galaxea_dojo's side of a server on this machine (MPS stood in for), its node's settings in the environment; the
    server's warm-up processes reply ``warm_up_replies`` in turn."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(galaxea_dojo_processes, "MPSDaemon", FakeMps)
        monkeypatch.setattr(FakeMps, "started", [])
        self.server_log: list[str] = []
        # a server on the node's second GPU, with its tool config
        self.context = ServerContext(
            {"processes_per_gpu": PROCESSES_PER_GPU, "renderer": "rtx"}, tmp_path / "logs", [1], self.server_log.append
        )
        self.root = tmp_path / "galaxea_dojo"
        # galaxea_dojo's outputs/, a link to the machine's own directory
        self.root.mkdir()
        (self.root / GalaxeaDojoProcesses.RTX_SITE / "ovrtx").mkdir(parents=True)  # the rtx renderer's ovrtx
        (self.root / "outputs").symlink_to(tmp_path / "machine_outputs")
        self.python = tmp_path / "isaaclab3" / "bin" / "python"
        monkeypatch.setenv("GALAXEA_DOJO_ROOT", str(self.root))
        monkeypatch.setenv("GALAXEA_DOJO_PYTHON", str(self.python))
        monkeypatch.setenv("GALAXEA_DOJO_LOCAL_DIR", str(tmp_path / "local"))
        monkeypatch.setenv("PATH", "/usr/bin")
        self.local_dir = tmp_path / "local" / "gpu1"  # in the node's local directory, named by the server's GPU
        # the machine's two GPUs as the driver lists them, by PCI bus id, with device minors unlike their indices
        gpus = tmp_path / "nvidia_gpus"
        for bus, minor in [("0000:63:00.0", 4), ("0000:67:00.0", 2)]:
            (gpus / bus).mkdir(parents=True)
            (gpus / bus / "information").write_text(f"Model: \t\t NVIDIA B20Z\nDevice Minor: \t {minor}\n")
        monkeypatch.setattr(GalaxeaDojoProcesses, "NVIDIA_GPUS_DIR", gpus)
        version = tmp_path / "nvidia_version"
        version.write_text("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.159.04  Release Build\n")
        monkeypatch.setattr(GalaxeaDojoProcesses, "NVIDIA_VERSION_FILE", version)
        self.warm_ups: list[SimulatorProcess] = []
        self.requests: list[dict] = []
        self.replies: list[dict] = []
        monkeypatch.setattr(SimulatorProcess, "start", lambda process: self.warm_ups.append(process))
        monkeypatch.setattr(SimulatorProcess, "wait_ready", lambda process, timeout: True)
        monkeypatch.setattr(SimulatorProcess, "call", self.reply)
        monkeypatch.setattr(SimulatorProcess, "close", lambda process: None)
        monkeypatch.setattr(SimulatorProcess, "wait_or_kill", lambda process, timeout: None)
        monkeypatch.setattr(SimulatorProcess, "poll", lambda process: 0)

    def reply(self, request: dict, timeout: float | None) -> bytes:
        self.requests.append(request)
        return pickle.dumps(self.replies.pop(0) if self.replies else {})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    return Setup(tmp_path, monkeypatch)


def test_every_process_runs_galaxea_dojo_s_python_on_its_gpu_behind_its_gpu_s_mps_daemon(setup):
    processes, max_concurrent_start_n = GalaxeaDojoFrankaEnv.setup_env(setup.context)

    host = socket.gethostname().split(".")[0]
    assert [process.name for process in processes] == [f"{host}-g1-p{number}" for number in range(PROCESSES_PER_GPU)]
    assert max_concurrent_start_n == GalaxeaDojoProcesses.MAX_CONCURRENT_START_N
    assert FakeMps.started == [1, 1, 1]  # an rtx process opens two MPS clients: 16 processes a daemon
    process = processes[17]  # the second daemon's second process
    assert (
        process.command[0] == str(setup.python)
        and process.command[-1] == "pear.envs.galaxea_dojo.env.GalaxeaDojoFrankaEnv"
    )
    assert (process.cwd, process.context_args) == (setup.root, [])
    variables = process.variables
    assert variables["CUDA_VISIBLE_DEVICES"] == "0"  # the one GPU its daemon's MPS server exposes
    assert variables["CUDA_MPS_PIPE_DIRECTORY"].endswith(f"mps/{host}-g1-1")
    assert variables["WARP_CACHE_PATH"] == str(setup.local_dir / GalaxeaDojoProcesses.WARP_CACHE_DIR_NAME)
    assert variables["PATH"] == f"{setup.python.parent}:/usr/bin"  # the environment's tools first
    # pear's tree, the rtx renderer's ovrtx, then galaxea_dojo's checkout
    assert variables["PYTHONPATH"] == f"{REPO}:{setup.root / GalaxeaDojoProcesses.RTX_SITE}:{setup.root}"
    assert variables["GIT_OPTIONAL_LOCKS"] == "0"  # galaxea_dojo's git status at a build takes no lock
    assert variables["PXR_WORK_THREAD_LIMIT"] == "4"  # its OpenUSD pool: 4 threads, not one a core
    assert variables["GALAXEA_DOJO_RENDERER"] == "rtx"  # the tool config's renderer
    assert (setup.root / "outputs").resolve().is_dir()  # where galaxea_dojo writes its run records


@pytest.mark.parametrize("env_class", [GalaxeaDojoFrankaEnv, GalaxeaDojoArxEnv])
def test_a_server_warms_up_every_action_mode_on_its_gpu_by_index_before_any_process(setup, env_class):
    GalaxeaDojoProcesses(setup.context, env_class).setup()

    hold = {part: dict.fromkeys(quantities, 0.0) for part, quantities in env_class.SCHEMA.items()}
    assert len(setup.warm_ups) == len(env_class.WARM_UP_EPISODES)
    assert setup.requests == [
        request
        for env_args in env_class.WARM_UP_EPISODES
        for request in ({"op": "warm", "env_args": env_args}, {"op": "step", "action": hold})
    ]
    for warm_up in setup.warm_ups:
        # (rtx) it opens GPU 1's device file alone, which CUDA then numbers 0
        assert (
            warm_up.variables["CUDA_VISIBLE_DEVICES"] == "0" and warm_up.variables["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        )
        assert "CUDA_MPS_PIPE_DIRECTORY" not in warm_up.variables
    assert FakeMps.started  # the processes' daemons only after the warm-up


def test_a_server_publishes_its_warm_caches_as_their_seed_and_the_next_server_copies_it_instead_of_warming_up(
    setup, monkeypatch, tmp_path
):
    def warm_up_reply(process, request, timeout):  # the warm-up compiles Warp's kernels and the renderer's pipelines
        Path(process.variables["WARP_CACHE_PATH"], "kernel.bin").write_text("kernel")
        Path(process.variables["OVRTX_SHADER_CACHE_PATH"], "pipelines.bin").write_text("pipelines")
        Path(process.variables["DOJO_RTX_CACHE_DIR"]).mkdir(exist_ok=True)
        Path(process.variables["DOJO_RTX_CACHE_DIR"], "texture.png").write_text("texture")
        return pickle.dumps({})

    monkeypatch.setattr(SimulatorProcess, "call", warm_up_reply)
    monkeypatch.setenv("GALAXEA_DOJO_CACHE_SEEDS", str(tmp_path / "seeds"))
    git = ["git", "-C", str(setup.root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "galaxea_dojo"], check=True)
    commit = subprocess.run([*git, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()

    GalaxeaDojoFrankaEnv.setup_env(setup.context)
    seed = tmp_path / "seeds" / f"rtx-NVIDIA_B20Z-580.159.04-{commit}"
    assert len(setup.warm_ups) == len(GalaxeaDojoFrankaEnv.WARM_UP_EPISODES)
    assert (seed / "warp" / "kernel.bin").read_text() == "kernel"
    assert (seed / GalaxeaDojoProcesses.RTX_SHADER_CACHE_DIR_NAME / "warm-up" / "pipelines.bin").exists()
    assert (seed / GalaxeaDojoProcesses.RTX_CACHE_DIR_NAME / "texture.png").exists()
    # published in place, its complete file last, by the server that took its lock
    assert (seed / GalaxeaDojoProcesses.SEED_COMPLETE).exists()
    assert sorted(seed.parent.iterdir()) == [seed, seed.with_name(f"{seed.name}.lock")]

    setup.warm_ups.clear()
    processes, _ = GalaxeaDojoFrankaEnv.setup_env(setup.context)  # the next server on the machine's GPU 1
    assert setup.warm_ups == []  # no warm-up: its caches come from the seed
    assert (setup.local_dir / "warp" / "kernel.bin").read_text() == "kernel"
    assert (Path(processes[0].variables["OVRTX_SHADER_CACHE_PATH"]) / "pipelines.bin").read_text() == "pipelines"
    assert (Path(processes[0].variables["DOJO_RTX_CACHE_DIR"]) / "texture.png").exists()
    assert any("seeded the caches" in line for line in setup.server_log)


def test_a_server_that_finds_the_seed_s_lock_taken_leaves_the_seed_to_its_publisher_and_starts(
    setup, tmp_path, monkeypatch
):
    monkeypatch.setenv("GALAXEA_DOJO_CACHE_SEEDS", str(tmp_path / "seeds"))
    git = ["git", "-C", str(setup.root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "galaxea_dojo"], check=True)
    commit = subprocess.run([*git, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    seed = tmp_path / "seeds" / f"rtx-NVIDIA_B20Z-580.159.04-{commit}"
    seed.with_name(f"{seed.name}.lock").mkdir(parents=True)  # another server of the launch publishes it

    processes, _ = GalaxeaDojoFrankaEnv.setup_env(setup.context)

    assert len(setup.warm_ups) == len(GalaxeaDojoFrankaEnv.WARM_UP_EPISODES) and processes  # warmed up, started
    assert not seed.exists()  # and wrote nothing of the seed


def test_every_rtx_process_starts_from_its_own_copy_of_the_warm_up_s_shader_cache(setup, monkeypatch):
    def warm_up_reply(process, request, timeout):  # the warm-up's frames compile the renderer's pipelines
        cache = Path(process.variables["OVRTX_SHADER_CACHE_PATH"]) / "GLCache"
        cache.mkdir(exist_ok=True)
        (cache / "pipelines.bin").write_bytes(b"compiled")
        return pickle.dumps({})

    monkeypatch.setattr(SimulatorProcess, "call", warm_up_reply)
    processes, _ = GalaxeaDojoFrankaEnv.setup_env(setup.context)

    warm_up_cache = setup.local_dir / GalaxeaDojoProcesses.RTX_SHADER_CACHE_DIR_NAME / "warm-up"
    assert {warm_up.variables["OVRTX_SHADER_CACHE_PATH"] for warm_up in setup.warm_ups} == {str(warm_up_cache)}
    caches = [Path(process.variables["OVRTX_SHADER_CACHE_PATH"]) for process in processes]
    assert caches == [warm_up_cache.parent / process.name for process in processes]  # one a process
    assert all((cache / "GLCache" / "pipelines.bin").read_bytes() == b"compiled" for cache in caches)
    # the renderer's derived assets: the server's own cache on the machine's disk, filled by the warm-up
    rtx_cache = str(setup.local_dir / GalaxeaDojoProcesses.RTX_CACHE_DIR_NAME)
    assert {process.variables["DOJO_RTX_CACHE_DIR"] for process in [*setup.warm_ups, *processes]} == {rtx_cache}
    # the derived-data store: the GPU's (the server's GPU 1) on the machine's disk, not the checkout's of every machine
    store = setup.local_dir / GalaxeaDojoProcesses.RTX_DATASTORE_DIR_NAME / "1"
    assert {process.variables["UJITSO_DATASTORE_CONFIG"] for process in processes} == {f"local://{store}"}
    assert store.is_dir()


def test_an_rtx_process_opens_the_device_file_of_its_own_gpu_alone(setup):
    processes, _ = GalaxeaDojoFrankaEnv.setup_env(setup.context)

    shim = setup.local_dir / "nvidia_one_gpu.so"
    for process in [*setup.warm_ups, processes[0], processes[17]]:
        assert process.variables["LD_PRELOAD"] == str(shim)
        assert process.variables["GALAXEA_DOJO_NVIDIA_MINOR"] == "2"  # GPU 1's: the second GPU by PCI bus id
    # the compiled shim refuses another GPU's device file and leaves the open of its own GPU's and the driver's control
    # files to the system (they exist on a GPU machine only)
    probe = (
        "import errno, os, sys\n"
        "for path in sys.argv[1:]:\n"
        "    try:\n"
        "        os.close(os.open(path, os.O_RDWR))\n"
        "        print(path, 'opened')\n"
        "    except OSError as exc:\n"
        "        print(path, errno.errorcode[exc.errno])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe, "/dev/nvidia7", "/dev/nvidia2", "/dev/nvidiactl"],
        env={**os.environ, "LD_PRELOAD": str(shim), "GALAXEA_DOJO_NVIDIA_MINOR": "2"},
        capture_output=True,
        text=True,
        check=True,
    )
    outcomes = dict(line.split() for line in result.stdout.splitlines())
    assert outcomes["/dev/nvidia7"] == "EPERM"
    assert outcomes["/dev/nvidia2"] in ("opened", "ENOENT") and outcomes["/dev/nvidiactl"] in ("opened", "ENOENT")


def test_a_renderer_the_env_class_has_not_fails_the_server(setup):
    setup.context.config["renderer"] = "rtx-pt"

    with pytest.raises(ValueError, match="rtx-pt"):
        GalaxeaDojoProcesses(setup.context, GalaxeaDojoFrankaEnv)


def test_the_warp_renderer_runs_galaxea_dojo_s_checkout_alone_on_the_path(setup):
    setup.context.config["renderer"] = "warp"
    processes, _ = GalaxeaDojoFrankaEnv.setup_env(setup.context)

    assert processes[0].variables["PYTHONPATH"] == f"{REPO}:{setup.root}"
    assert processes[0].variables["GALAXEA_DOJO_RENDERER"] == "warp"
    assert "OVRTX_SHADER_CACHE_PATH" not in processes[0].variables  # no driver shader cache of its own
    assert "LD_PRELOAD" not in processes[0].variables  # nor the one-GPU shim, which is for the rtx renderer
    assert "DOJO_RTX_CACHE_DIR" not in processes[0].variables
    assert "UJITSO_DATASTORE_CONFIG" not in processes[0].variables
    assert setup.warm_ups[0].variables["CUDA_VISIBLE_DEVICES"] == "1"  # its warm-up sees every GPU: GPU 1 by index
    assert FakeMps.started == [1, 1]  # a warp process opens one MPS client: 32 processes a daemon
    assert processes[33].variables["CUDA_MPS_PIPE_DIRECTORY"].endswith("-g1-1")


def test_the_rtx_renderer_without_its_ovrtx_fails_the_server(setup):
    (setup.root / GalaxeaDojoProcesses.RTX_SITE / "ovrtx").rmdir()

    with pytest.raises(FileNotFoundError, match="galaxea_dojo_rtx_site.sh"):
        GalaxeaDojoProcesses(setup.context, GalaxeaDojoFrankaEnv)


def test_a_failed_warm_up_fails_the_server_before_any_process(setup):
    setup.replies = [{}, {"error": "Traceback: no such asset"}]

    with pytest.raises(RuntimeError, match="no such asset"):
        GalaxeaDojoFrankaEnv.setup_env(setup.context)

    assert FakeMps.started == []


def test_every_process_pins_its_numerical_libraries_cpu_code_paths(setup):
    processes, _ = GalaxeaDojoFrankaEnv.setup_env(setup.context)

    for process in [*setup.warm_ups, *processes]:  # OpenBLAS's kernel as SimulatorProcess pins it, MKL's by the family
        assert process.variables["OPENBLAS_CORETYPE"] == "Prescott" and process.variables["MKL_CBWR"] == "COMPATIBLE"


def test_a_machine_that_set_another_code_path_is_refused(setup, monkeypatch):
    monkeypatch.setenv("MKL_CBWR", "AVX2")

    with pytest.raises(ValueError, match="MKL_CBWR=AVX2"):
        GalaxeaDojoFrankaEnv.setup_env(setup.context)


def test_a_server_runs_eight_rtx_opens_at_once_and_warp_opens_uncapped():
    assert GalaxeaDojoFrankaEnv.max_concurrent_open_n({"renderer": "rtx"}) == 8
    assert GalaxeaDojoFrankaEnv.max_concurrent_open_n({"renderer": "warp"}) is None


def test_an_rtx_process_hosts_8_episodes_one_after_another_and_a_warp_process_one():
    assert GalaxeaDojoFrankaEnv.episodes_per_process({"renderer": "rtx"}) == 8
    assert GalaxeaDojoFrankaEnv.episodes_per_process({"renderer": "warp"}) == 1
