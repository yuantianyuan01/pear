import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from repository import REPO

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the node start reads the port range of /proc")
CALLER_UMASK = 0o022  # a caller whose new directories would be open to every user
GPU_N = 2  # the GPUs the stand-in nvidia-smi lists
# The programs the node start calls: the machine's nvidia-smi, the training environment's python, which names the
# directory of its packages, and its ray, which records its arguments instead of starting a node.
STAND_INS = {
    "bin/nvidia-smi": f'#!/bin/sh\nfor gpu in $(seq {GPU_N}); do echo "GPU $gpu: a stand-in"; done\n',
    "env/bin/python": "#!/bin/sh\necho /packages\n",
    "env/bin/ray": '#!/bin/sh\nprintf \'%s\\n\' "$@" > "$RAY_RECORD"\n',
}


class NodeStart:
    """scripts/start_ray_node.sh on stand-in programs, the machine's own directory under the test's."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.local_dir = directory / "local" / "pear"
        self.ray_record = directory / "ray_arguments"

        for name, text in STAND_INS.items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            path.chmod(0o755)

    def run(self, role: str, *arguments: str, **variables: str) -> list[str]:
        """Starts a machine of ``role`` (the head of a cluster, or a machine of the head that ``arguments`` names) and
        returns the arguments ray got."""
        environment = {
            "PATH": f"{self.directory / 'bin'}:{os.environ['PATH']}",
            "WORK_DIR": str(self.directory / "work"),
            "VERL_ENV": str(self.directory / "env"),
            "LOCAL_DIR": str(self.local_dir),
            "RAY_RECORD": str(self.ray_record),
            **variables,
        }

        subprocess.run(
            ["bash", str(REPO / "scripts/start_ray_node.sh"), role, *arguments],
            env=environment,
            umask=CALLER_UMASK,
            check=True,
            capture_output=True,
            text=True,
        )

        return self.ray_record.read_text().splitlines()


@pytest.fixture
def node_start(tmp_path) -> NodeStart:
    return NodeStart(tmp_path)


def test_the_machine_s_own_directory_the_node_start_makes_is_owner_only(node_start):
    node_start.run("trainer")

    assert stat.S_IMODE(node_start.local_dir.stat().st_mode) == 0o700
    assert (node_start.local_dir / "ray").is_dir()  # Ray's directory, inside it


def test_a_machine_s_own_directory_that_exists_keeps_its_mode(node_start):
    node_start.local_dir.mkdir(parents=True)
    node_start.local_dir.chmod(0o755)

    node_start.run("trainer")

    assert stat.S_IMODE(node_start.local_dir.stat().st_mode) == 0o755


def test_a_rollout_machine_registers_its_libero_slots_next_to_its_role(node_start):
    arguments = node_start.run("rollout", LIBERO_SERVERS_PER_NODE="12")
    [resources] = [argument for argument in arguments if argument.startswith("--resources=")]

    # what a LIBERO family counts its servers from (server_n of its env class)
    assert json.loads(resources.removeprefix("--resources=")) == {"rollout": GPU_N, "libero": 12}


class RoboUniverseData:
    """What a RoboUniverse machine reads: the robouni environment's Python and the data root's catalog, asset cache,
    policy notes and Kit seed."""

    DIRECTORIES = ("asset_cache", "b1/notes_v3", "tools/kit_seed/cache")

    def __init__(self, directory: Path) -> None:
        self.root = directory / "robouniverse"
        self.python = directory / "robouni" / "bin" / "python"
        self.shm = directory / "shm" / "pear" / "robouniverse_sim"
        for name in self.DIRECTORIES:
            (self.root / name).mkdir(parents=True)
        (self.root / "dataset").mkdir()
        (self.root / "dataset" / "catalog.csv").touch()
        self.python.parent.mkdir(parents=True)
        self.python.touch()

    def variables(self) -> dict[str, str]:
        return {
            "ROBOUNIVERSE_ROOT": str(self.root),
            "ROBOUNIVERSE_PYTHON": str(self.python),
            "ROBOUNIVERSE_LOCAL_DIR": str(self.shm),
        }


def test_a_robouniverse_machine_offers_its_gpus_to_robouniverse_s_servers_alone(node_start, tmp_path):
    data = RoboUniverseData(tmp_path)

    arguments = node_start.run("robouniverse", "192.0.2.1:6379", **data.variables())

    [resources] = [argument for argument in arguments if argument.startswith("--resources=")]
    assert json.loads(resources.removeprefix("--resources=")) == {"robouniverse": GPU_N}
    # no CPU slot for the training's processes, a machine of the head's cluster
    assert "--num-cpus=0" in arguments and "--address=192.0.2.1:6379" in arguments
    assert data.shm.is_dir()  # the processes' directories: the tasks and Kit's portable roots


def test_a_robouniverse_machine_without_its_data_does_not_start(node_start, tmp_path):
    data = RoboUniverseData(tmp_path)
    (data.root / "tools" / "kit_seed" / "cache").rmdir()

    with pytest.raises(subprocess.CalledProcessError) as failure:
        node_start.run("robouniverse", "192.0.2.1:6379", **data.variables())

    assert f"{data.root}/tools/kit_seed/cache is missing" in failure.value.stdout
