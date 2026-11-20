import importlib
import pickle
import platform
import socket
import sys
from pathlib import Path

import pytest

from pear.sim.process import SimulatorProcess
from pear.sim.schemas import ServerContext
from repository import REPO

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="a process dies with its parent through prctl (Linux)")
START_TIMEOUT_S = ROLLOUT_TIMEOUT_S = 60.0  # a child imports Python and pear in seconds
# OpenBLAS's generic kernel of each architecture, which every simulator process of a host of it runs
GENERIC_CORETYPE = {"x86_64": "Prescott", "aarch64": "ARMV8"}
# the kernel an OpenBLAS names as it runs the pinned one: a build without Prescott's own kernel (numpy 2.x's) runs
# Katmai's, of the same class (no AVX)
PINNED_CORENAMES = {"x86_64": {"Prescott", "Katmai"}, "aarch64": {"ARMV8"}}
# The process's env class: a family whose own entries of the path name another pear ahead of its module's directory, and
# whose processes work in a directory without one; a call returns the file its process imported pear's contract from.
ENV = r"""
import os, sys
from pathlib import Path

import pear.sim.env
from pear.sim.env import StatelessEnv
from pear.sim.process import SimulatorProcess

MODULE_DIR = Path(__file__).parent


class ImportedTreeEnv(StatelessEnv):
    @classmethod
    def setup_env(cls, context):
        environment = {**os.environ, "PYTHONPATH": f"{MODULE_DIR / 'decoy'}{os.pathsep}{MODULE_DIR}"}
        return [SimulatorProcess("sim", cls, sys.executable, [], environment, MODULE_DIR, context.log_dir)], 1

    @classmethod
    def task_name(cls, env_args):
        return "imported tree"

    def rollout(self, history, action):
        return {"contract_file": pear.sim.env.__file__, "openblas_coretype": os.environ["OPENBLAS_CORETYPE"]}
"""


@pytest.fixture
def env_class(tmp_path, monkeypatch) -> type:
    """ImportedTreeEnv, in a module of the test's directory."""
    (tmp_path / "imported_tree_env.py").write_text(ENV)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "imported_tree_env", raising=False)

    return importlib.import_module("imported_tree_env").ImportedTreeEnv


@pytest.mark.parametrize(
    ("family_path", "process_path"),
    [("/family/a:/family/b", f"{REPO}:/family/a:/family/b"), ("", str(REPO)), (None, str(REPO))],
    ids=["entries", "empty", "unset"],
)
def test_a_process_has_this_repository_ahead_of_its_family_s_entries_of_the_path(
    env_class, tmp_path, family_path, process_path
):
    environment = {"HOME": "/home"} if family_path is None else {"HOME": "/home", "PYTHONPATH": family_path}

    process = SimulatorProcess("sim", env_class, sys.executable, [], environment, tmp_path, tmp_path)

    assert process.variables == {
        "HOME": "/home",
        "PYTHONPATH": process_path,
        "OPENBLAS_CORETYPE": GENERIC_CORETYPE[platform.machine()],
    }


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
@pytest.mark.parametrize("set_by_family", [False, True], ids=["unset", "the same"])
def test_a_process_runs_the_generic_openblas_kernel_of_its_host_s_architecture(
    env_class, tmp_path, monkeypatch, machine, set_by_family
):
    monkeypatch.setattr(platform, "machine", lambda: machine)
    environment = {"HOME": "/home", **({"OPENBLAS_CORETYPE": GENERIC_CORETYPE[machine]} if set_by_family else {})}

    process = SimulatorProcess("sim", env_class, sys.executable, [], environment, tmp_path, tmp_path)

    assert process.variables["OPENBLAS_CORETYPE"] == GENERIC_CORETYPE[machine]


@pytest.mark.parametrize(
    ("machine", "coretype"),
    [("x86_64", "SkylakeX"), ("aarch64", "Prescott")],
    ids=["another x86 kernel", "an x86 kernel on arm64"],
)
def test_a_family_that_sets_another_openblas_kernel_has_no_process(env_class, tmp_path, monkeypatch, machine, coretype):
    monkeypatch.setattr(platform, "machine", lambda: machine)

    with pytest.raises(
        ValueError,
        match=f"sim of ImportedTreeEnv: its variables set OPENBLAS_CORETYPE={coretype}, where every simulator process "
        f"of a {machine} host runs {GENERIC_CORETYPE[machine]}",
    ):
        SimulatorProcess("sim", env_class, sys.executable, [], {"OPENBLAS_CORETYPE": coretype}, tmp_path, tmp_path)


def test_a_host_of_an_architecture_without_a_pinned_openblas_kernel_has_no_process(env_class, tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "machine", lambda: "ppc64le")

    with pytest.raises(ValueError, match="sim of ImportedTreeEnv: a host of 'ppc64le' has no pinned OpenBLAS kernel"):
        SimulatorProcess("sim", env_class, sys.executable, [], {"HOME": "/home"}, tmp_path, tmp_path)


def test_a_process_imports_pear_from_the_tree_of_its_starter(env_class, tmp_path):
    (tmp_path / "decoy" / "pear").mkdir(parents=True)
    (tmp_path / "decoy" / "pear" / "__init__.py").write_text("raise ImportError('the decoy tree')")
    [process], _ = env_class.setup_env(ServerContext({}, tmp_path / "logs", [], print))
    process.log_dir.mkdir()

    process.start()
    assert process.wait_ready(START_TIMEOUT_S), f"the process ended in its start; see {process.log_path}"
    reply = pickle.loads(process.call({"env_args": {}, "history": [], "action": None}, ROLLOUT_TIMEOUT_S))
    process.close()
    process.wait_or_kill(None)

    assert Path(reply["contract_file"]) == REPO / "pear" / "sim" / "env.py"
    # its environment pins OpenBLAS's kernel of this host's architecture, which its family's setup did not set
    assert reply["openblas_coretype"] == GENERIC_CORETYPE[platform.machine()]
    # the open's reply names the kernel its numpy's OpenBLAS runs, read from the library the process loaded: the pinned
    # one; scipy's is None in a process that never loaded scipy's OpenBLAS. The host is the simulator process's
    simulator = reply["simulator"]
    assert simulator["openblas_cores"]["numpy"] in PINNED_CORENAMES[platform.machine()]
    assert simulator["openblas_cores"]["scipy"] is None
    assert simulator["sim_host"] == socket.gethostname() and simulator["cpu_model"]
