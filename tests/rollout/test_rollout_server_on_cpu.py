import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
from vllm.utils.import_utils import resolve_obj_by_qualname

from pear.models.kernels import RolloutKernels
from pear.rollout.lmcache import LMCacheVLLMServer
from pear.rollout.server import PearVLLMReplica, PearVLLMServer
from pear.rollout.vllm_patches import Fp32Modules, KVCacheMemory
from pear.rollout.worker_extension import PearVLLMWorkerExtension
from verl.workers.rollout.replica import RolloutMode, RolloutReplicaRegistry
from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension


def test_the_rollout_name_vllm_builds_pears_replica():
    # the import above registered it, as verl's import of its external modules does in every process
    assert RolloutReplicaRegistry.get("vllm") is PearVLLMReplica


def test_the_server_names_pears_worker_extension():
    # vLLM resolves the name in every worker process, as here
    assert resolve_obj_by_qualname(PearVLLMServer.WORKER_EXTENSION) is PearVLLMWorkerExtension


def test_a_worker_process_imports_the_extension_before_verl():
    # vLLM imports the extension's module first in each worker process, which then imports verl with the modules a
    # recipe names (VERL_USE_EXTERNAL_MODULES), the server's among them: the server's module must find its own imports
    module = PearVLLMServer.WORKER_EXTENSION.rpartition(".")[0]
    environment = {**os.environ, "VERL_USE_EXTERNAL_MODULES": PearVLLMServer.__module__}

    subprocess.run([sys.executable, "-c", f"import {module}"], env=environment, check=True)


@pytest.fixture
def worker_environment(monkeypatch):
    """The environment a server's worker processes inherit, without what an earlier server exported."""
    for name in (KVCacheMemory.ENV, Fp32Modules.ENV, RolloutKernels.ENV):
        monkeypatch.setenv(name, "")  # what the test's exports set is undone with it
        monkeypatch.delenv(name)
    monkeypatch.setenv("NCCL_LAUNCH_ORDER_IMPLICIT", "1")  # base.yaml's, which the server turns off for its engine
    monkeypatch.setattr(LMCacheVLLMServer, "_preprocess_engine_kwargs", lambda server, engine_kwargs: None)


def server_exports(rollout_mode: RolloutMode, enable_sleep_mode: bool, free_cache_engine: bool) -> bool:
    """Whether a server of ``rollout_mode`` and those keys has its worker processes tag their KV cache."""
    server = object.__new__(PearVLLMServer)
    server.rollout_mode = rollout_mode
    server.config = SimpleNamespace(
        fp32_modules=[], enable_sleep_mode=enable_sleep_mode, free_cache_engine=free_cache_engine
    )
    server._preprocess_engine_kwargs({})

    return KVCacheMemory.from_env()


def test_the_replica_beside_the_trainer_tags_its_kv_cache_which_it_releases_alone(worker_environment):
    assert server_exports(RolloutMode.HYBRID, enable_sleep_mode=True, free_cache_engine=False)


@pytest.mark.parametrize(
    ("enable_sleep_mode", "free_cache_engine"), [(True, True), (False, False)], ids=["verl's sleep", "no CuMem"]
)
def test_the_replica_beside_the_trainer_refuses_verl_s_sleep_and_the_default_allocator(
    worker_environment, enable_sleep_mode, free_cache_engine
):
    # verl's wake-up maps vLLM's own tags back only; the tag is the CuMem allocator's
    with pytest.raises(ValueError, match="releases its KV cache alone"):
        server_exports(RolloutMode.HYBRID, enable_sleep_mode, free_cache_engine)


def test_a_standalone_replica_leaves_its_kv_cache_to_vllm_whatever_its_sleep(worker_environment):
    assert not server_exports(RolloutMode.STANDALONE, enable_sleep_mode=True, free_cache_engine=True)


@pytest.mark.parametrize("tagged", [True, False])
def test_a_worker_tags_its_kv_cache_as_its_server_exported(worker_environment, monkeypatch, tagged):
    installs = []
    monkeypatch.setattr(vLLMColocateWorkerExtension, "__new__", lambda cls, **kwargs: object.__new__(cls))
    monkeypatch.setattr(KVCacheMemory, "install", classmethod(lambda cls: installs.append(cls.TAG)))
    if tagged:
        KVCacheMemory.export(enable_sleep_mode=True, free_cache_engine=False)

    PearVLLMWorkerExtension.__new__(PearVLLMWorkerExtension, vllm_config=SimpleNamespace())

    assert installs == ([KVCacheMemory.TAG] if tagged else [])
    # vLLM builds every worker with its config
    with pytest.raises(TypeError, match="vllm_config"):
        PearVLLMWorkerExtension.__new__(PearVLLMWorkerExtension)
