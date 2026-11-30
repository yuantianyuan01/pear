import os

# the only package beside the standard library: a vLLM worker imports this module before verl, and the trainer's
# checkpoint engine without vLLM
import torch


class Fp32Modules:
    """Weights of a vLLM model kept in fp32 (rollout.fp32_modules, substrings of their names), cast to fp32 when the
    model is built, before its weights load."""

    # the server's rollout.fp32_modules for its worker processes, which inherit its environment
    ENV = "PEAR_ROLLOUT_FP32_MODULES"

    def __init__(self, names: list[str]) -> None:
        self.names = names

    @classmethod
    def export(cls, names: list[str]) -> None:
        """Pass the names to the worker processes this process starts afterwards."""
        if names:
            os.environ[cls.ENV] = ",".join(names)

    @classmethod
    def from_env(cls) -> "Fp32Modules | None":
        """The names the server exported, None when it keeps every weight in the model dtype."""
        names = [name for name in os.environ.get(cls.ENV, "").split(",") if name]
        return cls(names) if names else None

    def install(self) -> None:
        """Cast the weights of every model this process builds as soon as it is built."""
        # imported here: the trainer's checkpoint engine takes the test of the names from this class, without vLLM
        from vllm.model_executor.model_loader import base_loader

        # the loader then fills them with the checkpoint's own values, and vLLM measures the memory for its KV cache
        # with them
        vllm_initialize_model = base_loader.initialize_model

        def initialize_model(*args, **kwargs) -> torch.nn.Module:
            model = vllm_initialize_model(*args, **kwargs)
            self.to_fp32(model)
            return model

        base_loader.initialize_model = initialize_model

    def to_fp32(self, model: torch.nn.Module) -> None:
        """Cast the matching parameters and buffers to fp32 in place."""
        # the same parameter objects, which the loaders and the weight sync fill
        for module_name, module in model.named_modules():
            prefix = f"{module_name}." if module_name else ""
            for name, param in module.named_parameters(recurse=False):
                if param.is_floating_point() and self.matches(prefix + name):
                    param.data = param.data.float()
            for name, buffer in list(module.named_buffers(recurse=False)):
                if buffer.is_floating_point() and self.matches(prefix + name):
                    module._buffers[name] = buffer.float()
            # a rotary cache is computed in fp32 and stored in the dtype the module was built in: recompute it
            if self.matches(module_name) and hasattr(module, "_compute_cos_sin_cache"):
                module.cos_sin_cache = module._compute_cos_sin_cache().to(module.cos_sin_cache.device, torch.float32)

    def matches(self, name: str) -> bool:
        """Whether a weight's or a module's name contains one of the names."""
        return any(pattern in name for pattern in self.names)


class KVCacheMemory:
    """A replica's KV cache tensors under an allocation tag of vLLM's CuMem allocator (rollout.enable_sleep_mode) of
    their own: everything else vLLM allocates with them under its tag kv_cache (its attention backends' and input
    batch's buffers) stays out, so a replica beside the trainer can unmap the KV cache alone while the trainer holds
    the GPUs and map it back at the same addresses, which its CUDA graphs captured."""

    TAG = "pear_kv_cache"
    VLLM_TAG = "kv_cache"  # the tag under which vLLM's worker allocates the engine's KV cache
    # set by the server of a replica beside the trainer for its worker processes, which inherit its environment
    ENV = "PEAR_KV_CACHE_TAG"

    @classmethod
    def export(cls, enable_sleep_mode: bool, free_cache_engine: bool) -> None:
        """Have the worker processes this process starts afterwards allocate their KV cache under TAG, as the replica of
        a trainer beside it does (it releases its KV cache alone): the tag lives in vLLM's CuMem allocator
        (rollout.enable_sleep_mode), and verl's sleep (rollout.free_cache_engine) would unmap it for good, its wake-up
        mapping back vLLM's own tags only."""
        if not enable_sleep_mode or free_cache_engine:
            raise ValueError(
                "a replica beside the trainer releases its KV cache alone: it requires rollout.enable_sleep_mode=true "
                f"and rollout.free_cache_engine=false, not {enable_sleep_mode} and {free_cache_engine}"
            )
        os.environ[cls.ENV] = "1"

    @classmethod
    def from_env(cls) -> bool:
        """Whether the server exported it: the worker processes of other replicas leave the KV cache to vLLM."""
        return os.environ.get(cls.ENV) == "1"

    @classmethod
    def install(cls) -> None:
        """Allocate the KV cache tensors of the engine this process builds under TAG (vLLM V2 model runner)."""
        from vllm.device_allocator.cumem import CuMemAllocator
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        vllm_initialize_kv_cache = GPUModelRunner.initialize_kv_cache

        def initialize_kv_cache(
            runner,
            kv_cache_config,
            is_profiling: bool = False,
            kv_cache_allocation_context=None,
            extensible: bool = False,
        ) -> None:
            if not is_profiling:
                kv_cache_allocation_context = CuMemAllocator.get_instance().use_memory_pool(tag=cls.TAG)
            vllm_initialize_kv_cache(
                runner,
                kv_cache_config,
                is_profiling=is_profiling,
                kv_cache_allocation_context=kv_cache_allocation_context,
                extensible=extensible,
            )
            if not is_profiling:
                # distinct underlying buffers (layers may share views), which restore() zeroes in place
                runner.pear_kv_cache_tensors = list({t.data_ptr(): t for t in runner.kv_caches}.values())

        GPUModelRunner.initialize_kv_cache = initialize_kv_cache

    @classmethod
    def discard(cls) -> int:
        """Unmap the KV cache's memory, its contents discarded; returns its bytes."""
        from vllm.device_allocator.cumem import CuMemAllocator

        allocator = CuMemAllocator.get_instance()
        allocations = [data for data in allocator.pointer_to_data.values() if data.tag == cls.TAG]
        if not allocations or any(data.is_asleep for data in allocations):
            raise RuntimeError(f"no mapped KV cache under the allocation tag {cls.TAG} to discard")

        allocator.discard(cls.TAG)

        return sum(data.handle[1] for data in allocations)

    @classmethod
    def restore(cls, runner) -> None:
        """Map the KV cache's memory back, zeroed."""
        from vllm.device_allocator.cumem import CuMemAllocator

        CuMemAllocator.get_instance().wake_up(tags=[cls.TAG])
        for tensor in runner.pear_kv_cache_tensors:
            tensor.zero_()
