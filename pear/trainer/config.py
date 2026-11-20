import json
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig, ListConfig, OmegaConf

from pear.trainer.engine import PearFSDPEngine
from verl.utils.import_utils import resolve_config_path
from verl.workers.config import FSDPEngineConfig


@dataclass
class PearFSDPEngineConfig(FSDPEngineConfig):
    """verl's FSDP engine config with the keys of PEAR's engine: a model family's training kernels and whether they
    install a GPU generation's backend."""

    # a model family's training kernels, by class path (pear/models/kernels.py); None: verl's engine as it is
    kernels: str | None = None
    # whether the kernels install the backend of the machine's GPU generation, beside what they install on any GPU
    use_gpu_backend: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()

        if self.use_gpu_backend and not self.kernels:
            raise ValueError(
                "actor.fsdp_config.use_gpu_backend requires actor.fsdp_config.kernels, whose GPU backend it is."
            )
        # verl only keeps FSDP2 from casting the layers' inputs back: the fp32 stream itself is a model family's
        if (self.mixed_precision or {}).get("fp32_residual") and not self.kernels:
            raise ValueError(
                "actor.fsdp_config.mixed_precision.fp32_residual requires actor.fsdp_config.kernels, "
                "whose stream it is."
            )
        # importing this class registered PEAR's engine; another device or vendor key may still win the lookup
        if self.kernels:
            PearFSDPEngine.require_registered(self.strategy)


class RunConfig:
    """A run's composed config as an entry point hands it to verl's launch."""

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    # data's keys of the run's episode files, each with the recipe variable that gives it (examples/: the training's
    # recipes give VAL_EPISODES apart, an evaluation's recipe both as EPISODES) and the one of the tool config
    EPISODE_FILE_VARIABLES = {"train_files": "EPISODES", "val_files": "VAL_EPISODES"}
    TOOL_CONFIG_VARIABLE = "TOOL_CONFIG"

    def prepare(self) -> None:
        """Checks that a tool plays the episodes of every episode file, sets what follows from the run's sizes and
        resolves the workers' environment."""
        self._check_tools()
        self._set_sizes()

        # verl merges the workers' environment into its own outside this config, where a value that interpolates one of
        # the run's keys would stay its text
        OmegaConf.resolve(self.config.ray_kwargs)

    def _check_tools(self) -> None:
        """Raises unless the run's tool config has a tool of the env class of every episode file (data.train_files,
        data.val_files): an episode of another env class would fail its trajectory at its first turn."""
        tool_config_path = self.config.actor_rollout_ref.rollout.multi_turn.tool_config_path
        if tool_config_path is None:
            raise ValueError(
                "a run plays its episodes with the tools of actor_rollout_ref.rollout.multi_turn.tool_config_path"
            )
        tools = OmegaConf.load(resolve_config_path(tool_config_path)).tools
        env_classes = {tool.config.env_class for tool in tools}

        for key, variable in self.EPISODE_FILE_VARIABLES.items():
            # one path or several, as verl's dataset takes them
            files = self.config.data[key]
            for path in files if isinstance(files, ListConfig | list) else [files]:
                env_class = json.loads(Path(path).read_text())["env_class"]
                if env_class not in env_classes:
                    raise ValueError(
                        f"data.{key} (a recipe's {variable}) has {path}, whose episodes are of {env_class}, which no "
                        f"tool of the tool config {tool_config_path} ({self.TOOL_CONFIG_VARIABLE}) plays: set "
                        f"{variable} to episode files of {' or '.join(sorted(env_classes))}, or "
                        f"{self.TOOL_CONFIG_VARIABLE} to a tool config of {env_class}"
                    )

    def _set_sizes(self) -> None:
        """Sets verl's keys that follow from run_sizes: a replica's decoding slots, the agent loop's processes and the
        sessions kept generating across all replicas."""
        sizes = self.config.run_sizes
        if sizes.sessions_per_replica is None:  # the run gave none: verl's keys stand as it composed them
            return

        rollout = self.config.actor_rollout_ref.rollout
        replica_n = rollout.nnodes * rollout.n_gpus_per_node // rollout.tensor_model_parallel_size

        rollout.max_num_seqs = sizes.seqs_per_session * sizes.sessions_per_replica
        rollout.agent.num_workers = replica_n * rollout.max_num_seqs // sizes.seqs_per_agent_worker
        self.config.trainer.v1.sampler.max_inflight_sessions = replica_n * sizes.sessions_per_replica
