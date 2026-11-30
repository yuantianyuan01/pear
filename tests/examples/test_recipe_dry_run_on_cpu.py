import argparse
import filecmp
import json
import os
import pkgutil
import re
import sys
from pathlib import Path
from unittest import mock

import pytest
from omegaconf import OmegaConf

from pear.trainer.config import RunConfig
from recipe_dry_run import RecipeDryRun, RecipeDump, RecipeLaunch
from repository import REPO
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.dataset.rl_dataset import get_dataset_class
from verl.workers.rollout.vllm_rollout.utils import build_cli_args_from_config

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the recipes call GNU readlink")
# every recipe that launches on a Ray cluster, on each GPU, and the trainings among them
LAUNCHES = [(recipe, gpu) for recipe in RecipeDryRun.recipes(REPO) for gpu in RecipeDryRun.GPUS]
TRAINING_RECIPES = [recipe for recipe in RecipeDryRun.recipes(REPO) if Path(recipe).parent.name == "train"]
ENTRY_MODULES = ("pear.trainer.main", "pear.eval.embodied")  # PEAR's entry points, each with a Hydra main
CLASS_PATH = re.compile(r"(pear|verl)(\.\w+)+")  # a module or a class of PEAR's or verl's, by its dotted path
RUNTIME_ENV_KEY = "ray_kwargs.ray_init.runtime_env.env_vars"  # what a launch gives its Ray workers
TOOL_CONFIG_KEY = "actor_rollout_ref.rollout.multi_turn.tool_config_path"
EPISODE_FILE_KEYS = ("data.train_files", "data.val_files")
# What a worker reads from the environment a recipe gives it: the agent loop in every launch, then a family's server
# and simulator process by the env class of its tool: pear's code, LIBERO's own package (LIBERO_CONFIG_PATH),
# LIBERO-plus's ImageMagick (MAGICK_HOME). A tool config's variables are read from the tool config.
LAUNCH_VARIABLES = ("PEAR_LOG_DIR",)
FAMILY_VARIABLES = {
    "pear.envs.libero.env.LiberoEnv": ("LIBERO_MESA_DIR", "LIBERO_PYTHON", "LIBERO_CONFIG_PATH"),
    "pear.envs.libero.env.StatefulLiberoEnv": ("LIBERO_MESA_DIR", "LIBERO_PYTHON", "LIBERO_CONFIG_PATH"),
    "pear.envs.libero_plus.env.LiberoPlusEnv": (
        "LIBERO_MESA_DIR",
        "LIBERO_PYTHON",
        "LIBERO_CONFIG_PATH",
        "MAGICK_HOME",
    ),
    "pear.envs.libero_pro.env.LiberoProEnv": ("LIBERO_MESA_DIR", "LIBERO_PYTHON", "LIBERO_CONFIG_PATH"),
    "pear.envs.robodojo.env.RoboDojoEnv": (),
    "pear.envs.robolab.env.RoboLabEnv": (),
    "pear.envs.galaxea_dojo.env.GalaxeaDojoFrankaEnv": (),
    "pear.envs.galaxea_dojo.env.GalaxeaDojoArxEnv": (),
    "pear.envs.robouniverse.env.RoboUniverseFrankaEnv": (),
}
# a replica's decoding slots, the agent loop's processes and the sessions kept generating. The five evaluations have
# the same machines.
SIZE_KEYS = (
    "actor_rollout_ref.rollout.max_num_seqs",
    "actor_rollout_ref.rollout.agent.num_workers",
    "trainer.v1.sampler.max_inflight_sessions",
)
TRAINING_SIZES = {
    "run_stage1.gb300": (128, 64, 256),
    "run_stage1.h100": (128, 64, 256),
    "run_stage2.gb300": (64, 32, 128),
    "run_stage2.h100": (64, 32, 128),
    "run_stage3.gb300": (64, 32, 128),
    "run_stage3.h100": (64, 32, 128),
    "run_mix.gb300": (128, 64, 256),
    "run_mix.h100": (128, 64, 256),
    "run_mix_robouniverse.gb300": (64, 32, 128),
    "run_mix_robouniverse.h100": (64, 32, 128),
}
EVALUATION_SIZES = {"gb300": (64, 64, 256), "h100": (64, 64, 256)}
STAGE_1 = "examples/models/qwen3_8_27b_pear/train/run_stage1.sh"
LIBERO_CONFIGS = REPO / "pear" / "envs" / "libero" / "configs"
# the recipe's variables of a stage-1 run that validates on the held-out episodes and dumps a share of its groups, its
# episodes in the stateful env with that env's tool
VALIDATING_STAGE_1 = {
    "EPISODES": str(LIBERO_CONFIGS / "libero_gso_train_stateful.json"),
    "VAL_EPISODES": str(LIBERO_CONFIGS / "libero_gso_heldout_stateful.json"),
    "TOOL_CONFIG": str(LIBERO_CONFIGS / "tool_config_stateful.yaml"),
    "TEST_FREQ": "10",
    "VAL_BEFORE_TRAIN": "true",
    "DUMP_FRACTION": "0.05",
}
# the recipes whose user may give the Apps of a simulator server: the variable, and the tool config's own number
APPS_VARIABLES = {
    "examples/models/qwen3_8_27b_pear/train/run_stage3.sh": ("ROBODOJO_APPS_PER_GPU", "8"),
    "examples/eval/eval_robodojo.sh": ("ROBODOJO_APPS_PER_GPU", "8"),
    "examples/eval/eval_robolab.sh": ("ROBOLAB_APPS_PER_GPU", "10"),
}


class ComposedConfig:
    """The config a launch's entry point composes, as the tests read it."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def value(self, key: str):
        """The value at a dotted key."""
        value = self.config
        for part in key.split("."):
            value = value[part]

        return value

    def named_paths(self) -> set[str]:
        """Every module or class of PEAR's or verl's the config names, as a value or as a key."""
        nodes, paths = [self.config], set()
        while nodes:
            node = nodes.pop()
            if isinstance(node, dict):
                nodes.extend([*node, *node.values()])
            elif isinstance(node, list):
                nodes.extend(node)
            elif isinstance(node, str) and CLASS_PATH.fullmatch(node):
                paths.add(node)

        return paths

    def tool_configs(self) -> list[dict]:
        """The configs of the launch's tools, their tool config read as a worker reads it: under the workers'
        environment alone."""
        with mock.patch.dict(os.environ, self.value(RUNTIME_ENV_KEY), clear=True):
            tools = OmegaConf.to_container(OmegaConf.load(self.value(TOOL_CONFIG_KEY)), resolve=True)["tools"]

        return [tool["config"] for tool in tools]

    def tool_env_classes(self) -> list[str]:
        """The env classes of the launch's tools."""
        return [config["env_class"] for config in self.tool_configs()]


@pytest.fixture(scope="module")
def dry_run(tmp_path_factory) -> RecipeDryRun:
    return RecipeDryRun(REPO, tmp_path_factory.mktemp("recipes"))


@pytest.fixture(scope="module", params=LAUNCHES, ids=lambda launch: f"{Path(launch[0]).stem}-{launch[1]}")
def launch(request, dry_run) -> RecipeLaunch:
    return dry_run.run(*request.param)


@pytest.fixture(scope="module")
def composed(launch) -> ComposedConfig:
    return ComposedConfig(launch.composed_config)


def test_a_recipe_launches_an_entry_point_and_gives_no_key_twice(launch):
    keys = launch.override_keys()

    assert launch.module in ENTRY_MODULES
    assert sorted(keys) == sorted(set(keys))


def test_the_overrides_of_a_recipe_compose_in_its_entry_point(launch):
    # an override that is no key of the entry point's config, or that adds a key it has, raises here
    assert launch.composed_config


def test_every_module_and_class_a_launch_names_can_be_imported(composed, monkeypatch):
    # verl loads the dataset class from its file, by a path it takes from the working directory: a recipe's is the tree
    monkeypatch.chdir(REPO)
    worker_modules = composed.value(RUNTIME_ENV_KEY)["VERL_USE_EXTERNAL_MODULES"].split(",")

    # a path that names nothing raises
    for path in [*composed.named_paths(), *worker_modules]:
        pkgutil.resolve_name(path)
    dataset_class = get_dataset_class(OmegaConf.create(composed.value("data")))
    assert dataset_class.__name__ == composed.value("data.custom_cls.name")


def test_the_process_a_recipe_starts_has_a_gpu_machine_s_environment(launch, dry_run):
    # it imports vLLM, whose Triton builds an extension at import: without the machine's cache directory, under the home
    assert launch.environment["TRITON_CACHE_DIR"] == str(dry_run.local_dir / "triton")
    # the NVIDIA driver's cache of the kernels it compiles, under the home by default, is on the machine's disk too,
    # with the driver's largest limit: the default holds less than a trainer's kernels
    assert launch.environment["CUDA_CACHE_PATH"] == str(dry_run.local_dir / "cuda")
    assert int(launch.environment["CUDA_CACHE_MAXSIZE"]) == 4 * 1024**3
    assert launch.environment["HF_HOME"] == str(dry_run.work_dir / "cache" / "hf")
    # the driver prints every line of the cluster's processes into train.log, whose readers count them
    assert launch.environment["RAY_DEDUP_LOGS"] == "0"


def test_the_workers_of_a_launch_get_every_variable_its_tools_read(composed):
    runtime_environment = composed.value(RUNTIME_ENV_KEY)
    env_classes = composed.tool_env_classes()
    read_variables = {
        *LAUNCH_VARIABLES,
        *(variable for env_class in env_classes for variable in FAMILY_VARIABLES[env_class]),
    }

    # Ray takes strings alone: a number Hydra read as one would end the launch
    assert all(isinstance(value, str) for value in runtime_environment.values())
    assert read_variables <= runtime_environment.keys()


def test_the_workers_of_a_launch_encode_on_the_calling_thread(composed):
    # verl turns a tokenizer's thread pool on in every worker of a launch whose runtime environment does not name it
    assert composed.value(RUNTIME_ENV_KEY)["TOKENIZERS_PARALLELISM"] == "false"


def test_the_replicas_of_a_launch_all_reduce_on_vllm_s_own_kernels(composed):
    # vLLM's default hands a replica's tensor-parallel all-reduces to FlashInfer's
    assert composed.value(RUNTIME_ENV_KEY)["VLLM_ALLREDUCE_USE_FLASHINFER"] == "0"


def test_the_replicas_of_a_launch_start_their_gpu_workers_without_numa_binding(composed):
    # verl writes the engine argument on a replica's command line as --no-numa_bind, which vLLM's parser reads as
    # False (tests/examples/test_model_file_on_cpu.py)
    cli_args = build_cli_args_from_config(composed.value("actor_rollout_ref.rollout.engine_kwargs.vllm"))

    assert "--no-numa_bind" in cli_args


def test_the_sizes_of_a_launch_are_those_the_recipes_own_arithmetic_gave(composed):
    run = composed.value("trainer.experiment_name")  # the dry run names a launch's run <recipe>.<GPU>
    sizes = TRAINING_SIZES.get(run) or EVALUATION_SIZES[run.rpartition(".")[2]]

    assert tuple(composed.value(key) for key in SIZE_KEYS) == sizes


def test_other_machines_and_sessions_a_replica_give_a_launch_their_sizes(tmp_path):
    recipe = "examples/models/qwen3_8_27b_pear/train/run_stage3.sh"
    variables = {"TRAINER_NNODES": "4", "ROLLOUT_NNODES": "3", "TP": "4", "SESSIONS_PER_REPLICA": "40"}

    composed = ComposedConfig(RecipeDryRun(REPO, tmp_path).run(recipe, "gb300", variables).composed_config)

    # three rollout machines of 4 GPUs at TP4: three replicas of 40 sessions each
    assert tuple(composed.value(key) for key in SIZE_KEYS) == (80, 30, 120)


def test_the_episodes_of_a_launch_are_files_of_the_tree_each_played_by_one_of_its_tools(composed):
    env_classes = composed.tool_env_classes()
    episode_files = [file for key in EPISODE_FILE_KEYS for file in composed.value(key)]

    assert episode_files
    assert {json.loads(Path(file).read_text())["env_class"] for file in episode_files} <= set(env_classes)


@pytest.mark.parametrize("recipe", APPS_VARIABLES, ids=lambda recipe: Path(recipe).stem)
def test_the_workers_get_the_apps_of_a_server_only_when_the_recipe_was_given_them(tmp_path, recipe):
    variable, own_number = APPS_VARIABLES[recipe]
    gpu = RecipeDryRun.GPUS[0]

    # each launch from a sandbox of its own
    plain = ComposedConfig(RecipeDryRun(REPO, tmp_path / "plain").run(recipe, gpu).composed_config)
    given = ComposedConfig(RecipeDryRun(REPO, tmp_path / "given").run(recipe, gpu, {variable: "20"}).composed_config)

    # the tool config, which the servers and the trainer's session cap read, has the number in both launches
    assert variable not in plain.value(RUNTIME_ENV_KEY)
    assert [config["apps_per_gpu"] for config in plain.tool_configs() if "apps_per_gpu" in config] == [own_number]
    assert given.value(RUNTIME_ENV_KEY)[variable] == "20"
    assert [config["apps_per_gpu"] for config in given.tool_configs() if "apps_per_gpu" in config] == ["20"]


@pytest.mark.parametrize("recipe", TRAINING_RECIPES, ids=lambda recipe: Path(recipe).stem)
def test_a_training_s_replicas_draft_with_the_drafter_the_recipe_was_given(tmp_path, recipe):
    variables = {"SPECULATIVE_TOKENS": "3", "DRAFT_MODEL": "/draft"}

    launch = RecipeDryRun(REPO, tmp_path).run(recipe, RecipeDryRun.GPUS[0], variables)

    # the rollout's MTP keys (a frozen drafter: the actor keeps no MTP layer) and the engine's speculative_config, of
    # which verl builds vLLM's
    composed = ComposedConfig(launch.composed_config)
    mtp = composed.value("actor_rollout_ref.rollout.mtp")
    assert mtp["enable_rollout"] and not mtp["enable"]
    assert (mtp["method"], mtp["num_speculative_tokens"]) == ("pear_mtp", 3)
    assert composed.value("actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config") == {"model": "/draft"}


def test_two_dumps_of_a_recipe_are_the_same_files(tmp_path):
    # each from a sandbox of its own: a dump holds none of its sandbox's paths, so two trees' dumps differ where the
    # trees do
    recipe, gpu = LAUNCHES[0]
    for name in ("first", "second"):
        RecipeDump(argparse.Namespace(root=str(REPO), out=str(tmp_path / name), recipe=[recipe], gpu=[gpu])).run()

    directory = f"{Path(recipe).stem}.{gpu}"
    files = sorted(path.name for path in (tmp_path / "first" / directory).iterdir())
    _, mismatched_files, missing_files = filecmp.cmpfiles(
        tmp_path / "first" / directory, tmp_path / "second" / directory, files, shallow=False
    )
    assert files == ["config.txt", "environment.txt", "overrides.txt", "panel.txt"]
    assert (mismatched_files, missing_files) == ([], [])


def test_stage_1_validates_on_the_held_out_episodes_and_dumps_a_share_of_its_groups_when_asked(tmp_path):
    # the colocated B200 layout, the recipe's variables alone
    launch = RecipeDryRun(REPO, tmp_path).run(STAGE_1, "b200_colocated", VALIDATING_STAGE_1)

    composed = ComposedConfig(launch.composed_config)
    assert composed.value("trainer.v1.trainer_mode") == "colocate_async"
    assert composed.value("data.train_files") == [VALIDATING_STAGE_1["EPISODES"]]
    assert composed.value("data.val_files") == [VALIDATING_STAGE_1["VAL_EPISODES"]]
    assert (
        {json.loads(Path(file).read_text())["env_class"] for key in EPISODE_FILE_KEYS for file in composed.value(key)}
        == set(composed.tool_env_classes())
        == {"pear.envs.libero.env.StatefulLiberoEnv"}
    )
    assert (composed.value("trainer.test_freq"), composed.value("trainer.val_before_train")) == (10, True)
    assert composed.value("data.val_batch_size") is None  # the held-out episodes in one batch
    assert composed.value("trajectory_dump.group_fraction") == 0.05
    # the evaluation's sampling (pear/configs/embodied.yaml), one episode per starting point
    val_kwargs = composed.value("actor_rollout_ref.rollout.val_kwargs")
    assert {key: val_kwargs[key] for key in ("temperature", "top_p", "top_k", "n", "do_sample")} == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": -1,
        "n": 1,
        "do_sample": True,
    }


def test_stage_1_takes_a_tool_config_an_override_names_over_its_variable(tmp_path):
    # as a launch names it with an extra Hydra override, the recipe's TOOL_CONFIG left as it is
    stateful_tool_config = str(LIBERO_CONFIGS / "tool_config_stateful.yaml")
    variables = {key: VALIDATING_STAGE_1[key] for key in ("EPISODES", "VAL_EPISODES")}

    launch = RecipeDryRun(REPO, tmp_path).run(
        STAGE_1, "b200_colocated", variables, (f"{TOOL_CONFIG_KEY}={stateful_tool_config}",)
    )

    composed = ComposedConfig(launch.composed_config)
    assert composed.value(TOOL_CONFIG_KEY) == stateful_tool_config
    assert composed.tool_env_classes() == ["pear.envs.libero.env.StatefulLiberoEnv"]


def test_stage_1_with_another_tool_config_and_the_default_validation_episodes_is_refused_naming_the_variable(tmp_path):
    # the stateful env's tool and episodes, VAL_EPISODES left at LiberoEnv's: a mix the launch's entry point refuses
    # before it starts anything, though the run never validates
    variables = {
        "TOOL_CONFIG": str(LIBERO_CONFIGS / "tool_config_stateful.yaml"),
        "EPISODES": str(LIBERO_CONFIGS / "libero_gso_all_stateful.json"),
        "TEST_FREQ": "-1",
        "VAL_BEFORE_TRAIN": "false",
    }
    launch = RecipeDryRun(REPO, tmp_path).run(STAGE_1, "b200_colocated", variables)

    with pytest.raises(ValueError) as refusal:
        RunConfig(OmegaConf.create(launch.composed_config)).prepare()

    assert "data.val_files (a recipe's VAL_EPISODES) has " in str(refusal.value)
    assert str(refusal.value).endswith(
        "set VAL_EPISODES to episode files of pear.envs.libero.env.StatefulLiberoEnv, or TOOL_CONFIG to a tool config "
        "of pear.envs.libero.env.LiberoEnv"
    )


def test_stage_1_saves_no_frames_with_its_variable_off(tmp_path):
    launch = RecipeDryRun(REPO, tmp_path).run(STAGE_1, "gb300", {"SAVE_FRAMES": "false"})

    assert ComposedConfig(launch.composed_config).value("episode_frames.save") is False


def test_stage_1_without_its_validation_and_dump_variables_runs_as_before(tmp_path):
    dry_run = RecipeDryRun(REPO, tmp_path)

    composed = ComposedConfig(dry_run.run(STAGE_1, "gb300").composed_config)

    # libero_goal's trials 40-49, as the recipe's validation files before
    assert composed.value("data.val_files") == [str(dry_run.tree / "pear/envs/libero/configs/libero_goal_val.json")]
    # LiberoEnv's tool, as the recipe's tool config before
    assert composed.value(TOOL_CONFIG_KEY) == str(dry_run.tree / "pear/envs/libero/configs/tool_config.yaml")
    assert (composed.value("trainer.test_freq"), composed.value("trainer.val_before_train")) == (-1, False)
    assert composed.value("trajectory_dump.group_fraction") == 0.0
    # every episode's frames, saved by default (SAVE_FRAMES)
    assert composed.value("episode_frames.save") is True


@pytest.mark.parametrize("variables, freeze", [({}, False), ({"FREEZE_VISION": "true"}, True)])
def test_stage_1_freezes_the_vision_tower_when_asked_and_trains_it_by_default(tmp_path, variables, freeze):
    launch = RecipeDryRun(REPO, tmp_path).run(STAGE_1, "b200_colocated", variables)

    # the actor's config as the workers build it, with the FSDP2 engine's own
    actor = omega_conf_to_dataclass(OmegaConf.create(launch.composed_config).actor_rollout_ref.actor)
    assert (actor.freeze_vision_tower, actor.engine.freeze_vision_tower) == (freeze, freeze)


def test_stage_1_refuses_a_freeze_of_the_vision_tower_other_than_true_or_false(tmp_path):
    with pytest.raises(RuntimeError, match="FREEZE_VISION=yes: true or false"):
        RecipeDryRun(REPO, tmp_path).run(STAGE_1, "b200_colocated", {"FREEZE_VISION": "yes"})


@pytest.mark.parametrize("variables, length_bonus", [({}, 0), ({"LENGTH_BONUS": "0.2"}, 0.2)])
def test_stage_1_gives_the_length_bonus_when_asked_and_none_by_default(tmp_path, variables, length_bonus):
    launch = RecipeDryRun(REPO, tmp_path).run(STAGE_1, "b200_colocated", variables)

    assert ComposedConfig(launch.composed_config).value("length_bonus") == length_bonus


@pytest.mark.parametrize("length_bonus", ["0.6", "-0.1", "1e-1", "a"])
def test_stage_1_refuses_a_length_bonus_other_than_a_number_from_0_to_half(tmp_path, length_bonus):
    with pytest.raises(RuntimeError, match=f"LENGTH_BONUS={length_bonus}: a number from 0 to 0.5"):
        RecipeDryRun(REPO, tmp_path).run(STAGE_1, "b200_colocated", {"LENGTH_BONUS": length_bonus})


@pytest.mark.parametrize("variables, penalty", [({}, 0), ({"REPETITION_PENALTY": "1.0"}, 1.0)])
def test_stage_1_gives_the_repetition_penalty_when_asked_and_none_by_default(tmp_path, variables, penalty):
    launch = RecipeDryRun(REPO, tmp_path).run(STAGE_1, "b200_colocated", variables)

    assert ComposedConfig(launch.composed_config).value("repetition_penalty") == penalty


@pytest.mark.parametrize("penalty", ["-1", "1e-1", "a"])
def test_stage_1_refuses_a_repetition_penalty_other_than_a_number_of_0_or_more(tmp_path, penalty):
    with pytest.raises(RuntimeError, match=f"REPETITION_PENALTY={penalty}: a number, 0 or more"):
        RecipeDryRun(REPO, tmp_path).run(STAGE_1, "b200_colocated", {"REPETITION_PENALTY": penalty})
