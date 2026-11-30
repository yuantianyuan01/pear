# Task-adaptive sampling (task_sampling, pear.trainer.task_sampler.TaskSampler): the tasks' posteriors and shares, the
# exploration share epsilon, the families drawn uniformly, the state a checkpoint keeps and its warm start from a run's
# logs, and the trainer's parts of it (the draws in place of the dataloader, the task tags, the step's decay, the state
# it saves and the one it starts from).
import json
import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from pear.trainer import trainer as trainer_module
from pear.trainer.task_sampler import TaskSampler, warm_start_state
from pear.trainer.trainer import PearTrainer
from verl.trainer.ppo.v1 import trainer_base

N = 8  # rollout.n
EPSILON = 0.15
ARM, TABLE = "pear.envs.arm.ArmEnv", "pear.envs.table.TableEnv"  # two families: their tools' env classes
SETTINGS = dict(adapted_families=[ARM], group_size=N, decay=0.9, prior_strength=2.0, epsilon=EPSILON, seed=0)


def _rows(tasks: dict[str, tuple[str, str, int]]) -> tuple[list[str], list[str], list[str]]:
    """The rows of tasks, each {task: (family, data source, rows)}: their tasks, data sources and families."""
    rows = [(task, source, family) for task, (family, source, n) in tasks.items() for _ in range(n)]
    return [row[0] for row in rows], [row[1] for row in rows], [row[2] for row in rows]


# the arm's tasks, adapted: three of one data source (move: a first start, a staged one and a solved one) and one of
# its own; the table's two tasks, drawn uniformly, a family of a third of the rows
ARM_TASKS = {
    "move": (ARM, "Move-v0", 4),
    "move/grasped": (ARM, "Move-v0", 2),
    "grip_move": (ARM, "Move-v0", 4),
    "plug": (ARM, "Plug-v0", 2),
}
TASKS = {**ARM_TASKS, "wipe": (TABLE, "Wipe-v0", 4), "dust": (TABLE, "Wipe-v0", 2)}
ROW_N = 18


def _sampler(tasks: dict[str, tuple[str, str, int]] = TASKS, **settings) -> TaskSampler:
    return TaskSampler(*_rows(tasks), **{**SETTINGS, **settings})


def _group(successes: int) -> list[float]:
    return [1.0] * successes + [0.0] * (N - successes)


def _betabinomial_mixed(alpha: float, beta: float) -> float:
    """1 - P(0) - P(n) of BetaBinomial(n, alpha, beta), from its probability mass function."""

    def log_pmf(k: int) -> float:
        return (
            math.lgamma(N + 1)
            - math.lgamma(k + 1)
            - math.lgamma(N - k + 1)
            + math.lgamma(k + alpha)
            + math.lgamma(N - k + beta)
            - math.lgamma(N + alpha + beta)
            + math.lgamma(alpha + beta)
            - math.lgamma(alpha)
            - math.lgamma(beta)
        )

    return 1.0 - math.exp(log_pmf(0)) - math.exp(log_pmf(N))


def _task_probabilities(sampler: TaskSampler, tasks: dict = TASKS) -> dict[str, float]:
    """The probability of drawing a row of each task."""
    probabilities = sampler.row_probabilities()
    row_tasks = np.array(_rows(tasks)[0])
    return {task: float(probabilities[row_tasks == task].sum()) for task in tasks}


# ---- the shares ----


def test_with_no_outcome_an_adapted_family_draws_its_tasks_evenly_and_the_others_their_rows():
    sampler = _sampler()
    probabilities = _task_probabilities(sampler)

    # the arm's 12 rows of 18, evenly over its 4 tasks whatever their seeds; the table's 6 rows evenly over its rows
    for task in ARM_TASKS:
        assert probabilities[task] == pytest.approx(12 / ROW_N / 4)
    assert probabilities["wipe"] == pytest.approx(4 / ROW_N)
    assert probabilities["dust"] == pytest.approx(2 / ROW_N)
    assert sampler.row_probabilities().sum() == pytest.approx(1.0)
    # the adapted family's tasks alone are weighed, at the prior of no data, Beta(1, 1): 1 - 2 / (n + 1)
    assert sampler.tasks == sorted(ARM_TASKS)
    mixed, mean = sampler.task_posteriors()
    assert mixed == pytest.approx(np.full(4, 1 - 2 / (N + 1)))
    assert mean == pytest.approx(np.full(4, 0.5))


def test_a_task_s_mixed_probability_is_the_beta_binomial_s_under_its_posterior():
    sampler = _sampler(prior_strength=3.0)
    sampler.record_group("move", _group(3))
    sampler.record_group("move", _group(1))
    sampler.record_group("grip_move", _group(8))
    mixed, mean = sampler.task_posteriors()

    # the arm's family pools 12 successes in 24 episodes: (12 + 1) / (24 + 2); Move-v0 the same 24 episodes with 3 at it
    family_mean = 13 / 26
    source_mean = (12 + 3 * family_mean) / (24 + 3)
    alpha, beta = 4 + 3 * source_mean, 12 + 3 * (1 - source_mean)
    move = sampler.task_index["move"]
    assert mean[move] == pytest.approx(alpha / (alpha + beta))
    assert mixed[move] == pytest.approx(_betabinomial_mixed(alpha, beta))
    # plug, of a data source with no episode, starts at its family's pooled rate
    plug = sampler.task_index["plug"]
    assert mean[plug] == pytest.approx(family_mean)
    assert mixed[plug] == pytest.approx(_betabinomial_mixed(3 * family_mean, 3 * (1 - family_mean)))


def test_epsilon_of_the_draws_spread_evenly_and_the_rest_by_the_mixed_probabilities():
    sampler = _sampler()
    for _ in range(4):
        sampler.record_group("move/grasped", _group(4))
        sampler.record_group("move", _group(0))
        sampler.record_group("grip_move", _group(8))
    mixed, _ = sampler.task_posteriors()
    shares = sampler.task_shares()

    assert shares == pytest.approx(EPSILON / 4 + (1 - EPSILON) * mixed / mixed.sum())
    assert shares.sum() == pytest.approx(1.0)
    probabilities = _task_probabilities(sampler)
    assert probabilities["move/grasped"] > 2 * probabilities["move"]
    assert probabilities["move/grasped"] > 2 * probabilities["grip_move"]
    # the table's rows, of a family drawn uniformly, keep their share whatever the arm's tasks did
    assert probabilities["wipe"] == pytest.approx(4 / ROW_N)
    assert probabilities["dust"] == pytest.approx(2 / ROW_N)


def test_a_task_the_policy_never_or_always_solves_keeps_its_share_of_epsilon():
    sampler = _sampler(decay=1.0)
    for _ in range(50):
        sampler.record_group("move", _group(0))
        sampler.record_group("grip_move", _group(8))
        sampler.record_group("move/grasped", _group(4))
    shares = sampler.task_shares()

    for task in ("move", "grip_move"):
        assert EPSILON / 4 < shares[sampler.task_index[task]] < EPSILON / 4 + 0.02
    # within a task its rows alike: move's 4 rows share what its task draws
    probabilities = sampler.row_probabilities()
    move_rows = probabilities[: ARM_TASKS["move"][2]]
    assert move_rows == pytest.approx(np.full(4, 12 / ROW_N * shares[sampler.task_index["move"]] / 4))

    metrics = sampler.metrics()
    assert set(metrics) == {
        f"task_sampling/ArmEnv/{name}"
        for name in ("expected_kept", "expected_kept_uniform", "effective_tasks", "episodes")
    }
    assert metrics["task_sampling/ArmEnv/expected_kept"] > metrics["task_sampling/ArmEnv/expected_kept_uniform"]
    assert metrics["task_sampling/ArmEnv/episodes"] == pytest.approx(150 * N)
    assert 1.0 < metrics["task_sampling/ArmEnv/effective_tasks"] < 4.0


def test_a_task_with_no_episode_leans_on_its_data_source_s_and_a_data_source_with_none_on_its_family_s():
    sampler = _sampler()
    for _ in range(6):
        sampler.record_group("move", _group(0))
    mixed, mean = sampler.task_posteriors()
    # move/grasped and grip_move, of move's data source, start low; plug, of a data source of no episode, at its
    # family's pooled rate, which move's failures lower too, less
    assert mean[sampler.task_index["move/grasped"]] < mean[sampler.task_index["plug"]] < 0.5
    assert mixed[sampler.task_index["move/grasped"]] < mixed[sampler.task_index["plug"]] < 1 - 2 / (N + 1)


def test_the_decay_takes_a_task_not_drawn_for_a_while_back_toward_its_prior():
    sampler = _sampler()
    for _ in range(10):
        sampler.record_group("move", _group(0))
    sampler.record_group("move/grasped", _group(4))
    before = sampler.task_posteriors()[0][sampler.task_index["move"]]
    counts = sampler.counts.copy()

    for _ in range(20):
        sampler.decay()

    assert sampler.counts == pytest.approx(counts * 0.9**20)
    assert sampler.task_posteriors()[0][sampler.task_index["move"]] > 3 * before


def test_a_group_of_other_than_n_outcomes_of_0_or_1_is_refused_and_one_of_a_task_not_weighed_is_not_counted():
    sampler = _sampler()
    with pytest.raises(ValueError, match="8 outcomes of 0 or 1"):
        sampler.record_group("move", [1.0, 0.0])
    with pytest.raises(ValueError, match="8 outcomes of 0 or 1"):
        sampler.record_group("move", [0.5] * N)

    sampler.record_group("wipe", _group(4))  # of the table, drawn uniformly
    sampler.record_group("Toaster-v0", _group(4))  # of a pool before this one: restored from its checkpoint
    assert not sampler.counts.any()


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"decay": 0.0}, "decay"),
        ({"decay": 1.5}, "decay"),
        ({"prior_strength": 0.0}, "prior_strength"),
        ({"epsilon": 0.0}, "epsilon"),
        ({"epsilon": 1.5}, "epsilon"),
        ({"adapted_families": []}, "env_classes"),
        ({"adapted_families": [ARM, "pear.envs.arm.ArmEnvTypo"]}, r"\['pear.envs.arm.ArmEnvTypo'\] has no row"),
    ],
)
def test_settings_out_of_range_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        _sampler(**settings)


def test_a_task_of_two_data_sources_is_refused():
    with pytest.raises(ValueError, match="one data source and one family"):
        TaskSampler(["move", "move"], ["Move-v0", "Move-v1"], [ARM, ARM], **SETTINGS)


def test_the_draws_follow_the_row_probabilities():
    sampler = _sampler()
    for _ in range(3):
        sampler.record_group("move/grasped", _group(4))
        sampler.record_group("move", _group(0))
    counts = np.bincount(sampler.draw(40_000), minlength=ROW_N)

    assert counts / 40_000 == pytest.approx(sampler.row_probabilities(), abs=0.01)


# ---- the state ----


def test_a_restored_sampler_weighs_and_draws_as_the_saved_one_goes_on():
    saved = _sampler()
    for successes in (0, 3, 8, 5):
        saved.record_group("move", _group(successes))
        saved.decay()
    saved.record_group("plug", _group(2))
    saved.draw(7)  # the generator moved on before the checkpoint
    state = json.loads(json.dumps(saved.state_dict()))  # through the checkpoint's file

    restored = _sampler(seed=123)
    assert restored.load_state_dict(state) == []
    assert restored.counts == pytest.approx(saved.counts)
    assert restored.row_probabilities() == pytest.approx(saved.row_probabilities())
    assert restored.draw(20) == saved.draw(20)
    # the file tells each task's posterior and share too
    assert state["tasks"]["move"]["successes"] == pytest.approx(saved.counts[saved.task_index["move"], 0])
    assert state["tasks"]["plug"]["share"] == pytest.approx(saved.task_shares()[saved.task_index["plug"]])


def test_a_sampler_restored_on_another_pool_drops_the_tasks_it_lost_and_starts_its_new_ones_at_their_prior():
    saved = _sampler()
    saved.record_group("move", _group(2))
    saved.record_group("plug", _group(6))
    state = json.loads(json.dumps(saved.state_dict()))

    pool = {task: spec for task, spec in TASKS.items() if task != "plug"} | {"wire": (ARM, "Wire-v0", 2)}
    restored = _sampler(pool)
    assert restored.load_state_dict(state) == ["plug"]
    assert restored.counts[restored.task_index["move"]] == pytest.approx((2, 6))
    assert not restored.counts[restored.task_index["wire"]].any()


def _episode_end(task: str, success: bool, step: int, episode_uid: str, **record) -> str:
    """An EPISODE_END line as a pod's log holds the agent loop's warning (its record's repr)."""
    record = {
        "env_class": "ArmEnv",
        "task": task,
        "success": success,
        "episode_uid": episode_uid,
        "step": step,
        "validation": False,
        **record,
    }
    return f"(AgentLoopWorkerTQ pid=1) WARNING:2026-11-23 21:00:01,232:EPISODE_END {record}\n"


def test_the_warm_start_counts_a_run_s_training_episodes_once_each_discounted_from_their_step(tmp_path):
    log, other_log = tmp_path / "pod.log", tmp_path / "train.log"
    log.write_text(
        _episode_end("move", True, 7, "a")
        + _episode_end("move", False, 9, "b")
        + "[progress] 21:00:01 | step 9 | judged 3 kept 1\n"
        + _episode_end("grip_move", True, 9, "c")
        + _episode_end("grip_move", True, 9, "d", validation=True)  # a validation's: not the policy's training
        + _episode_end("libero_goal/task_3", False, 9, "e", env_class="StatefulLiberoEnv")  # of a family not adapted
    )
    other_log.write_text(_episode_end("move", True, 7, "a"))  # the same episode in two logs: once

    state = warm_start_state([str(log), str(other_log)], ["ArmEnv"], decay=0.5, seed=0)

    assert state["tasks"] == {
        "grip_move": {"successes": 1.0, "failures": 0.0},
        "move": {"successes": 0.25, "failures": 1.0},  # step 7's success two steps before the last, 9
    }
    assert state["warm_start"] == {"logs": [str(log), str(other_log)], "episodes": 3, "last_step": 9, "decay": 0.5}
    sampler = _sampler()
    assert sampler.load_state_dict(state) == []
    assert sampler.counts[sampler.task_index["move"]] == pytest.approx((0.25, 1.0))
    assert sampler.rng.bit_generator.state == np.random.default_rng(0).bit_generator.state  # the generator of the seed

    with pytest.raises(ValueError, match="no training episode"):
        warm_start_state([str(log)], ["TableEnv"], decay=0.5, seed=0)


def test_the_warm_start_s_command_writes_the_state(tmp_path):
    log, output = tmp_path / "pod.log", tmp_path / "task_sampler_warm_start.json"
    log.write_text(_episode_end("move", True, 7, "a") + _episode_end("plug", False, 8, "b"))

    command = [sys.executable, "-m", "pear.trainer.task_sampler", str(log), "--env-class", "ArmEnv", "--decay", "0.9"]
    subprocess.run([*command, "--output", str(output)], check=True, capture_output=True)

    state = json.loads(output.read_text())
    assert state["tasks"] == {
        "move": {"successes": pytest.approx(0.9), "failures": 0.0},
        "plug": {"successes": 0.0, "failures": 1.0},
    }


# ---- the trainer's parts ----


def _trainer(tmp_path, sampler: TaskSampler | None, resume_mode: str = "auto", warm_start: str | None = None):
    """PEAR's trainer as task sampling uses it: its config, its task sampler and a dataset of the sampler's rows."""
    trainer = object.__new__(PearTrainer)
    trainer.config = OmegaConf.create(
        {
            "data": {"gen_batch_size": 1},
            "trainer": {
                "default_local_dir": str(tmp_path / "ckpt"),
                "resume_mode": resume_mode,
                "resume_from_path": str(tmp_path / "ckpt" / "global_step_5") if resume_mode == "resume_path" else None,
            },
            "task_sampling": {"warm_start": warm_start},
        }
    )
    trainer.task_sampler = sampler
    trainer.replay_buffer = SimpleNamespace()  # built in the constructor, a resume tells it the restored trajectories
    trainer.global_steps = 5
    trainer.train_dataset = [
        {"index": index, "extra_info": {"index": index}, "dummy_tensor": torch.tensor([0], dtype=torch.uint8)}
        for index in range(ROW_N)
    ]
    return trainer


def _resume_at(monkeypatch, step: int) -> None:
    """verl's checkpoint load, which resumes at ``step`` (0: no checkpoint), and an empty transfer queue."""
    monkeypatch.setattr(trainer_base.PPOTrainer, "_load_checkpoint", lambda self: setattr(self, "global_steps", step))
    monkeypatch.setattr(trainer_module.tq, "kv_list", lambda partition_id: {})


def test_the_trainer_s_rows_are_the_task_sampler_s_draws(tmp_path):
    sampler = _sampler()
    sampler.record_group("move/grasped", _group(4))
    twin = _sampler()
    twin.record_group("move/grasped", _group(4))
    trainer = _trainer(tmp_path, sampler)

    drawn = [int(trainer._next_dataloader_batch()["index"][0]) for _ in range(30)]

    assert drawn == twin.draw(30)


def test_each_prompt_is_tagged_with_its_row_s_task(monkeypatch, tmp_path):
    trainer = _trainer(tmp_path, _sampler())
    monkeypatch.setattr(
        trainer_base.PPOTrainer, "_prompt_tags", lambda self, batch: [{"is_prompt": True} for _ in range(len(batch))]
    )
    rows = [trainer.train_dataset[index] for index in (0, 5, 17)]
    batch = trainer_module.tu.get_tensordict(trainer_module.collate_fn(rows))
    tags = trainer._prompt_tags(batch)

    assert [tag["task"] for tag in tags] == ["move", "move/grasped", "dust"]


def test_each_step_ages_the_counted_outcomes_once(monkeypatch, tmp_path):
    sampler = _sampler()
    sampler.record_group("move", _group(3))
    trainer = _trainer(tmp_path, sampler)
    monkeypatch.setattr(trainer_module.PPOTrainerSeparateAsync, "on_step_begin", lambda self: None)

    trainer.on_step_begin()

    assert sampler.counts[sampler.task_index["move"]] == pytest.approx((3 * 0.9, 5 * 0.9))


@pytest.mark.parametrize("resume_mode", ["auto", "resume_path"])
def test_a_checkpoint_keeps_the_sampler_s_state_which_a_resume_restores_before_any_warm_start(
    monkeypatch, tmp_path, resume_mode
):
    sampler = _sampler()
    sampler.record_group("move", _group(3))
    sampler.draw(3)
    saved_files = []

    def verl_save(self):  # the file is in the step folder before verl marks the checkpoint complete
        saved_files.extend(path.name for path in (tmp_path / "ckpt" / "global_step_5").iterdir())

    monkeypatch.setattr(trainer_base.PPOTrainer, "_save_checkpoint", verl_save)
    _trainer(tmp_path, sampler)._save_checkpoint()
    assert saved_files == [PearTrainer.TASK_SAMPLER_FILE]

    warm_start = tmp_path / "warm_start.json"
    other = _sampler()
    other.record_group("plug", _group(8))
    warm_start.write_text(json.dumps(other.state_dict()))
    _resume_at(monkeypatch, 5)
    resumed = _trainer(tmp_path, _sampler(), resume_mode, warm_start=str(warm_start))
    resumed._load_checkpoint()

    assert resumed.task_sampler.counts == pytest.approx(sampler.counts)
    assert resumed.task_sampler.draw(10) == sampler.draw(10)


@pytest.mark.parametrize("checkpoint_step", [5, 0], ids=["a-checkpoint-without-its-state", "no-checkpoint"])
def test_without_a_state_in_the_checkpoint_the_sampler_starts_from_the_warm_start(
    monkeypatch, tmp_path, checkpoint_step
):
    (tmp_path / "ckpt" / "global_step_5").mkdir(parents=True)  # a checkpoint of a launch without task sampling
    warm_start = tmp_path / "warm_start.json"
    log = tmp_path / "pod.log"
    log.write_text(_episode_end("move", True, 7, "a") + _episode_end("move", False, 7, "b"))
    warm_start.write_text(json.dumps(warm_start_state([str(log)], ["ArmEnv"], decay=0.9, seed=0)))
    _resume_at(monkeypatch, checkpoint_step)
    resumed = _trainer(tmp_path, _sampler(), warm_start=str(warm_start))

    resumed._load_checkpoint()

    assert resumed.task_sampler.counts[resumed.task_sampler.task_index["move"]] == pytest.approx((1.0, 1.0))


def test_without_a_state_in_the_checkpoint_nor_a_warm_start_a_resumed_launch_ends(monkeypatch, tmp_path):
    (tmp_path / "ckpt" / "global_step_5").mkdir(parents=True)
    _resume_at(monkeypatch, 5)

    with pytest.raises(ValueError, match="no checkpoint has one and warm_start is unset"):
        _trainer(tmp_path, _sampler())._load_checkpoint()


def test_a_fresh_launch_without_a_warm_start_starts_from_the_prior(monkeypatch, tmp_path):
    _resume_at(monkeypatch, 0)
    trainer = _trainer(tmp_path, _sampler())

    trainer._load_checkpoint()

    assert not trainer.task_sampler.counts.any()


def test_a_warm_start_that_is_not_there_ends_the_launch(monkeypatch, tmp_path):
    _resume_at(monkeypatch, 0)

    with pytest.raises(FileNotFoundError):
        _trainer(tmp_path, _sampler(), warm_start=str(tmp_path / "missing.json"))._load_checkpoint()


def test_task_sampling_requires_the_group_filter_whose_judgments_it_counts():
    config = OmegaConf.create(
        {
            "trainer": {"v1": {"trainer_mode": "separate_async"}},
            "length_bonus": 0.0,
            "task_sampling": {"enable": True},
            "algorithm": {"filter_groups": {"enable": False}},
        }
    )
    with pytest.raises(ValueError, match="task_sampling.enable=true requires algorithm.filter_groups.enable=true"):
        PearTrainer(config)


def test_without_task_sampling_the_trainer_s_rows_are_the_dataloader_s(monkeypatch, tmp_path):
    trainer = _trainer(tmp_path, None)
    monkeypatch.setattr(trainer_base.PPOTrainer, "_next_dataloader_batch", lambda self: "the dataloader's row")
    monkeypatch.setattr(
        trainer_base.PPOTrainer, "_prompt_tags", lambda self, batch: [{"is_prompt": True} for _ in range(len(batch))]
    )

    assert trainer._next_dataloader_batch() == "the dataloader's row"
    batch = trainer_module.tu.get_tensordict(trainer_module.collate_fn(trainer.train_dataset[:2]))
    assert trainer._prompt_tags(batch) == [{"is_prompt": True, "tool_selection": None}] * 2
    on_step_begin = []
    monkeypatch.setattr(trainer_module.PPOTrainerSeparateAsync, "on_step_begin", lambda self: on_step_begin.append(1))
    trainer.on_step_begin()
    assert on_step_begin == [1]
    _resume_at(monkeypatch, 5)
    trainer._load_checkpoint()  # no state to look for


def test_the_task_sampler_s_rows_are_the_episode_files_with_their_tasks(monkeypatch, tmp_path):
    galaxea, libero = tmp_path / "galaxea.json", tmp_path / "libero.json"
    galaxea.write_text(
        json.dumps(
            {
                "env_class": "pear.envs.galaxea_dojo.env.GalaxeaDojoFrankaEnv",
                "data_source": "task",
                "env": [
                    {"task": ["Manipulate-v0"], "reset_point": ["initial", "grasped"], "mode": ["move"], "seed": "0-2"},
                    {"task": ["Appliance-TableLamp-v0"], "reset_point": ["episode_start"], "seed": "0-1"},
                ],
            }
        )
    )
    libero.write_text(
        json.dumps(
            {
                "env_class": "pear.envs.libero.env.StatefulLiberoEnv",
                "data_source": "suite",
                "env": {"suite": ["libero_goal"], "task_id": "0-1", "trial_id": "0-4"},
            }
        )
    )
    from pear.agent_loop.dataset import EpisodeDataset

    dataset = object.__new__(EpisodeDataset)
    dataset.data_files, dataset.max_samples = [str(libero), str(galaxea)], -1
    dataset._read_files_and_tokenize()
    trainer = object.__new__(PearTrainer)
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"rollout": {"n": N}},
            "task_sampling": {
                "enable": True,
                "env_classes": ["pear.envs.galaxea_dojo.env.GalaxeaDojoFrankaEnv"],
                "epsilon": EPSILON,
                "decay": 0.9,
                "prior_strength": 2.0,
                "seed": 0,
                "pool_families": False,
                "task_weight_power": 0.0,
                "warm_windows": [],
            },
        }
    )
    trainer.replay_buffer = SimpleNamespace(record_group=None)  # built before the dataset, in the constructor
    monkeypatch.setattr(
        trainer_base.PPOTrainer, "_init_dataloader", lambda self: setattr(self, "train_dataset", dataset)
    )

    trainer._init_dataloader()

    sampler = trainer.task_sampler
    assert sampler.row_tasks[:10] == ["libero_goal/task_0"] * 5 + ["libero_goal/task_1"] * 5
    assert (
        sampler.row_tasks[10:]
        == ["Manipulate-v0/move"] * 3 + ["Manipulate-v0/move/grasped"] * 3 + ["Appliance-TableLamp-v0"] * 2
    )
    # galaxea's tasks alone are weighed, Manipulate-v0's two of one data source, the lamp of its own
    assert sampler.tasks == ["Appliance-TableLamp-v0", "Manipulate-v0/move", "Manipulate-v0/move/grasped"]
    assert len(set(sampler.task_source_ids.tolist())) == 2
    # LIBERO keeps its 10 rows of 18, each as likely; galaxea's 8 rows go evenly over its 3 tasks
    probabilities = sampler.row_probabilities()
    assert probabilities[:10] == pytest.approx(np.full(10, 1 / 18))
    assert probabilities[10:13] == pytest.approx(np.full(3, 8 / 18 / 3 / 3))
    assert probabilities[16:] == pytest.approx(np.full(2, 8 / 18 / 3 / 2))
    # the replay buffer's judged groups now reach the sampler: galaxea's counted, LIBERO's not
    trainer.replay_buffer.record_group("Manipulate-v0/move", _group(3))
    trainer.replay_buffer.record_group("libero_goal/task_0", _group(3))
    assert sampler.counts.sum() == pytest.approx(N)
    assert sampler.counts[sampler.task_index["Manipulate-v0/move"]] == pytest.approx((3, 5))


def test_pool_families_treats_tasks_across_families_as_one_unified_pool_with_optional_sqrt_weighting():
    # Two families: TableEnv has 2 solved tasks (9 rows each), ArmEnv has 1 small task (1 row) and 1 large task (16 rows)
    pool = {
        "solved_a": (TABLE, "SuiteA", 9),
        "solved_b": (TABLE, "SuiteA", 9),
        "small_arm": (ARM, "CatSmall", 1),
        "large_arm": (ARM, "CatLarge", 16),
    }
    sampler = _sampler(pool, adapted_families=[ARM, TABLE], pool_families=True, task_weight_power=0.5)
    # Initial base weights: sqrt(9)=3, sqrt(9)=3, sqrt(1)=1, sqrt(16)=4 -> total 11 (Table=6/11, Arm=5/11)
    assert sampler.row_probabilities().sum() == pytest.approx(1.0)
    m0 = sampler.metrics()
    assert m0["task_sampling/TableEnv/family_share"] == pytest.approx(6 / 11)
    assert m0["task_sampling/ArmEnv/family_share"] == pytest.approx(5 / 11)

    # Mark TableEnv tasks solved (100% pass) and ArmEnv tasks mixed (50% pass) -> share shifts strongly to ArmEnv
    for _ in range(15):
        sampler.record_group("solved_a", _group(8))
        sampler.record_group("solved_b", _group(8))
        sampler.record_group("small_arm", _group(4))
        sampler.record_group("large_arm", _group(4))
    m1 = sampler.metrics()
    assert m1["task_sampling/ArmEnv/family_share"] > 0.85
    assert m1["task_sampling/TableEnv/family_share"] < 0.15
    assert m1["task_sampling/ArmEnv/family_share"] + m1["task_sampling/TableEnv/family_share"] == pytest.approx(1.0)
    # Within ArmEnv, large_arm (sqrt 16 = 4) gets ~4x the share of small_arm (sqrt 1 = 1), not 16x or 1x
    shares = sampler.task_shares()
    assert shares[sampler.task_index["large_arm"]] / shares[sampler.task_index["small_arm"]] == pytest.approx(4.0, rel=0.05)


def test_pool_families_refuses_unadapted_families_and_bad_task_weight_power():
    with pytest.raises(ValueError, match="pool_families=true requires every family"):
        _sampler(adapted_families=[ARM], pool_families=True)
    with pytest.raises(ValueError, match="task_weight_power"):
        _sampler(task_weight_power=-0.1)
    with pytest.raises(ValueError, match="task_weight_power"):
        _sampler(task_weight_power=1.2)


def test_warm_window_round_robins_active_rows_for_k_uses_giving_exact_reuse_ratio():
    # Large ArmEnv pool (200 rows) + TableEnv pool (40 rows): warm window of W=5, K=4 on ArmEnv only
    pool = {
        "arm_a": (ARM, "CatA", 100),
        "arm_b": (ARM, "CatB", 100),
        "table_a": (TABLE, "SuiteA", 40),
    }
    sampler = _sampler(
        pool,
        adapted_families=[ARM, TABLE],
        pool_families=True,
        task_weight_power=0.5,
        warm_windows=[{"env_class": ARM, "size": 5, "uses": 4, "max_consec_fails": 0, "retire_on_all_pass": False}],
    )
    draws = sampler.draw(400)
    arm_rows = [r for r in draws if sampler.families[sampler.row_family_ids[r]] == ARM]
    # First 5 arm draws must be 5 distinct rows (round-robin fill of W=5)
    assert len(set(arm_rows[:5])) == 5
    # Next 15 arm draws (rounds 2, 3, 4 of W=5) must reuse the exact same 5 rows (100% warm hit!)
    assert set(arm_rows[5:20]) == set(arm_rows[:5])
    # Exact reuse ratio over 4*5 = 20 draws: 5 unique cold opens, 15 warm hits = 75% = (K-1)/K
    assert arm_rows[:5] == arm_rows[5:10] == arm_rows[10:15] == arm_rows[15:20]
    # Round 5 (after K=4 uses) rotates all 5 slots to fresh rows
    assert not (set(arm_rows[20:25]) & set(arm_rows[:5]))
    metrics = sampler.metrics()
    assert metrics["task_sampling/ArmEnv/window_size"] == 5.0
    assert metrics["task_sampling/ArmEnv/window_rotations"] >= 5.0


def test_warm_window_retires_early_on_all_pass_and_consecutive_all_fail():
    pool = {"arm_a": (ARM, "CatA", 50), "table_a": (TABLE, "SuiteA", 10)}
    sampler = _sampler(
        pool,
        adapted_families=[ARM, TABLE],
        pool_families=True,
        warm_windows=[{"env_class": ARM, "size": 2, "uses": 8, "max_consec_fails": 2, "retire_on_all_pass": True}],
    )
    # Trigger window fill
    arm_draws = []
    while len(arm_draws) < 2:
        [r] = sampler.draw(1)
        if sampler.families[sampler.row_family_ids[r]] == ARM:
            arm_draws.append(r)
    row0, row1 = arm_draws[0], arm_draws[1]
    assert row0 != row1

    # 1) All-pass retires row0 immediately
    sampler.record_group("arm_a", _group(N), row_index=row0)
    active_after_pass = {s["row"] for s in sampler._warm_windows[sampler.families.index(ARM)]["slots"]}
    assert row0 not in active_after_pass and row1 in active_after_pass

    # 2) One all-fail keeps row1; mixed resets consec_fails; two consecutive all-fails retire row1
    sampler.record_group("arm_a", _group(0), row_index=row1)
    assert row1 in {s["row"] for s in sampler._warm_windows[sampler.families.index(ARM)]["slots"]}
    sampler.record_group("arm_a", _group(3), row_index=row1)  # mixed resets streak
    sampler.record_group("arm_a", _group(0), row_index=row1)
    assert row1 in {s["row"] for s in sampler._warm_windows[sampler.families.index(ARM)]["slots"]}
    sampler.record_group("arm_a", _group(0), row_index=row1)  # 2nd consecutive all-fail -> retire!
    assert row1 not in {s["row"] for s in sampler._warm_windows[sampler.families.index(ARM)]["slots"]}


def test_warm_window_state_roundtrips_through_checkpoint_and_refuses_bad_config():
    pool = {"arm_a": (ARM, "CatA", 50), "table_a": (TABLE, "SuiteA", 20)}
    ww = [{"env_class": ARM, "size": 4, "uses": 6, "max_consec_fails": 2, "retire_on_all_pass": True}]
    saved = _sampler(pool, adapted_families=[ARM, TABLE], pool_families=True, warm_windows=ww)
    saved.draw(15)
    state = json.loads(json.dumps(saved.state_dict()))

    restored = _sampler(pool, adapted_families=[ARM, TABLE], pool_families=True, warm_windows=ww, seed=99)
    assert restored.load_state_dict(state) == []
    assert restored.draw(30) == saved.draw(30)

    with pytest.raises(ValueError, match="unknown env_class"):
        _sampler(pool, adapted_families=[ARM, TABLE], warm_windows=[{"env_class": "NoSuchEnv", "size": 4, "uses": 4}])
    with pytest.raises(ValueError, match="size="):
        _sampler(pool, adapted_families=[ARM, TABLE], warm_windows=[{"env_class": ARM, "size": 0, "uses": 4}])


def test_warm_window_deferred_commit_never_burns_or_rotates_skipped_draws():
    pool = {"arm_a": (ARM, "CatA", 50), "table_a": (TABLE, "SuiteA", 20)}
    sampler = _sampler(
        pool,
        adapted_families=[ARM, TABLE],
        pool_families=True,
        warm_windows=[{"env_class": ARM, "size": 3, "uses": 2, "max_consec_fails": 0, "retire_on_all_pass": False}],
    )
    fid = sampler.families.index(ARM)
    # Draw 50 times with auto_commit=False (simulating session-cap skips): cursor, uses_left, rotations must not move!
    skipped_arm_rows = []
    for _ in range(100):
        [r] = sampler.draw(1, auto_commit=False)
        if sampler.row_family_ids[r] == fid:
            skipped_arm_rows.append(r)
    assert len(skipped_arm_rows) > 10
    assert len(set(skipped_arm_rows)) == 1  # pinned at cursor 0 while uncommited
    assert sampler._warm_windows[fid]["rotations"] == 0
    assert [s["uses_left"] for s in sampler._warm_windows[fid]["slots"]] == [2, 2, 2]

    # Now commit 6 actual draws (3 slots x 2 uses) -> exact 3 rotations after 6 commits
    committed = []
    while len(committed) < 6:
        [r] = sampler.draw(1, auto_commit=False)
        if sampler.row_family_ids[r] == fid:
            sampler.commit_window_row(r)
            committed.append(r)
    assert committed[:3] == committed[3:6]
    assert len(set(committed[:3])) == 3
    assert sampler._warm_windows[fid]["rotations"] == 3


def test_warm_window_record_failure_retires_broken_row_without_corrupting_counts():
    pool = {"arm_a": (ARM, "CatA", 50), "table_a": (TABLE, "SuiteA", 10)}
    sampler = _sampler(
        pool,
        adapted_families=[ARM, TABLE],
        pool_families=True,
        warm_windows=[{"env_class": ARM, "size": 2, "uses": 8, "max_consec_fails": 2, "retire_on_all_pass": True}],
    )
    fid = sampler.families.index(ARM)
    row0 = next(r for r in sampler.draw(20) if sampler.row_family_ids[r] == fid)
    counts_before = sampler.counts.copy()

    sampler.record_failure(row0)
    assert row0 in {s["row"] for s in sampler._warm_windows[fid]["slots"]}
    sampler.record_failure(row0)
    assert row0 not in {s["row"] for s in sampler._warm_windows[fid]["slots"]}
    assert np.array_equal(sampler.counts, counts_before)
