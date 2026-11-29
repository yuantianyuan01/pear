import logging
import time
import types
import uuid

import pytest
import ray
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta

from pear.envs.libero.env import LiberoEnv
from pear.monitor import progress_tracker
from pear.monitor.behavior import EnvClassSpec, move
from pear.monitor.progress_tracker import ProgressTracker
from pear.monitor.rollout_window import RolloutWindows, window_stats
from pear.trainer.trainer import PearColocateTrainer
from verl.trainer.ppo.v1 import trainer_base

STEPS = 5  # the run's training steps
TEST_FREQ = 2  # a validation every TEST_FREQ steps, and at the last
NODES = 8  # the run's (trainer.nnodes)
RUN_DIR = "/runs/a_run"  # the run's directory, which names its launch's progress tracker
ENV_CLASSES = [EnvClassSpec.of(LiberoEnv)]  # the env classes of the run's tool config
REAL_BEGIN_LAUNCH = ProgressTracker.__dict__["begin_launch"]  # the fixture's trainer has a stand-in
GENERATION_METRICS = ("training/turn_tokens/", "training/assistant_turns/")  # PearTrainerMixin.turn_token_metrics'


class ColocatedReplicas:
    """The checkpoint manager of colocated replicas: whether they hold their KV cache and generate, and the version of
    their weights; a sleep would discard the rollout kernels' state with the weights (PearColocateTrainer)."""

    def __init__(self) -> None:
        # as the init's checkpoint load leaves them (PearColocateTrainer._load_checkpoint)
        self.kv_cache, self.generating, self.version = False, False, None

    def abort_replicas(self) -> None:
        self.generating = False

    def release_kv_cache_replicas(self) -> None:
        assert not self.generating
        self.kv_cache = False

    def update_weights(self, global_steps: int) -> None:
        assert not self.generating
        self.version = global_steps

    def resume_kv_cache_replicas(self) -> None:
        self.kv_cache = True

    def resume_generation_replicas(self) -> None:
        assert self.kv_cache
        self.generating = True

    def sleep_replicas(self) -> None:
        raise AssertionError("a colocated replica never sleeps")


class Recorder:
    """Stands in for what verl's fit builds besides the trainer: its tracking, its table loggers, the skip manager and
    the transfer queue."""

    def __init__(self, *args, **kwargs) -> None:
        self.logged = []

    def log(self, *args, data: dict | None = None, **kwargs) -> None:
        self.logged.append(data)

    init = set_step = kv_clear = staticmethod(lambda *args, **kwargs: None)


@pytest.fixture
def trainer(monkeypatch) -> PearColocateTrainer:
    """PEAR's colocate trainer around verl's fit, its steps and validations stand-ins that record the replicas they
    found: a step samples (on_sample_end), a validation generates on the replicas as verl's _validate does."""
    for name in ("Tracking", "ValidationGenerationsLogger", "DapoFilteredRewardTableLogger"):
        monkeypatch.setattr(trainer_base, name, Recorder)
    monkeypatch.setattr(trainer_base, "SkipManager", Recorder())
    monkeypatch.setattr(trainer_base, "tq", Recorder())

    trainer = object.__new__(PearColocateTrainer)
    trainer.progress_tracker = "the launch's progress tracker"  # as the runner claimed it
    trainer.launches = []  # (tracker, first step) of each launch fit began

    def begin_launch(tracker: str, step: int) -> None:
        trainer.launches.append((tracker, step))

    monkeypatch.setattr(ProgressTracker, "begin_launch", staticmethod(begin_launch))
    trainer.config = OmegaConf.create(
        {
            "run_dir": RUN_DIR,
            "trainer": {
                "project_name": "pear",
                "experiment_name": "validation",
                "logger": ["console"],
                "val_before_train": True,
                "val_only": False,
                "test_freq": TEST_FREQ,
                "save_freq": -1,
                "total_epochs": 1,
                "v1": {"colocate_async": {"num_warmup_batches": 0}},
            },
            "global_profiler": {"steps": None},
            "skip": {"rollout_tq": {"enable": False}},
        }
    )
    trainer.checkpoint_manager = ColocatedReplicas()
    trainer.global_steps, trainer.steps_per_epoch, trainer.total_training_steps = 0, STEPS, STEPS
    trainer.validations = []  # (step, KV cache held, generating, weights' version) at each validation

    def step(metrics: dict, timing_raw: dict) -> types.SimpleNamespace:
        assert trainer.checkpoint_manager.generating  # the step's batch comes from the replicas' rollout
        trainer.on_sample_end()
        return types.SimpleNamespace(keys=[], partition_id="train")

    def validate() -> dict:
        replicas = trainer.checkpoint_manager
        trainer.validations.append((trainer.global_steps, replicas.kv_cache, replicas.generating, replicas.version))
        return {"val-success/all/rate": 0.5}

    trainer.step, trainer._validate = step, validate
    for method in (
        "_reissue_inflight_prompts",
        "_start_profiling",
        "_stop_profiling",
        "_compute_metrics",
        "_shutdown_dump_executor",
        "_shutdown_train_loader_workers",
    ):
        setattr(trainer, method, lambda *args, **kwargs: None)

    return trainer


def test_the_colocate_trainer_validates_on_replicas_that_generate_with_the_weights_of_the_validated_step(trainer):
    trainer.on_init_end()  # as init() ends: the weights of the start, the KV cache and the generation given back

    trainer.fit(agent_loop_manager=None)

    # before the first step, every TEST_FREQ steps and at the last: each on replicas that hold their KV cache and
    # generate (an update releases the cache, the sync after it gives it back before verl's fit validates)
    assert trainer.validations == [
        (0, True, True, 0),
        (2, True, True, 2),
        (4, True, True, 4),
        (STEPS, True, True, STEPS),
    ]
    # the step's metrics carry the validation's
    assert [data for data in trainer.logger.logged if "val-success/all/rate" in data] == [
        {"val-success/all/rate": 0.5}
    ] * 4
    # the launch's progress tracker, which the runner claimed, began before its first step
    assert trainer.launches == [("the launch's progress tracker", 1)]


def test_every_validation_runs_in_the_trainer_s_phase_testing(trainer, caplog):
    # the progress panel tells the sampler's polls of a validation from a step's by the phase line before them
    # (pear.monitor.driver_log): the validation before the first step logs its phase too
    validate = trainer._validate
    phases_at_validation = []

    def validate_in_phase() -> dict:
        phases = [record.getMessage() for record in caplog.records if record.getMessage().startswith("phase ")]
        phases_at_validation.append(phases[-1:])
        return validate()

    trainer._validate = validate_in_phase
    trainer.on_init_end()

    with caplog.at_level(logging.INFO, logger=trainer_base.logger.name):
        trainer.fit(agent_loop_manager=None)

    assert phases_at_validation == [["phase testing"]] * 4


def test_the_validation_metrics_count_the_successes_by_suite_and_over_all():
    trainer = object.__new__(PearColocateTrainer)
    trainer.global_steps = 10
    data_sources = ["libero_goal"] * 3 + ["libero_spatial"] * 2
    successes = [1.0, 0.0, 1.0, 0.0, 0.0]
    # one validation group per episode (rollout.val_kwargs.n=1); the sixth episode's session failed
    expected_counts = {(source, f"uid{index}"): 1 for index, source in enumerate([*data_sources, "libero_object"])}
    infos = {"reward": successes, "success": successes, "done": [1.0] * 5}

    metrics = trainer._val_metrics_update(
        data_sources, [f"uid{index}" for index in range(5)], infos, [3] * 5, expected_acc_counts=expected_counts
    )

    assert {key: value for key, value in metrics.items() if key.startswith("val-success/")} == {
        "val-success/libero_goal/episodes": 3,
        "val-success/libero_goal/successes": 2,
        "val-success/libero_goal/rate": pytest.approx(2 / 3),
        "val-success/libero_spatial/episodes": 2,
        "val-success/libero_spatial/successes": 0,
        "val-success/libero_spatial/rate": 0.0,
        "val-success/all/episodes": 5,
        "val-success/all/successes": 2,
        "val-success/all/rate": pytest.approx(2 / 5),
        "val-success/lost_episodes": 1,
    }
    # verl's own, by suite, stay
    assert metrics["val-core/libero_goal/reward/mean@1"] == pytest.approx(2 / 3)


def test_the_generation_metrics_are_per_assistant_turn_over_the_batch_s_trajectories():
    turn_tokens = [
        {"generated": [100, 40, 60], "thinking": [80, 20, 60]},  # its last turn, cut by the budget, never closed it
        {"generated": [30], "thinking": [10]},  # a parse failure: its one turn had no usable action
    ]

    metrics = PearColocateTrainer.turn_token_metrics(turn_tokens)

    assert metrics == {
        "training/turn_tokens/generated/mean": pytest.approx((100 + 40 + 60 + 30) / 4),
        "training/turn_tokens/generated/median": pytest.approx((40 + 60) / 2),
        "training/turn_tokens/thinking/mean": pytest.approx((80 + 20 + 60 + 10) / 4),
        "training/turn_tokens/thinking/median": pytest.approx((20 + 60) / 2),
        "training/turn_tokens/thinking/first_turn/mean": pytest.approx((80 + 10) / 2),
        "training/turn_tokens/thinking/later_turns/mean": pytest.approx((20 + 60) / 2),
        "training/turn_tokens/thinking/unclosed_frac": pytest.approx(1 / 4),
        "training/assistant_turns/mean": pytest.approx((3 + 1) / 2),
    }
    # a batch of one-turn episodes has no later turn
    one_turn_metrics = PearColocateTrainer.turn_token_metrics(turn_tokens[1:])
    assert "training/turn_tokens/thinking/later_turns/mean" not in one_turn_metrics


def test_a_step_logs_the_episodes_that_ended_since_the_last_its_batch_s_generation_and_the_run_s_nodes(
    trainer, tq_init, partition_id, monkeypatch
):
    trainer.config.trainer.nnodes = NODES
    trainer.config.actor_rollout_ref = {"rollout": {"n": 2}}
    # the launch's own progress tracker, as the runner claims it, which fit begins
    monkeypatch.setattr(ProgressTracker, "begin_launch", REAL_BEGIN_LAUNCH)
    trainer.progress_tracker = ProgressTracker.claim(RUN_DIR, 2, ENV_CLASSES)
    # a resumed launch: a group restored from the checkpoint had stored one successful session, and runs the other
    prior_outcomes = {"restored": [True]}
    # the episodes that end during each step, as the agent loops report them: in the first a group of mixed outcomes
    # and the first of a group the second step completes, which its loop ended (loop_stop), in the second the restored
    # group's last, in the fourth a group won; none in the third and the fifth
    episodes = {
        1: [("mixed", True, "env"), ("mixed", False, "parse"), ("split", False, "loop")],
        2: [("split", True, "env"), ("restored", True, "env")],
        4: [("won", True, "env"), ("won", True, "env")],
    }
    # each with two turns, the first grounded, and one action: 5 cm (3, 4) with a turn; the "won" group's second
    # turns closed at the cap of their thinking
    moved = move(
        {"arm": {"x": 3.0, "y": 4.0, "z": 0.0, "roll": 0.1, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}},
        12,
        "reached",
    )
    records = {
        step_n: [
            {
                "uid": uid,
                "success": success,
                "task": "task_1",
                "num_chunks": 2,
                "end_reason": end_reason,
                "turn_coords": [3, 0],
                "moves": [moved],
                "capped_turns": int(uid == "won"),
                # the "split" group's failure loops in its second turn
                "loop_turns": int(uid == "split" and not success),
                "loop_tokens": 2000 * int(uid == "split" and not success),
                "top_word_densities": [],
                "env_class": "LiberoEnv",
                "frames": "saved",
            }
            for uid, success, end_reason in step_episodes
        ]
        for step_n, step_episodes in episodes.items()
    }
    # the batch every step trains on: a group's two trajectories, one the checkpoint's transfer queue held from an agent
    # loop that did not count the turns' tokens, and verl's padding row, a copy of a trajectory
    turn_tokens = [
        {"generated": [120, 60], "thinking": [100, 60]},  # its second turn never closed its thinking
        {"generated": [90], "thinking": [70]},  # a parse failure: its one turn had no usable action
    ]
    group, restored, padding = uuid.uuid4().hex, uuid.uuid4().hex, f"pad{uuid.uuid4().hex}"
    stored = {
        f"{group}_0_0": {"turn_tokens": turn_tokens[0]},
        f"{group}_1_0": {"turn_tokens": turn_tokens[1]},
        f"{restored}_0_0": {"episode": {}},
        f"{padding}_0_0": {"turn_tokens": turn_tokens[0]},
    }
    for key, extra_fields in stored.items():
        fields = {"input_ids": torch.tensor([1, 2, 3]), "extra_fields": extra_fields}
        tq.kv_put(key=key, partition_id=partition_id, fields=fields, tag={"is_prompt": False, "seq_len": 3})
    batch = KVBatchMeta(partition_id=partition_id, keys=list(stored), tags=[{}, {}, {}, {"is_padding": True}])
    trainer._restored_keys = {f"{restored}_0_0"}  # as _load_checkpoint found them

    def restore() -> None:  # verl's fit restores the in-flight groups after the launch's tracker began
        ProgressTracker.restore_groups(trainer.progress_tracker, prior_outcomes)

    def step(metrics: dict, timing_raw: dict) -> KVBatchMeta:
        tracker = ProgressTracker.lookup(RUN_DIR)  # the agent loops' way to it
        ray.get([tracker.report.remote(record) for record in records.get(trainer.global_steps, [])])
        trainer.on_sample_end()
        return batch

    def verl_metrics(self, batch, metrics, timing_raw, global_steps, epoch) -> None:
        metrics["training/global_step"] = global_steps

    trainer._reissue_inflight_prompts, trainer.step = restore, step
    del trainer._compute_metrics  # PEAR's own, on verl's
    monkeypatch.setattr(trainer_base.PPOTrainer, "_compute_metrics", verl_metrics)
    try:
        trainer.on_init_end()
        trainer.fit(agent_loop_manager=None)
    finally:
        ray.kill(trainer.progress_tracker)
        tq.kv_clear(keys=list(stored), partition_id=partition_id)

    logged = {data["training/global_step"]: data for data in trainer.logger.logged if "training/global_step" in data}
    assert sorted(logged) == list(range(1, STEPS + 1))
    rollout = {key: value for key, value in logged[2].items() if key.startswith("rollout/")}
    by_env = {key: rollout.pop(key) for key in list(rollout) if "/by_env/" in key}
    assert rollout == {
        "rollout/episodes_done": 2,  # the restored group's stored session ended in the earlier launch
        "rollout/success": 2,
        "rollout/success_rate": 1.0,
        "rollout/judged_groups": 2,  # the restored group from both of its sessions
        "rollout/kept_groups": 1,
        "rollout/all_fail_groups": 0,
        "rollout/all_pass_groups": 1,
        "rollout/end_reason/env": 2,
        "rollout/end_reason/parse": 0,
        "rollout/end_reason/budget": 0,
        "rollout/end_reason/loop": 0,
        "rollout/end_reason/noop": 0,
        "rollout/frames_write_failures": 0,  # every frames file written
        "rollout/invalid_starts": 0,  # every start played
        # both successes: no failure's keys
        "rollout/grounding/coord_turn_frac": 0.5,
        "rollout/grounding/coords_per_turn": 1.5,
        "rollout/grounding/coord_turn_frac/first_turn": 1.0,
        "rollout/grounding/coord_turn_frac/later_turns": 0.0,
        "rollout/grounding/success/coord_turn_frac": 0.5,
        "rollout/move/translation_cm/mean": 5.0,
        "rollout/move/translation_cm/median": 5.0,
        "rollout/move/translation_cm/p90": 5.0,
        "rollout/move/translation_cm/share_lt1": 0.0,
        "rollout/move/translation_cm/share_1to2": 0.0,
        "rollout/move/translation_cm/share_2to5": 0.0,
        "rollout/move/translation_cm/share_5to10": 1.0,
        "rollout/move/translation_cm/share_ge10": 0.0,
        "rollout/move/rotate_frac": 1.0,
        "rollout/move/gripper_frac": 0.0,
        "rollout/move/noop_frac": 0.0,
        "rollout/move/native_steps/mean": 12.0,
        # every outcome of LIBERO's controller
        "rollout/move/outcome/reached": 1.0,
        "rollout/move/outcome/stopped": 0.0,
        "rollout/move/outcome/done": 0.0,
        "rollout/move/outcome/budget": 0.0,
        "rollout/move/outcome/timeout": 0.0,
        "rollout/move/success/translation_cm/mean": 5.0,
    }
    # a run of one env class: its own are the same, with their counts
    assert by_env == {
        **{
            key.replace("rollout/grounding/", "rollout/grounding/by_env/LiberoEnv/"): value
            for key, value in rollout.items()
            if key.startswith("rollout/grounding/")
        },
        **{
            key.replace("rollout/move/", "rollout/move/by_env/LiberoEnv/"): value
            for key, value in rollout.items()
            if key.startswith("rollout/move/")
        },
        "rollout/grounding/by_env/LiberoEnv/turns": 4,
        "rollout/move/by_env/LiberoEnv/actions": 2,
        # no turn of the step's episodes closed at the cap of its thinking
        "rollout/think_cap/by_env/LiberoEnv/capped_episodes": 0,
        "rollout/think_cap/by_env/LiberoEnv/capped_turn_frac": 0.0,
        # no loop: the looping episode ended in the first step
        "rollout/repetition/by_env/LiberoEnv/loop_episodes": 0,
        "rollout/repetition/by_env/LiberoEnv/loop_turns": 0,
        "rollout/repetition/by_env/LiberoEnv/loop_tokens": 0,
    }
    # every end reason counted, the first loop's end among them
    assert {key: value for key, value in logged[1].items() if key.startswith("rollout/end_reason/")} == {
        "rollout/end_reason/env": 1,
        "rollout/end_reason/parse": 1,
        "rollout/end_reason/budget": 0,
        "rollout/end_reason/loop": 1,
        "rollout/end_reason/noop": 0,
    }
    assert {key: value for key, value in logged[1].items() if key.startswith("rollout/repetition/")} == {
        "rollout/repetition/by_env/LiberoEnv/loop_episodes": 1,
        "rollout/repetition/by_env/LiberoEnv/loop_turns": 1,
        "rollout/repetition/by_env/LiberoEnv/loop_tokens": 2000,
    }
    # every step's are window_stats of the launch's episodes since the step before, each counted once
    launch = []
    for step_n, data in logged.items():
        window_start = len(launch)
        launch += records.get(step_n, [])
        stats = window_stats(launch, window_start, 2, prior_outcomes, ENV_CLASSES)
        assert (
            data["rollout/episodes_done"],
            data["rollout/success"],
            data["rollout/judged_groups"],
            data["rollout/kept_groups"],
            data["rollout/all_fail_groups"],
            data["rollout/all_pass_groups"],
            data["rollout/frames_write_failures"],
            data["rollout/invalid_starts"],
        ) == (
            stats["finished"],
            stats["success"],
            stats["judged"],
            stats["accept_groups"],
            stats["zero"],
            stats["one"],
            stats["frames_write_failures"],
            stats["invalid_starts"],
        )
        assert ("rollout/success_rate" in data) == (stats["finished"] > 0)
        behavior = {
            key: value
            for key, value in data.items()
            if key.startswith(("rollout/grounding/", "rollout/move/", "rollout/think_cap/", "rollout/repetition/"))
        }
        assert behavior == stats["behavior"]  # none in a step where no episode ended
        assert not any(key.startswith("progress/") for key in data)
        # over the group's two trajectories alone
        generation = {key: value for key, value in data.items() if key.startswith(GENERATION_METRICS)}
        assert generation == PearColocateTrainer.turn_token_metrics(turn_tokens)
        assert data["training/nnodes"] == NODES
    assert sum(data["rollout/episodes_done"] for data in logged.values()) == len(launch)
    assert sum(data["rollout/judged_groups"] for data in logged.values()) == 4  # each group once


def test_a_trajectory_without_turn_tokens_that_no_checkpoint_restored_fails_the_step(
    trainer, tq_init, partition_id, monkeypatch
):
    # the agent loops of a launch count every turn's tokens: a trajectory of this launch without them is a fault
    monkeypatch.setattr(trainer_base.PPOTrainer, "_compute_metrics", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        ProgressTracker, "close_step", staticmethod(lambda tracker, step: RolloutWindows(2, ENV_CLASSES).stats())
    )
    key = f"{uuid.uuid4().hex}_0_0"
    tq.kv_put(
        key=key,
        partition_id=partition_id,
        fields={"input_ids": torch.tensor([1, 2, 3]), "extra_fields": {"episode": {}}},
        tag={"is_prompt": False, "seq_len": 3},
    )
    trainer._restored_keys, trainer.progress_tracker = set(), "the launch's progress tracker"
    del trainer._compute_metrics
    trainer.config.actor_rollout_ref = {"rollout": {"n": 2}}
    try:
        with pytest.raises(ValueError, match="carry no turn_tokens and were not restored from the checkpoint"):
            trainer._compute_metrics(
                KVBatchMeta(partition_id=partition_id, keys=[key], tags=[{}]), {}, {}, global_steps=1, epoch=0
            )
    finally:
        tq.kv_clear(keys=[key], partition_id=partition_id)


def test_a_launch_s_progress_tracker_is_its_own_and_one_per_run(tq_init, tmp_path):
    run, other_run = tmp_path / "run", tmp_path / "other_run"
    tracker = ProgressTracker.claim(str(run), 2, ENV_CLASSES)
    try:
        ProgressTracker.begin_launch(tracker, 3)
        # the agent loops and the panel find it by the run's directory, however it is written
        assert ProgressTracker.call(ProgressTracker.lookup(f"{tmp_path}/./run"), "stats")["step"] == 3
        # an evaluation in another run directory has none of it
        assert ProgressTracker.lookup(str(other_run)) is None
        # a second launch of the run while the first lives: no silent sharing of its tracker
        with pytest.raises(ValueError, match="already taken"):
            ProgressTracker.claim(str(run), 2, ENV_CLASSES)
    finally:
        ray.kill(tracker)


def test_a_launch_whose_env_classes_share_a_name_ends_at_its_tracker_s_claim_before_any_actor(monkeypatch, tmp_path):
    def no_actor(*args, **kwargs):
        raise AssertionError("the claim created the tracker's actor")

    monkeypatch.setattr(progress_tracker.ray, "remote", no_actor)
    other_libero = EnvClassSpec("LiberoEnv", True, ("reached",))  # another module's class of the same name

    with pytest.raises(ValueError, match="share names"):
        ProgressTracker.claim(str(tmp_path / "run"), 2, [*ENV_CLASSES, other_libero])


def test_the_first_fault_an_agent_loop_reports_is_raised_by_the_launch_s_tracker(tq_init, tmp_path):
    tracker = ProgressTracker.claim(str(tmp_path), 2, ENV_CLASSES)
    try:
        ProgressTracker.raise_on_fault(tracker)  # none yet
        ProgressTracker.report_fault(str(tmp_path), "the first")
        ProgressTracker.report_fault(str(tmp_path), "the second")

        with pytest.raises(RuntimeError, match="the rollout reported a fault that ends the run: the first"):
            ProgressTracker.raise_on_fault(tracker)
    finally:
        ray.kill(tracker)


def test_a_call_to_a_tracker_that_does_not_answer_fails_instead_of_waiting(tq_init, monkeypatch):
    monkeypatch.setattr(ProgressTracker, "CALL_TIMEOUT_S", 0.5)
    never = ray.remote(lambda: time.sleep(60)).remote()  # an answer that does not come in time
    hung = types.SimpleNamespace(close=types.SimpleNamespace(remote=lambda *args: never))

    with pytest.raises(ray.exceptions.GetTimeoutError):
        ProgressTracker.close_step(hung, 1)
    ray.cancel(never, force=True)
