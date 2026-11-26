# The repetition penalty (repetition_penalty: a; PearReplayBuffer.loop_penalty, PearTrainerMixin._penalize_loops): a
# looping episode fails for the training (its reward 0, which the DAPO filter judges its group by, its success the
# env's for the pass rates and the task sampler), the generated tokens of [onset - W, onset + W) around its first loop's
# onset get the advantage -a over GRPO's, every token after that window leaves the loss (the loop's rest, its exit, the
# later turns and their loops) and those before it keep GRPO's, and a looping trajectory of a group the DAPO filter
# evicts enters the next batch alone, trained on its first loop's window alone; the replay buffer and
# _compute_advantage on a transfer queue of their own
import uuid

import numpy as np
import pytest
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta

from pear.agent_loop.repetition import LOOP_ONSET_WINDOW as W
from pear.trainer.replay_buffer import PearReplayBuffer
from pear.trainer.trainer import PearColocateTrainer, PearTrainer
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils import tensordict_utils as tu

N = 4  # rollout.n
PENALTY = 1.0
# the response's positions of the observations in every trajectory that long, no generated token: the first after the
# first turn, the second after the second turn of the trajectories of more tokens than it
OBSERVATIONS = ((100, 120), (1500, 1520))
OBSERVATION_TOKENS = 20  # the tokens of each
# a step's groups, oldest first, of sessions (success, response tokens, loop spans):
#   looping           mixed, with a failure whose loop of [200, 1400) it leaves to end its turn, then loops again in
#                     its next turn ([1800, 2400)), which it leaves to go on to 2600 tokens
#   looping_success   all successes, one of which loops: mixed for the training (1, 1, 0, 1), the filter keeps it
#   unsolved          all failures (the filter evicts it), one with a loop whose window holds the first observation's
#                     positions and a second loop in its next turn
#   looping_solver    its one success loops: all failures for the training (the filter evicts it), mixed by success
#   mixed_*           mixed without loops
GROUPS = {
    "looping": [(1.0, 300, []), (0.0, 2600, [[200, 1400], [1800, 2400]]), (1.0, 300, []), (0.0, 300, [])],
    "looping_success": [(1.0, 300, []), (1.0, 500, []), (1.0, 1500, [[300, 1500]]), (1.0, 400, [])],
    "unsolved": [(0.0, 300, []), (0.0, 2600, [[150, 1450], [1600, 2400]]), (0.0, 300, []), (0.0, 300, [])],
    "looping_solver": [(1.0, 1300, [[400, 1250]]), (0.0, 300, []), (0.0, 300, []), (0.0, 300, [])],
    "mixed_a": [(1.0, 300, []), (0.0, 300, []), (0.0, 300, []), (0.0, 300, [])],
    "mixed_b": [(1.0, 400, []), (1.0, 300, []), (0.0, 300, []), (0.0, 300, [])],
}
STEPS = {name: step for step, name in enumerate(GROUPS, start=1)}  # each group's dispatch step: the oldest first
# the batch's groups: a quarter of them (one) the room of the loop-only trajectories, which take it; the three oldest
# kept groups fill the rest, the youngest waits
BATCH_GROUPS = 4
KEPT = ("looping", "looping_success", "mixed_a")
LOOP_ONLY = (("unsolved", 1), ("looping_solver", 0))


def _trainer(penalty: float, length_bonus: float = 0.0) -> PearColocateTrainer:
    """PEAR's trainer as _compute_advantage reads its config: GRPO with its std normalization, n sessions a group."""
    trainer = object.__new__(PearColocateTrainer)
    trainer.config = OmegaConf.create(
        {
            "length_bonus": length_bonus,
            "repetition_penalty": penalty,
            "algorithm": {
                "adv_estimator": "grpo",
                "gamma": 1.0,
                "lam": 1.0,
                "use_kl_in_reward": False,
                "rollout_correction": {"bypass_mode": True},
            },
            "actor_rollout_ref": {"rollout": {"n": N}},
        }
    )
    trainer._restored_keys = set()
    return trainer


def _response_mask(length: int) -> torch.Tensor:
    mask = torch.ones(length, dtype=torch.int64)
    for start, end in OBSERVATIONS:
        mask[start:end] = 0
    return mask


def _put(partition_id: str, key: str, success: float, length: int, extra_fields: dict) -> None:
    """A trajectory as the agent loop puts it: its response's mask (its loss mask the same), its reward (the success) on
    its last token and its extra fields with the success."""
    response_mask = _response_mask(length)
    rm_scores = torch.zeros(length, dtype=torch.float32)
    rm_scores[-1] = success
    fields = {
        "uid": key.split("_")[0],
        "response_mask": response_mask,
        "loss_mask": response_mask.clone(),
        "rm_scores": rm_scores,
        "extra_fields": {"reward_extra_info": {"success": success, "done": success}, **extra_fields},
    }
    tag = {"status": "success", "global_steps": 1, "seq_len": length, "min_global_steps": 1}
    tq.kv_batch_put(keys=[key], partition_id=partition_id, fields=tu.list_of_dict_to_tensordict([fields]), tags=[tag])


def _sample(partition_id: str, loop_penalty: bool, batch_groups: int = BATCH_GROUPS):
    """The step's batch the replay buffer samples from GROUPS under the production's filter, with its metrics, the uid
    of each group's name and the outcomes it handed the task sampler, by task (each group its name's task)."""
    uids = {name: uuid.uuid4().hex for name in GROUPS}
    for name, sessions in GROUPS.items():
        for session_id, (success, length, loop_spans) in enumerate(sessions):
            _put(partition_id, f"{uids[name]}_{session_id}_0", success, length, {"loop_spans": loop_spans})
        tag = {"is_prompt": True, "status": "finished", "global_steps": STEPS[name], "task": name}
        tq.kv_put(key=uids[name], partition_id=partition_id, tag=tag)

    replay_buffer = PearReplayBuffer(
        trainer_mode="colocate_async",
        trainer_config={},
        max_off_policy_threshold=len(GROUPS) + 1,
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        poll_interval=0.05,
        refill_fn=lambda num_prompts: num_prompts,  # replacements that never come
        filter_groups_metric="reward",
        rollout_n=N,
        max_inflight_sessions=None,
        max_inflight_sessions_by_tool=None,
        raise_run_fault=lambda: None,
        loop_penalty=loop_penalty,
    )
    recorded = {}
    replay_buffer.record_group = lambda task, values: recorded.update({task: list(values)})
    batch, metrics = replay_buffer.sample(global_steps=len(GROUPS), partition_id=partition_id, batch_size=batch_groups)
    return batch, metrics, uids, recorded


def _fields(batch, names: list[str]) -> dict[str, dict[str, torch.Tensor]]:
    """Each trajectory's fields ``names`` in the transfer queue, by its key."""
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=names)
    columns = [data[name].unbind() for name in names]
    return {key: dict(zip(names, row, strict=True)) for key, *row in zip(batch.keys, *columns, strict=True)}


def _grpo(rewards: list[float]) -> list[float]:
    """GRPO's advantage of each session of a group of ``rewards``: their difference to the mean over the std."""
    rewards = torch.tensor(rewards)
    return ((rewards - rewards.mean()) / (rewards.std() + 1e-6)).tolist()


def _positions(length: int, *ranges: tuple[int, int]) -> torch.Tensor:
    """The generated positions of ``ranges`` in a response of ``length`` tokens, as a mask."""
    mask = torch.zeros(length, dtype=torch.bool)
    for start, end in ranges:
        mask[start:end] = True
    return mask & _response_mask(length).bool()


@pytest.fixture
def partitions():
    """Two partitions of the transfer queue, a test's own, cleared after it."""
    names = [f"test-{uuid.uuid4().hex}" for _ in range(2)]
    yield names
    for name in names:
        keys = list(tq.kv_list(partition_id=name).get(name, {}))
        if keys:
            tq.kv_clear(keys=keys, partition_id=name)


def test_a_looping_success_fails_for_the_filter_and_grpo_and_stays_a_success_for_the_pass_rates(tq_init, partitions):
    batch, metrics, uids, recorded = _sample(partitions[0], loop_penalty=True)
    prefix = "validation"  # the replay buffer's prefix of a partition other than "train"

    # the filter judged by the rewards with the loops failed: the group of successes one of which loops is kept, the
    # one whose one success loops is evicted with the unsolved one, their looping trajectories kept for the batch
    assert {key.split("_")[0] for key in batch.keys[: len(KEPT) * N]} == {uids[name] for name in KEPT}
    assert set(batch.keys[len(KEPT) * N :]) == {f"{uids[name]}_{session_id}_0" for name, session_id in LOOP_ONLY}
    assert [bool(tag.get(PearReplayBuffer.LOOP_ONLY_TAG)) for tag in batch.tags] == [False] * len(KEPT) * N + [True] * 2
    assert metrics[f"{prefix}/filter_groups/evicted_samples"] == 2
    # the rewards: a looping success's 0 in the transfer queue, its success the env's
    rewards = {key: row["rm_scores"].sum().item() for key, row in _fields(batch, ["rm_scores"]).items()}
    assert rewards[f"{uids['looping_success']}_2_0"] == 0.0 and rewards[f"{uids['looping_solver']}_0_0"] == 0.0
    assert [rewards[f"{uids['looping_success']}_{session_id}_0"] for session_id in (0, 1, 3)] == [1.0] * 3
    extra = tq.kv_batch_get(keys=batch.keys, partition_id=partitions[0], select_fields=["extra_fields"])
    successes = dict(zip(batch.keys, extra.pop("extra_fields").tolist(), strict=True))
    assert successes[f"{uids['looping_success']}_2_0"]["reward_extra_info"]["success"] == 1.0
    # the pass rates and the task sampler by the successes: the group of successes all solved, the looping solver's
    # one success counted
    pass_rates = [np.mean([success for success, *_ in GROUPS[name]]) for name in GROUPS]
    assert metrics[f"{prefix}/filter_groups/avg@n"] == pytest.approx(np.mean(pass_rates))
    assert metrics[f"{prefix}/filter_groups/passrate/one"] == pytest.approx(1 / len(GROUPS))
    assert metrics[f"{prefix}/filter_groups/passrate/zero"] == pytest.approx(1 / len(GROUPS))
    assert recorded == {name: [success for success, *_ in sessions] for name, sessions in GROUPS.items()}
    # every judged looping trajectory failed, two of them successes
    assert metrics[f"{prefix}/repetition/zeroed_episodes"] == 4
    assert metrics[f"{prefix}/repetition/zeroed_successes"] == 2
    assert metrics[f"{prefix}/repetition/dropped_loop_only_rows"] == 0


def test_the_first_loop_s_window_gets_minus_a_all_after_it_leaves_the_loss_and_all_before_it_keeps_grpo_s(
    tq_init, partitions
):
    batch, _, uids, _ = _sample(partitions[0], loop_penalty=True)
    names = ["advantages", "response_mask", "loss_mask"]
    # GRPO's own, by the rewards the filter judged by (a looping success's 0)
    _trainer(0.0)._compute_advantage(batch, metrics={})
    grpo = _fields(batch, names)
    metrics = {}
    _trainer(PENALTY)._compute_advantage(batch, metrics=metrics)
    on = _fields(batch, names)

    # GRPO's advantages: the looping success's that of a failure among successes
    looping_success = [
        grpo[f"{uids['looping_success']}_{session_id}_0"]["advantages"][0].item() for session_id in range(N)
    ]
    assert looping_success == pytest.approx(_grpo([1.0, 1.0, 0.0, 1.0]), abs=1e-5) and looping_success[2] < 0

    # the looping failure: its first loop's window [200 - W, 200 + W) -a; every token after it out of the loss, the
    # loop's rest, its exit, the next turn and that turn's loop (its window too); the tokens before the window GRPO's
    # (a failure's, negative)
    row, grpo_row = on[f"{uids['looping']}_1_0"], grpo[f"{uids['looping']}_1_0"]
    before, window = _positions(2600, (0, 200 - W)), _positions(2600, (200 - W, 200 + W))
    cut = _positions(2600, (200 + W, 2600))
    assert window.sum() == 2 * W and cut.sum() == 2600 - 200 - W - OBSERVATION_TOKENS
    assert (row["advantages"][window] == -PENALTY).all()
    trained = before | window
    assert torch.equal(row["response_mask"], trained.long()) and torch.equal(row["loss_mask"], trained.long())
    assert (row["advantages"][~trained] == 0).all()
    assert torch.equal(row["advantages"][before], grpo_row["advantages"][before])
    assert (row["advantages"][before] < 0).all()
    # among the cut tokens: the first loop's exit, the next turn and its loop's onset window, which gets no -a
    loop_exit, next_turn, second_window = (1400, 1500), (1520, 1800), (1800 - W, 1800 + W)
    assert all(cut[slice(*span)].all() for span in (loop_exit, next_turn, second_window))
    # the looping success's loop to its end: its window -a, all after it out, its tokens before the window GRPO's,
    # negative
    row, grpo_row = on[f"{uids['looping_success']}_2_0"], grpo[f"{uids['looping_success']}_2_0"]
    before, window = _positions(1500, (0, 300 - W)), _positions(1500, (300 - W, 300 + W))
    assert (row["advantages"][window] == -PENALTY).all()
    assert torch.equal(row["response_mask"], (before | window).long())
    assert torch.equal(row["advantages"][before], grpo_row["advantages"][before])
    assert (row["advantages"][before] < 0).all()
    # every other session of the kept groups as GRPO left it
    for name in KEPT:
        for session_id in range(N):
            key = f"{uids[name]}_{session_id}_0"
            if key not in (f"{uids['looping']}_1_0", f"{uids['looping_success']}_2_0"):
                assert all(torch.equal(on[key][field], grpo[key][field]) for field in names)

    assert metrics == {
        "rollout/repetition/penalized_rows": 4,
        "rollout/repetition/loop_only_rows": 2,
        # the first loops' windows: the kept rows' whole, the unsolved one's without the first observation, the looping
        # solver's whole
        "rollout/repetition/window_tokens": 2 * W + 2 * W + (2 * W - OBSERVATION_TOKENS) + 2 * W,
        # every generated token after them, to the response's end: the second observation apart, which the rows of
        # 2600 tokens hold
        "rollout/repetition/cut_tokens": (2600 - 264 - OBSERVATION_TOKENS)
        + (1500 - 364)
        + (2600 - 214 - OBSERVATION_TOKENS)
        + (1300 - 464),
    }


def test_a_trajectory_its_loop_ended_trains_its_way_in_and_its_window_and_nothing_of_the_loop_after_it(
    tq_init, partitions
):
    # an episode that loop_stop ended: its response ends in its loop, a check's interval of tokens after its onset
    # (PearAgentLoop.LOOP_CHECK_TOKENS), its loop span to the response's end; GRPO gave it a failure's advantage
    partition_id = partitions[0]
    key, onset, length = f"{uuid.uuid4().hex}_0_0", 700, 700 + 1024
    _put(partition_id, key, 0.0, length, {"loop_spans": [[onset, length]]})
    advantages = torch.full((length,), -0.5) * _response_mask(length)
    tq.kv_batch_put(
        keys=[key], partition_id=partition_id, fields=tu.list_of_dict_to_tensordict([{"advantages": advantages}])
    )
    metrics = {}

    _trainer(PENALTY)._penalize_loops(KVBatchMeta(partition_id=partition_id, keys=[key], tags=[{}]), metrics)

    row = _fields(KVBatchMeta(partition_id=partition_id, keys=[key], tags=[{}]), ["advantages", "response_mask"])[key]
    before, window = _positions(length, (0, onset - W)), _positions(length, (onset - W, onset + W))
    assert torch.equal(row["response_mask"], (before | window).long())
    assert (row["advantages"][window] == -PENALTY).all() and (row["advantages"][before] == -0.5).all()
    assert not row["advantages"][onset + W :].any()
    # the second observation's positions (1500, 1520) are in the loop's cut, generated by none
    assert metrics == {
        "rollout/repetition/penalized_rows": 1,
        "rollout/repetition/loop_only_rows": 0,
        "rollout/repetition/window_tokens": 2 * W,
        "rollout/repetition/cut_tokens": length - onset - W - OBSERVATION_TOKENS,
    }


def test_an_evicted_group_s_looping_trajectory_trains_on_its_first_loop_s_window_alone(tq_init, partitions):
    batch, _, uids, _ = _sample(partitions[0], loop_penalty=True)
    _trainer(PENALTY)._compute_advantage(batch, metrics={})
    on = _fields(batch, ["advantages", "response_mask", "loss_mask"])

    # unsolved's first loop of [150, 1450): the window [150 - W, 150 + W) holds the first observation's positions, none
    # trained; its second loop's window none of the loss
    for (name, session_id), (onset, length) in zip(LOOP_ONLY, [(150, 2600), (400, 1300)], strict=True):
        row = on[f"{uids[name]}_{session_id}_0"]
        window = _positions(length, (onset - W, onset + W))
        assert torch.equal(row["response_mask"], window.long()) and torch.equal(row["loss_mask"], window.long())
        assert torch.equal(row["advantages"], -PENALTY * window.float())
    unsolved = on[f"{uids['unsolved']}_1_0"]
    assert unsolved["response_mask"].sum() == 2 * W - OBSERVATION_TOKENS
    assert not unsolved["response_mask"][1600 - W : 1600 + W].any() and not unsolved["advantages"][1600:].any()


def test_the_length_bonus_leaves_out_a_looping_success(tq_init, partitions):
    batch, _, _, _ = _sample(partitions[0], loop_penalty=True)
    metrics = {}

    _trainer(PENALTY, length_bonus=0.2)._compute_advantage(batch, metrics=metrics)

    # looping_success's successes of 300, 500 and 400 tokens, the looping one of 1500 a failure: 0.1, -0.1, 0; looping's
    # two of one length none
    assert {key: value for key, value in metrics.items() if key.startswith("rollout/length_bonus/")} == pytest.approx(
        {
            "rollout/length_bonus/mean": 0.0,
            "rollout/length_bonus/min": -0.1,
            "rollout/length_bonus/max": 0.1,
            "rollout/length_bonus/groups": 1,
        }
    )


def test_off_the_filter_judges_the_successes_and_the_trainer_keeps_grpo_s_advantages(tq_init, partitions):
    batch, metrics, uids, recorded = _sample(partitions[0], loop_penalty=False)

    # by the successes: the group of successes evicted, the looping solver's kept; no loop-only trajectory, no metric
    kept = ("looping", "looping_solver", "mixed_a", "mixed_b")
    assert {key.split("_")[0] for key in batch.keys} == {uids[name] for name in kept}
    assert not any(tag.get(PearReplayBuffer.LOOP_ONLY_TAG) for tag in batch.tags)
    assert not any("repetition" in key for key in metrics)
    assert recorded == {name: [success for success, *_ in sessions] for name, sessions in GROUPS.items()}
    rewards = {key: row["rm_scores"].sum().item() for key, row in _fields(batch, ["rm_scores"]).items()}
    assert rewards[f"{uids['looping_solver']}_0_0"] == 1.0

    advantage_metrics = {}
    _trainer(0.0)._compute_advantage(batch, metrics=advantage_metrics)
    assert advantage_metrics == {}
    masks = _fields(batch, ["response_mask"])
    assert all(torch.equal(row["response_mask"], _response_mask(len(row["response_mask"]))) for row in masks.values())


def test_off_the_trainer_reads_no_loop_span(monkeypatch):
    monkeypatch.setattr(PPOTrainer, "_compute_advantage", lambda self, batch, metrics: batch)  # GRPO's, stored
    trainer = _trainer(0.0)

    def penalize(batch, metrics):
        raise AssertionError("no penalty when off")

    trainer._penalize_loops = penalize
    metrics = {}

    assert trainer._compute_advantage("the batch", metrics) == "the batch"
    assert metrics == {}


def test_loop_only_trajectories_past_the_batch_s_room_are_dropped(tq_init, partitions):
    # at 3 groups a batch has no room for loop-only trajectories (a quarter of 3 groups is none)
    batch, metrics, uids, _ = _sample(partitions[0], loop_penalty=True, batch_groups=3)

    assert not any(tag.get(PearReplayBuffer.LOOP_ONLY_TAG) for tag in batch.tags)
    assert metrics["validation/repetition/dropped_loop_only_rows"] == 2
    remaining = tq.kv_list(partition_id=partitions[0])[partitions[0]]
    assert not any(key.startswith((uids["unsolved"], uids["looping_solver"])) for key in remaining)


def test_a_restored_trajectory_without_loop_spans_has_none_and_any_other_must_have_them(tq_init, partitions):
    partition_id = partitions[0]
    restored, fresh = f"{uuid.uuid4().hex}_0_0", f"{uuid.uuid4().hex}_0_0"
    for key in (restored, fresh):
        _put(partition_id, key, 1.0, 300, {"turn_tokens": {}})  # an agent loop that recorded no loop spans
    trainer = _trainer(PENALTY)
    trainer._restored_keys = {restored}

    metrics = {}
    trainer._penalize_loops(KVBatchMeta(partition_id=partition_id, keys=[restored], tags=[{}]), metrics)
    assert metrics["rollout/repetition/penalized_rows"] == 0
    with pytest.raises(KeyError, match="loop_spans"):
        trainer._penalize_loops(KVBatchMeta(partition_id=partition_id, keys=[fresh], tags=[{}]), {})


def test_the_replay_buffer_fails_no_restored_trajectory_without_loop_spans_and_needs_them_of_any_other(
    tq_init, partitions
):
    partition_id = partitions[0]
    uid = uuid.uuid4().hex
    keys = [f"{uid}_{session_id}_0" for session_id in range(N)]
    for key in keys:
        _put(partition_id, key, 1.0, 300, {"turn_tokens": {}})  # an agent loop that recorded no loop spans
    tq.kv_put(key=uid, partition_id=partition_id, tag={"is_prompt": True, "status": "finished", "global_steps": 1})
    replay_buffer = PearReplayBuffer(
        trainer_mode="colocate_async",
        trainer_config={},
        max_off_policy_threshold=2,
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        refill_fn=lambda num_prompts: num_prompts,
        filter_groups_metric="reward",
        rollout_n=N,
        max_inflight_sessions=None,
        max_inflight_sessions_by_tool=None,
        raise_run_fault=lambda: None,
        loop_penalty=True,
    )
    replay_buffer._sync_metadata_from_transfer_queue()

    replay_buffer.restored_keys = set(keys)
    replay_buffer._fail_loops(partition_id)
    assert replay_buffer._judged_successes[uid] == [1.0] * N and replay_buffer._zeroed_episode_n == 0
    replay_buffer.restored_keys = set(keys[1:])
    with pytest.raises(KeyError, match="loop_spans"):
        replay_buffer._fail_loops(partition_id)


@pytest.mark.parametrize(
    "filter_groups, refusal",
    [
        ({"enable": False, "metric": "reward"}, "repetition_penalty=1.0 requires algorithm.filter_groups.enable=true"),
        ({"enable": True, "metric": "acc"}, "with algorithm.filter_groups.metric=reward"),
    ],
)
def test_a_trainer_refuses_a_penalty_without_the_group_filter_on_the_reward(filter_groups, refusal):
    config = OmegaConf.create(
        {
            "trainer": {"v1": {"trainer_mode": "separate_async"}},
            "length_bonus": 0.0,
            "repetition_penalty": PENALTY,
            "task_sampling": {"enable": False},
            "algorithm": {"filter_groups": filter_groups},
        }
    )

    with pytest.raises(ValueError, match=refusal):
        PearTrainer(config)


def test_a_trainer_refuses_the_loop_stop_without_a_penalty():
    config = OmegaConf.create(
        {
            "trainer": {"v1": {"trainer_mode": "separate_async"}},
            "length_bonus": 0.0,
            "repetition_penalty": 0.0,
            "loop_stop": True,
            "task_sampling": {"enable": False},
            "algorithm": {"filter_groups": {"enable": True, "metric": "reward"}},
        }
    )

    with pytest.raises(ValueError, match="loop_stop=true requires repetition_penalty > 0"):
        PearTrainer(config)
