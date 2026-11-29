# The length bonus of a group's successes (length_bonus, PearTrainerMixin._shape_scores): its rewards, its edge cases
# and its metrics on a batch as _compute_advantage holds it, then the groups the DAPO filter keeps and the advantages
# they train on, the replay buffer and _compute_advantage on a transfer queue of their own.
import random
import uuid

import numpy as np
import pytest
import torch
import transfer_queue as tq
from omegaconf import OmegaConf

from pear.trainer.replay_buffer import PearReplayBuffer
from pear.trainer.trainer import PearColocateTrainer, PearTrainer
from verl.protocol import DataProto
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils import tensordict_utils as tu

N = 4  # rollout.n
OBSERVATION_TOKENS = 5  # of every trajectory, after its first answer: response tokens the model did not generate
METRIC_KEYS = [f"rollout/length_bonus/{name}" for name in ("mean", "min", "max", "groups")]


class _PlainTrainer(PearColocateTrainer):
    """PEAR's trainer with verl's own hook: the scores as verl takes them."""

    _shape_scores = PPOTrainer._shape_scores


def _trainer(
    length_bonus: float,
    trainer_class: type[PearColocateTrainer] = PearColocateTrainer,
    length_bonus_floor: int = 0,
) -> PearColocateTrainer:
    """PEAR's trainer as _compute_advantage reads its config: GRPO with its std normalization, n sessions a group."""
    trainer = object.__new__(trainer_class)
    trainer.config = OmegaConf.create(
        {
            "length_bonus": length_bonus,
            "length_bonus_floor": length_bonus_floor,
            "repetition_penalty": 0.0,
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
    return trainer


def _trajectory(success: float, generated: int, observation: int = OBSERVATION_TOKENS) -> dict[str, torch.Tensor]:
    """A trajectory's response: a first answer, the observation's tokens, then the rest of its generated tokens; its
    reward on the last token, as the agent loop places it."""
    first = generated // 2
    response_mask = torch.cat(
        [
            torch.ones(first, dtype=torch.int64),
            torch.zeros(observation, dtype=torch.int64),
            torch.ones(generated - first, dtype=torch.int64),
        ]
    )
    rm_scores = torch.zeros(len(response_mask), dtype=torch.float32)
    rm_scores[-1] = success
    return {"response_mask": response_mask, "rm_scores": rm_scores}


def _batch(groups: dict[str, list[tuple]], shuffle: bool = False) -> tuple[DataProto, list[str]]:
    """The batch of groups of (success, generated tokens[, observation tokens]) sessions as _compute_advantage hands it
    to the hook: padded, with its rows' uids and keys."""
    rows = [
        (uid, session_id, *session) for uid, sessions in groups.items() for session_id, session in enumerate(sessions)
    ]
    if shuffle:  # the order _balance_batch leaves the rows in
        random.Random(0).shuffle(rows)
    trajectories = [_trajectory(*session) for _, _, *session in rows]
    width = max(len(trajectory["rm_scores"]) for trajectory in trajectories)
    data = DataProto.from_dict(
        {
            name: torch.stack([torch.nn.functional.pad(t[name], (0, width - len(t[name]))) for t in trajectories])
            for name in ("response_mask", "rm_scores")
        }
    )
    data.batch["token_level_scores"] = data.batch["rm_scores"]
    data.non_tensor_batch["uid"] = np.array([uid for uid, *_ in rows], dtype=object)
    return data, [f"{uid}_{session_id}_0" for uid, session_id, *_ in rows]


def _rewards(data: DataProto, keys: list[str]) -> dict[str, float]:
    """Each row's reward, by its key."""
    return dict(zip(keys, data.batch["token_level_scores"].sum(dim=-1).tolist(), strict=True))


def test_a_group_s_successes_get_rewards_from_1_plus_to_1_minus_half_the_bonus_the_shortest_highest():
    data, keys = _batch({"a": [(1.0, 100), (0.0, 50), (1.0, 300), (1.0, 200)]})
    metrics = {}

    _trainer(0.2)._shape_scores(data, keys, metrics)

    assert _rewards(data, keys) == pytest.approx({"a_0_0": 1.1, "a_1_0": 0.0, "a_2_0": 0.9, "a_3_0": 1.0})
    assert metrics == pytest.approx(
        {
            "rollout/length_bonus/mean": 0.0,
            "rollout/length_bonus/min": -0.1,
            "rollout/length_bonus/max": 0.1,
            "rollout/length_bonus/groups": 1,
        }
    )
    # on the token the reward was on, the rm_scores as they were
    assert torch.equal(data.batch["token_level_scores"] != 0, data.batch["rm_scores"] != 0)
    assert data.batch["rm_scores"].sum().item() == 3.0


def test_dead_zone_floor_leaves_concise_successes_at_1_and_only_penalizes_above_floor():
    # all successes below floor: pure dead zone, zero compression pressure
    data, keys = _batch({"a": [(1.0, 100), (1.0, 400), (0.0, 50), (0.0, 50)]})
    metrics = {}
    _trainer(0.2, length_bonus_floor=500)._shape_scores(data, keys, metrics)
    assert _rewards(data, keys) == pytest.approx({"a_0_0": 1.0, "a_1_0": 1.0, "a_2_0": 0.0, "a_3_0": 0.0})
    assert metrics["rollout/length_bonus/groups"] == 0

    # two concise successes below floor tie at 1.0; only the bloated one above floor is penalized down to 1 - λ
    data, keys = _batch({"a": [(1.0, 100), (1.0, 400), (1.0, 900), (0.0, 50)]})
    metrics = {}
    _trainer(0.2, length_bonus_floor=500)._shape_scores(data, keys, metrics)
    assert _rewards(data, keys) == pytest.approx({"a_0_0": 1.0, "a_1_0": 1.0, "a_2_0": 0.8, "a_3_0": 0.0})
    assert metrics == pytest.approx(
        {
            "rollout/length_bonus/mean": -0.2 / 3,
            "rollout/length_bonus/min": -0.2,
            "rollout/length_bonus/max": 0.0,
            "rollout/length_bonus/groups": 1,
        }
    )


def test_the_length_is_the_generated_tokens_without_the_observations():
    # two successes of the same generated tokens, one of them through a longer observation
    data, keys = _batch({"a": [(1.0, 100, 5), (1.0, 100, 500), (0.0, 10), (0.0, 10)]})
    metrics = {}

    _trainer(0.2)._shape_scores(data, keys, metrics)

    assert _rewards(data, keys) == {"a_0_0": 1.0, "a_1_0": 1.0, "a_2_0": 0.0, "a_3_0": 0.0}
    assert metrics["rollout/length_bonus/groups"] == 0


@pytest.mark.parametrize(
    "sessions",
    [
        [(0.0, 100), (0.0, 200), (0.0, 300), (0.0, 400)],  # no success
        [(1.0, 100), (0.0, 200), (0.0, 300), (0.0, 400)],  # one
        [(1.0, 250), (0.0, 200), (1.0, 250), (1.0, 250)],  # three of one length
    ],
    ids=["no_success", "one_success", "equal_lengths"],
)
def test_a_group_without_two_successes_of_different_lengths_keeps_its_successes_rewards(sessions):
    data, keys = _batch({"a": sessions})
    rm_scores = data.batch["rm_scores"].clone()
    metrics = {}

    _trainer(0.2)._shape_scores(data, keys, metrics)

    assert torch.equal(data.batch["token_level_scores"], rm_scores)
    assert metrics == dict.fromkeys(METRIC_KEYS, 0)


def test_each_group_is_shaped_by_its_own_successes_whatever_the_rows_order():
    groups = {
        "a": [(1.0, 100), (1.0, 300), (0.0, 10), (0.0, 10)],
        "b": [(1.0, 1000), (1.0, 2000), (1.0, 4000), (0.0, 10)],
        "c": [(1.0, 5000), (0.0, 10), (0.0, 10), (0.0, 10)],
        # verl's padding rows: a uid of their own, no reward and no response token
        "pad0": [(0.0, 0), (0.0, 0)],
    }
    in_order, in_order_keys = _batch(groups)
    shuffled, shuffled_keys = _batch(groups, shuffle=True)
    metrics, shuffled_metrics = {}, {}

    _trainer(0.4)._shape_scores(in_order, in_order_keys, metrics)
    _trainer(0.4)._shape_scores(shuffled, shuffled_keys, shuffled_metrics)

    rewards = _rewards(in_order, in_order_keys)
    assert rewards == pytest.approx(
        {
            **{"a_0_0": 1.2, "a_1_0": 0.8, "a_2_0": 0.0, "a_3_0": 0.0},
            **{"b_0_0": 1.2, "b_1_0": 1.2 - 0.4 / 3, "b_2_0": 0.8, "b_3_0": 0.0},
            **{"c_0_0": 1.0, "c_1_0": 0.0, "c_2_0": 0.0, "c_3_0": 0.0},
            **{"pad0_0_0": 0.0, "pad0_1_0": 0.0},
        }
    )
    assert _rewards(shuffled, shuffled_keys) == rewards
    assert metrics["rollout/length_bonus/groups"] == shuffled_metrics["rollout/length_bonus/groups"] == 2
    assert metrics["rollout/length_bonus/mean"] == pytest.approx(shuffled_metrics["rollout/length_bonus/mean"])
    assert metrics["rollout/length_bonus/mean"] == pytest.approx((0.2 - 0.2 + 0.2 + 0.2 - 0.4 / 3 - 0.2) / 5)


def test_off_the_scores_stay_the_rm_scores_themselves_and_no_metric_is_added():
    data, keys = _batch({"a": [(1.0, 100), (1.0, 300), (0.0, 10), (0.0, 10)]})
    rm_scores = data.batch["rm_scores"]
    metrics = {}

    _trainer(0.0)._shape_scores(data, keys, metrics)

    assert data.batch["token_level_scores"] is rm_scores
    assert metrics == {}


def test_a_reward_other_than_0_or_1_or_a_session_of_two_trajectories_is_refused():
    data, keys = _batch({"a": [(1.0, 100), (0.5, 300), (0.0, 10), (0.0, 10)]})
    with pytest.raises(ValueError, match="rewards of 0 or 1"):
        _trainer(0.2)._shape_scores(data, keys, {})

    data, keys = _batch({"a": [(1.0, 100), (1.0, 300), (0.0, 10), (0.0, 10)]})
    keys[1] = "a_0_1"  # a second output of session 0
    with pytest.raises(ValueError, match="one trajectory per session"):
        _trainer(0.2)._shape_scores(data, keys, {})


@pytest.mark.parametrize(
    "length_bonus, filter_groups, refusal",
    [
        (0.6, True, r"length_bonus=0.6: from 0 \(off\) to 0.5"),
        (-0.1, True, r"length_bonus=-0.1: from 0 \(off\) to 0.5"),
        (0.2, False, "length_bonus=0.2 requires algorithm.filter_groups.enable=true"),
    ],
)
def test_a_trainer_refuses_a_bonus_out_of_range_or_without_the_group_filter(length_bonus, filter_groups, refusal):
    config = OmegaConf.create(
        {
            "trainer": {"v1": {"trainer_mode": "separate_async"}},
            "length_bonus": length_bonus,
            "algorithm": {"filter_groups": {"enable": filter_groups}},
        }
    )

    with pytest.raises(ValueError, match=refusal):
        PearTrainer(config)


# ---- the DAPO filter and the advantages, on a transfer queue ----


def _put_sessions(partition_id: str, uid: str, sessions: list[tuple[float, int]], session_ids: range) -> None:
    """The trajectories of a group's sessions, as the agent loop puts them."""
    for session_id in session_ids:
        success, generated = sessions[session_id]
        fields = {"uid": uid, **_trajectory(success, generated)}
        tag = {"status": "success", "global_steps": 1, "seq_len": generated, "min_global_steps": 1}
        tq.kv_batch_put(
            keys=[f"{uid}_{session_id}_0"],
            partition_id=partition_id,
            fields=tu.list_of_dict_to_tensordict([fields]),
            tags=[tag],
        )


def _finish(partition_id: str, uid: str) -> None:
    tq.kv_put(key=uid, partition_id=partition_id, tag={"is_prompt": True, "status": "finished", "global_steps": 1})


# a step's groups: the filter evicts the all-success one (of different lengths: shaped it would have reward variance)
# and the all-failure one; "restored" stored its first two sessions before a checkpoint, the resumed run the others
GROUPS = {
    "solved": [(1.0, 100), (1.0, 900), (1.0, 400), (1.0, 2000)],
    "unsolved": [(0.0, 100), (0.0, 900), (0.0, 400), (0.0, 2000)],
    "mixed": [(1.0, 100), (1.0, 900), (1.0, 400), (0.0, 2000)],
    "single": [(1.0, 100), (0.0, 900), (0.0, 400), (0.0, 2000)],
    "restored": [(1.0, 3000), (0.0, 50), (1.0, 600), (0.0, 700)],
}
KEPT = ("mixed", "single", "restored")


def _sample(partition_id: str) -> tuple[list[str], dict, dict[str, str]]:
    """The step's batch the replay buffer samples from GROUPS, under the production's filter (the canonical reward,
    rm_scores), with its metrics and the uid of each group's name."""
    uids = {name: uuid.uuid4().hex for name in GROUPS}
    for name, sessions in GROUPS.items():
        if name == "restored":
            _put_sessions(partition_id, uids[name], sessions, range(2))  # before the checkpoint
        _put_sessions(partition_id, uids[name], sessions, range(2, N) if name == "restored" else range(N))
        _finish(partition_id, uids[name])

    replay_buffer = PearReplayBuffer(
        trainer_mode="colocate_async",
        trainer_config={},
        max_off_policy_threshold=5,
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        poll_interval=0.05,
        refill_fn=lambda num_prompts: num_prompts,  # replacements that never come: the batch is the kept groups
        filter_groups_metric="reward",
        rollout_n=N,
        max_inflight_sessions=None,
        max_inflight_sessions_by_tool=None,
        raise_run_fault=lambda: None,
        loop_penalty=False,
    )
    batch, metrics = replay_buffer.sample(global_steps=1, partition_id=partition_id, batch_size=len(KEPT))
    return batch, metrics, uids


@pytest.fixture
def partitions():
    """Two partitions of the transfer queue, a test's own, cleared after it."""
    names = [f"test-{uuid.uuid4().hex}" for _ in range(2)]
    yield names
    for name in names:
        keys = list(tq.kv_list(partition_id=name).get(name, {}))
        if keys:
            tq.kv_clear(keys=keys, partition_id=name)


def _advantages(trainer: PPOTrainer, batch) -> tuple[dict[str, torch.Tensor], dict]:
    """Each trajectory's advantages _compute_advantage stores, by its key, and the metrics it adds."""
    metrics = {}
    trainer._compute_advantage(batch, metrics=metrics)
    advantages = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["advantages"])
    return dict(zip(batch.keys, advantages["advantages"].unbind(), strict=True)), metrics


def test_the_filter_keeps_the_same_groups_with_the_bonus_and_its_advantages_favor_the_shorter_successes(
    tq_init, partitions
):
    off_partition, on_partition = partitions
    off_batch, off_metrics, off_uids = _sample(off_partition)
    on_batch, on_metrics, on_uids = _sample(on_partition)

    # the same groups kept and evicted, judged by success alone: the all-success group is gone with the bonus on too
    for batch, uids in ((off_batch, off_uids), (on_batch, on_uids)):
        assert {key.split("_")[0] for key in batch.keys} == {uids[name] for name in KEPT}
        assert len(batch.keys) == len(KEPT) * N  # the restored group whole
    assert on_metrics == off_metrics
    prefix = "validation"  # the replay buffer's prefix of a partition other than "train"
    assert on_metrics[f"{prefix}/filter_groups/evicted_samples"] == 2
    assert on_metrics[f"{prefix}/filter_groups/avg@n"] == pytest.approx(np.mean([1, 0, 0.75, 0.25, 0.5]))

    off_advantages, off_advantage_metrics = _advantages(_trainer(0.0), off_batch)
    on_advantages, on_advantage_metrics = _advantages(_trainer(0.2), on_batch)

    # off: verl's advantages to the bit (its trainer's own hook does nothing), no metric
    plain_advantages, _ = _advantages(_trainer(0.0, _PlainTrainer), off_batch)
    assert off_advantage_metrics == {}
    assert all(torch.equal(off_advantages[key], plain_advantages[key]) for key in off_batch.keys)

    # on: within a group, the shorter success the higher advantage; a group of one success as off
    def first_advantages(advantages: dict, uids: dict, name: str) -> list[float]:
        return [advantages[f"{uids[name]}_{session_id}_0"][0].item() for session_id in range(N)]

    mixed = first_advantages(on_advantages, on_uids, "mixed")
    assert mixed[0] > mixed[2] > mixed[1] > 0 > mixed[3]
    restored = first_advantages(on_advantages, on_uids, "restored")
    assert restored[2] > restored[0] > 0 > restored[1] == restored[3]
    assert first_advantages(on_advantages, on_uids, "single") == first_advantages(off_advantages, off_uids, "single")
    # mixed's successes of 100, 900 and 400 tokens: 0.1, -0.1, 0.025; restored's of 3000 and 600: -0.1, 0.1
    assert on_advantage_metrics == pytest.approx(
        {
            "rollout/length_bonus/mean": 0.025 / 5,
            "rollout/length_bonus/min": -0.1,
            "rollout/length_bonus/max": 0.1,
            "rollout/length_bonus/groups": 2,
        }
    )

    # what the filter, the success metrics and a validation read stays the success
    stored = tq.kv_batch_get(keys=on_batch.keys, partition_id=on_partition, select_fields=["rm_scores"])
    assert sorted(row.sum().item() for row in stored["rm_scores"].unbind()) == [0.0] * 6 + [1.0] * 6
