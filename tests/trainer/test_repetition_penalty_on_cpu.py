# The repetition penalty (repetition_penalty: a; PearTrainerMixin._penalize_loops, PearReplayBuffer.keep_loops): the
# tokens of a trajectory's loop spans get the advantage -a over GRPO's, and a looping trajectory of a group the DAPO
# filter evicts enters the next batch alone, trained on its loop spans alone; the replay buffer and _compute_advantage
# on a transfer queue of their own
import uuid

import pytest
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta

from pear.agent_loop.repetition import LOOP_PENALTY_TOKENS
from pear.trainer.replay_buffer import PearReplayBuffer
from pear.trainer.trainer import PearColocateTrainer
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils import tensordict_utils as tu

N = 4  # rollout.n
PENALTY = 1.0
# a step's groups, oldest first, of sessions (success, generated tokens, loop spans): "looping" is mixed with a failure
# whose loop of 1200 tokens it leaves to go on; "unsolved" fails whole (the DAPO filter evicts it) with a session whose
# loop of 1400 positions holds the observation's (as a capped turn's THINK_CLOSE); the others are mixed without loops
GROUPS = {
    "looping": [(1.0, 300, []), (0.0, 1500, [[200, 1400]]), (1.0, 300, []), (0.0, 300, [])],
    "unsolved": [(0.0, 300, []), (0.0, 1500, [[50, 1450]]), (0.0, 300, []), (0.0, 300, [])],
    "mixed_a": [(1.0, 300, []), (0.0, 300, []), (0.0, 300, []), (0.0, 300, [])],
    "mixed_b": [(1.0, 400, []), (1.0, 300, []), (0.0, 300, []), (0.0, 300, [])],
    "mixed_c": [(0.0, 500, []), (1.0, 300, []), (0.0, 300, []), (1.0, 300, [])],
}
STEPS = {name: step for step, name in enumerate(GROUPS, start=1)}  # each group's dispatch step: the oldest first
BATCH_GROUPS = 4  # the batch's groups: a quarter of them (one) the room of the loop-only trajectories
OBSERVATION = (100, 120)  # the response's positions of an observation in every trajectory: no generated token


def _trainer(penalty: float) -> PearColocateTrainer:
    """PEAR's trainer as _compute_advantage reads its config: GRPO with its std normalization, n sessions a group."""
    trainer = object.__new__(PearColocateTrainer)
    trainer.config = OmegaConf.create(
        {
            "length_bonus": 0.0,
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
    trainer.global_steps = len(GROUPS)  # the step that samples the batch (_sample)
    return trainer


def _response_mask(generated: int) -> torch.Tensor:
    mask = torch.ones(generated, dtype=torch.int64)
    mask[slice(*OBSERVATION)] = 0
    return mask


def _put(partition_id: str, key: str, success: float, generated: int, extra_fields: dict) -> None:
    """A trajectory as the agent loop puts it: its response's mask (its loss mask the same), its reward on its last
    token and its extra fields."""
    response_mask = _response_mask(generated)
    rm_scores = torch.zeros(generated, dtype=torch.float32)
    rm_scores[-1] = success
    fields = {
        "uid": key.split("_")[0],
        "response_mask": response_mask,
        "loss_mask": response_mask.clone(),
        "rm_scores": rm_scores,
        "extra_fields": extra_fields,
    }
    # the policy versions of its first and last token, as verl's agent loop tags a trajectory (agent_loop_tq)
    tag = {"status": "success", "global_steps": 1, "seq_len": generated, "min_global_steps": 1, "max_global_steps": 1}
    tq.kv_batch_put(keys=[key], partition_id=partition_id, fields=tu.list_of_dict_to_tensordict([fields]), tags=[tag])


def _sample(partition_id: str, keep_loops: bool, batch_groups: int = BATCH_GROUPS):
    """The step's batch the replay buffer samples from GROUPS under the production's filter, with its metrics and the
    uid of each group's name."""
    uids = {name: uuid.uuid4().hex for name in GROUPS}
    for name, sessions in GROUPS.items():
        for session_id, (success, generated, loop_spans) in enumerate(sessions):
            _put(partition_id, f"{uids[name]}_{session_id}_0", success, generated, {"loop_spans": loop_spans})
        tag = {"is_prompt": True, "status": "finished", "global_steps": STEPS[name]}
        tq.kv_put(key=uids[name], partition_id=partition_id, tag=tag)

    replay_buffer = PearReplayBuffer(
        trainer_mode="colocate_async",
        trainer_config={},
        max_off_policy_threshold=len(GROUPS),
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        poll_interval=0.05,
        refill_fn=lambda num_prompts: num_prompts,  # replacements that never come
        filter_groups_metric="reward",
        rollout_n=N,
        max_inflight_sessions=None,
        max_inflight_sessions_by_tool=None,
        raise_run_fault=lambda: None,
        keep_loops=keep_loops,
    )
    batch, metrics = replay_buffer.sample(global_steps=len(GROUPS), partition_id=partition_id, batch_size=batch_groups)
    return batch, metrics, uids


def _fields(batch, names: list[str]) -> dict[str, dict[str, torch.Tensor]]:
    """Each trajectory's fields ``names`` in the transfer queue, by its key."""
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=names)
    columns = [data[name].unbind() for name in names]
    return {key: dict(zip(names, row, strict=True)) for key, *row in zip(batch.keys, *columns, strict=True)}


@pytest.fixture
def partitions():
    """Two partitions of the transfer queue, a test's own, cleared after it."""
    names = [f"test-{uuid.uuid4().hex}" for _ in range(2)]
    yield names
    for name in names:
        keys = list(tq.kv_list(partition_id=name).get(name, {}))
        if keys:
            tq.kv_clear(keys=keys, partition_id=name)


def test_loop_spans_get_the_penalty_and_an_evicted_group_s_loop_trains_alone_on_its_span(tq_init, partitions):
    off_partition, on_partition = partitions
    off_batch, _, off_uids = _sample(off_partition, keep_loops=False)
    on_batch, on_metrics, on_uids = _sample(on_partition, keep_loops=True)

    # off: the filter's batch, the unsolved group gone whole
    assert {key.split("_")[0] for key in off_batch.keys} == {off_uids[name] for name in GROUPS if name != "unsolved"}
    # on: the unsolved group's looping session alone, tagged, in the room of one group, the youngest left for later
    loop_only_key = f"{on_uids['unsolved']}_1_0"
    assert on_batch.keys[-1] == loop_only_key
    assert [bool(tag.get(PearReplayBuffer.LOOP_ONLY_TAG)) for tag in on_batch.tags] == [False] * 3 * N + [True]
    assert {key.split("_")[0] for key in on_batch.keys[:-1]} == {
        on_uids[name] for name in ("looping", "mixed_a", "mixed_b")
    }
    remaining = tq.kv_list(partition_id=on_partition)[on_partition]
    assert on_uids["mixed_c"] in remaining  # its group waits for the next batch
    assert not any(key.startswith(on_uids["unsolved"]) and key != loop_only_key for key in remaining)
    assert on_metrics["validation/repetition/dropped_loop_only_rows"] == 0

    off_metrics, on_metrics = {}, {}
    _trainer(0.0)._compute_advantage(off_batch, metrics=off_metrics)
    _trainer(PENALTY)._compute_advantage(on_batch, metrics=on_metrics)
    names = ["advantages", "response_mask", "loss_mask"]
    off, on = _fields(off_batch, names), _fields(on_batch, names)

    # off: no metric, the looping session's advantages GRPO's: a failure's, negative on every generated token
    assert off_metrics == {}
    looping = off[f"{off_uids['looping']}_1_0"]
    assert torch.equal(looping["advantages"] < 0, looping["response_mask"].bool())
    # on: the looping session's first LOOP_PENALTY_TOKENS loop tokens -a, the rest GRPO's as off: the loop's later
    # tokens and those after its end too; the others as off
    capped_end = 200 + LOOP_PENALTY_TOKENS
    assert capped_end < 1400
    on_looping = on[f"{on_uids['looping']}_1_0"]["advantages"]
    assert (on_looping[200:capped_end] == -PENALTY).all()
    assert (
        torch.equal(on_looping[capped_end:], looping["advantages"][capped_end:]) and (on_looping[capped_end:] < 0).all()
    )
    for name in ("looping", "mixed_a", "mixed_b"):
        for session_id in range(N):
            on_row, off_row = on[f"{on_uids[name]}_{session_id}_0"], off[f"{off_uids[name]}_{session_id}_0"]
            expected = off_row["advantages"].clone()
            if (name, session_id) == ("looping", 1):
                expected[200:capped_end] = -PENALTY
            assert torch.equal(on_row["advantages"], expected)
            assert torch.equal(on_row["response_mask"], off_row["response_mask"])
            assert torch.equal(on_row["loss_mask"], off_row["loss_mask"])
    # the loop-only session: its loop's first LOOP_PENALTY_TOKENS generated tokens alone in the loss, at -a (the
    # observation's positions in it none, counted none); 0 elsewhere, its loop's later tokens out of the loss too
    loop_only = on[loop_only_key]
    span = torch.zeros(1500, dtype=torch.int64)
    span[50 : 50 + LOOP_PENALTY_TOKENS + OBSERVATION[1] - OBSERVATION[0]] = 1
    span[slice(*OBSERVATION)] = 0
    assert span.sum() == LOOP_PENALTY_TOKENS and span[1300:].sum() == 0
    assert torch.equal(loop_only["response_mask"], span) and torch.equal(loop_only["loss_mask"], span)
    assert torch.equal(loop_only["advantages"], -PENALTY * span.float())
    assert on_metrics == {
        "rollout/repetition/penalized_rows": 2,
        "rollout/repetition/loop_only_rows": 1,
        "rollout/repetition/penalized_tokens": 2 * LOOP_PENALTY_TOKENS,
    }


def test_loop_only_trajectories_past_the_batch_s_room_are_dropped(tq_init, partitions):
    # a batch of 4 groups has room for one group's sessions: the unsolved group's looping one fits, so the room is
    # never past here; at 3 groups a batch has none
    batch, metrics, uids = _sample(partitions[0], keep_loops=True, batch_groups=3)

    assert not any(tag.get(PearReplayBuffer.LOOP_ONLY_TAG) for tag in batch.tags)
    assert metrics["validation/repetition/dropped_loop_only_rows"] == 1
    assert not any(key.startswith(uids["unsolved"]) for key in tq.kv_list(partition_id=partitions[0])[partitions[0]])


def test_a_restored_trajectory_without_loop_spans_has_none_and_any_other_must_have_them(tq_init, partitions):
    partition_id = partitions[0]
    restored, fresh = f"{uuid.uuid4().hex}_0_0", f"{uuid.uuid4().hex}_0_0"
    for key in (restored, fresh):
        _put(partition_id, key, 0.0, 300, {"turn_tokens": {}})  # an agent loop that recorded no loop spans
    trainer = _trainer(PENALTY)
    trainer._restored_keys = {restored}

    metrics = {}
    trainer._penalize_loops(KVBatchMeta(partition_id=partition_id, keys=[restored], tags=[{}]), metrics)
    assert metrics["rollout/repetition/penalized_rows"] == 0
    with pytest.raises(KeyError, match="loop_spans"):
        trainer._penalize_loops(KVBatchMeta(partition_id=partition_id, keys=[fresh], tags=[{}]), {})


def test_off_the_trainer_keeps_grpo_s_advantages_and_reads_no_loop_span(monkeypatch):
    monkeypatch.setattr(PPOTrainer, "_compute_advantage", lambda self, batch, metrics: batch)  # GRPO's, stored
    trainer = _trainer(0.0)

    def penalize(batch, metrics):
        raise AssertionError("no penalty when off")

    trainer._penalize_loops = penalize
    tagged = []  # the rows' staleness, tagged whether the penalty is on or off (pear.trainer.staleness)
    trainer._tag_staleness = tagged.append
    metrics = {}

    assert trainer._compute_advantage("the batch", metrics) == "the batch"
    assert metrics == {}
    assert tagged == ["the batch"]
