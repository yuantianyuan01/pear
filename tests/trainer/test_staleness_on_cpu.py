# ppo_kl by the staleness of the tokens' policy version (pear.trainer.staleness): the trainer tags each row of the
# transfer queue, the engine sums each bucket's terms per micro-batch, verl's metrics add the sums over micro-batches and
# ranks, the driver divides; the buckets together give ppo_kl's token-weighted KL
import uuid

import pytest
import torch
import transfer_queue as tq
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from pear.trainer import staleness
from pear.trainer.engine import PearFSDPEngine
from pear.trainer.trainer import PearColocateTrainer
from verl.trainer.ppo.rollout_corr_helper import compute_offpolicy_metrics
from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType, Metric
from verl.workers.engine import FSDPEngineWithLMHead

# a micro-batch's rows: prompt length, response mask (0: an observation's or THINK_CLOSE's token), staleness
ROWS = [
    (3, [1, 1, 0, 1, 1], 0),
    (2, [1, 1, 1, 1, 0, 0, 1], 1),
    (4, [1, 1, 1, 1], staleness.MIXED),
    (2, [1, 0, 1], 4),
    (3, [1, 1, 1, 1, 1, 1], 0),
]


def _nested(rows: list[torch.Tensor]) -> torch.Tensor:
    return torch.nested.nested_tensor(rows, layout=torch.jagged)


def _micro_batch(seed: int, rows=ROWS) -> tuple[TensorDict, torch.Tensor, list[torch.Tensor]]:
    """A micro-batch as the actor's (prompts, responses, the response mask, the rollout's log-probs in old_log_probs,
    the trainer's tag), the forward's log-probs nested over the full sequences, and each row's log-probs at its response
    tokens (the forward's row before each, as verl's no_padding_2_padding reads them)."""
    generator = torch.Generator().manual_seed(seed)
    prompt_lens = [prompt for prompt, _, _ in rows]
    masks = [torch.tensor(mask) for _, mask, _ in rows]
    full = [-3 * torch.rand(prompt + len(mask), generator=generator) for prompt, mask in zip(prompt_lens, masks)]
    trained = [
        log_probs[prompt - 1 : prompt - 1 + len(mask)] for log_probs, prompt, mask in zip(full, prompt_lens, masks)
    ]
    rollout = [log_probs + 0.1 * torch.randn(len(log_probs), generator=generator) for log_probs in trained]
    micro_batch = tu.get_tensordict(
        {
            "prompts": _nested([torch.ones(prompt, dtype=torch.long) for prompt in prompt_lens]),
            "responses": _nested([torch.ones(len(mask), dtype=torch.long) for mask in masks]),
            "response_mask": _nested(masks),
            "old_log_probs": _nested(rollout),
            staleness.FIELD: torch.tensor([s for _, _, s in rows]),
        }
    )
    return micro_batch, _nested(full), trained


def _values(metrics: dict) -> dict[str, float]:
    return {key: metric.aggregate() for key, metric in metrics.items()}


def test_a_micro_batch_s_sums_by_bucket_are_its_tokens_k1_k3_terms_and_counts():
    micro_batch, log_probs, trained = _micro_batch(0)
    sums = _values(staleness.bucket_sums(log_probs, micro_batch))

    # verl's per-iteration aggregator reads min/max in a name as its reduction: no bucket's name has either
    assert not [key for key in sums if "min" in key or "max" in key]
    rollout = micro_batch["old_log_probs"].unbind()
    masks = micro_batch["response_mask"].unbind()
    for name, rows in staleness.BUCKETS.items():
        picked = [i for i, (_, _, s) in enumerate(ROWS) if rows(torch.tensor(s))]
        log_ratio = torch.cat([(trained[i] - rollout[i])[masks[i].bool()] for i in picked] or [torch.zeros(0)])
        assert sums[f"{staleness.PREFIX}/{name}/token_sum"] == len(log_ratio)
        assert sums[f"{staleness.PREFIX}/{name}/kl_sum"] == pytest.approx(float(-log_ratio.sum()), abs=1e-6)
        k3 = torch.exp(log_ratio) - log_ratio - 1
        assert sums[f"{staleness.PREFIX}/{name}/k3_sum"] == pytest.approx(float(k3.sum()), abs=1e-6)
    # staleness 4 is s3plus; no row of 2
    assert sums[f"{staleness.PREFIX}/s3plus/token_sum"] == 2
    assert sums[f"{staleness.PREFIX}/s2/token_sum"] == 0


def test_the_buckets_over_ranks_and_micro_batches_give_ppo_kl_s_token_weighted_kl():
    # two ranks of two micro-batches each, the second rank's rows of other lengths and staleness
    other_rows = [(2, [1, 1, 1], 2), (5, [1, 1, 0, 0, 1, 1, 1, 1], 0), (3, [1], staleness.MIXED)]
    shards = [[_micro_batch(0), _micro_batch(1)], [_micro_batch(2, other_rows), _micro_batch(3, other_rows)]]
    per_rank = []
    for rank in shards:
        merged = {}
        for micro_batch, log_probs, _ in rank:
            for key, metric in staleness.bucket_sums(log_probs, micro_batch).items():
                merged.setdefault(key, metric.init_list()).append(metric)  # verl's append_to_dict
        per_rank.append(merged)
    # verl's train_mini_batch: each key's Metrics of the ranks aggregated (a mean over ranks of the micro-batches' sums)
    metrics = {key: Metric.aggregate_dp([rank[key] for rank in per_rank]) for key in per_rank[0]}
    staleness.kl_by_bucket(metrics)

    assert not [key for key in metrics if key.endswith("_sum")]
    assert sum(metrics[f"{staleness.PREFIX}/{name}/token_share"] for name in staleness.BUCKETS) == pytest.approx(1.0)
    # the buckets' KL weighted by their shares: the whole batch's token-weighted k1, as compute_offpolicy_metrics
    # computes it on one padded batch of every row
    weighted = sum(
        metrics[f"{staleness.PREFIX}/{name}"] * metrics[f"{staleness.PREFIX}/{name}/token_share"]
        for name in staleness.BUCKETS
        if f"{staleness.PREFIX}/{name}" in metrics
    )
    rows = [(mb, trained) for rank in shards for mb, _, trained in rank]
    width = max(len(t) for _, trained in rows for t in trained)

    def pad(tensors):
        return torch.stack([torch.nn.functional.pad(t, (0, width - len(t))) for t in tensors])

    trained_all = pad([t for _, trained in rows for t in trained])
    rollout_all = pad([t for mb, _ in rows for t in mb["old_log_probs"].unbind()])
    mask_all = pad([t for mb, _ in rows for t in mb["response_mask"].unbind()])
    expected = compute_offpolicy_metrics(trained_all, rollout_all, mask_all)["kl"]
    assert weighted == pytest.approx(expected, abs=1e-6)


def test_an_empty_bucket_has_a_share_and_no_kl():
    micro_batch, log_probs, _ = _micro_batch(0)
    metrics = _values(staleness.bucket_sums(log_probs, micro_batch))
    staleness.kl_by_bucket(metrics)

    assert metrics[f"{staleness.PREFIX}/s2/token_share"] == 0
    assert f"{staleness.PREFIX}/s2" not in metrics and f"{staleness.PREFIX}/s2/k3" not in metrics
    assert metrics[f"{staleness.PREFIX}/s0"] > -1 and metrics[f"{staleness.PREFIX}/s0/k3"] >= 0


@pytest.mark.parametrize("forward_only, tagged", [(False, True), (True, True), (False, False)])
def test_the_engine_adds_the_sums_to_an_update_s_tagged_micro_batch_only(monkeypatch, forward_only, tagged):
    micro_batch, log_probs, _ = _micro_batch(0)
    if not tagged:
        micro_batch = micro_batch.exclude(staleness.FIELD)
    ppo_kl = Metric(AggregationType.MEAN, 0.5)

    def verl_forward_step(self, micro_batch, loss_function, forward_only):
        return "loss", {"model_output": {"log_probs": log_probs}, "loss": 0.0, "metrics": {"actor/ppo_kl": ppo_kl}}

    monkeypatch.setattr(FSDPEngineWithLMHead, "forward_step", verl_forward_step)
    loss, output = object.__new__(PearFSDPEngine).forward_step(micro_batch, None, forward_only)

    assert loss == "loss" and output["metrics"]["actor/ppo_kl"] is ppo_kl
    added = {key for key in output["metrics"] if key.startswith(staleness.PREFIX)}
    expected = set(staleness.bucket_sums(log_probs, micro_batch)) if tagged and not forward_only else set()
    assert added == expected


def test_the_trainer_tags_each_row_with_the_staleness_of_its_agreeing_versions(tq_init):
    partition_id = f"test-{uuid.uuid4().hex}"
    # (min, max) policy versions of each row, the last a padding row; the step trains version 9 (global_steps 10)
    versions = [(9, 9), (8, 8), (7, 8), (5, 5), (9, 9)]
    expected = [0, 1, staleness.MIXED, 4, staleness.MIXED]
    keys = [f"{uuid.uuid4().hex}_0_0" for _ in versions]
    tags = [
        {"min_global_steps": low, "max_global_steps": high, **({"is_padding": True} if i == len(versions) - 1 else {})}
        for i, (low, high) in enumerate(versions)
    ]
    fields = TensorDict({"response_mask": torch.ones(len(keys), 3, dtype=torch.int64)}, batch_size=len(keys))
    tq.kv_batch_put(keys=keys, partition_id=partition_id, fields=fields, tags=tags)
    trainer = object.__new__(PearColocateTrainer)
    trainer.global_steps = 10
    try:
        trainer._tag_staleness(KVBatchMeta(partition_id=partition_id, keys=keys, tags=tags))
        data = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=[staleness.FIELD])
        assert data[staleness.FIELD].tolist() == expected
    finally:
        tq.kv_clear(keys=keys, partition_id=partition_id)
