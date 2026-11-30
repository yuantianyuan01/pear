from collections import Counter, defaultdict
from collections.abc import Callable

import numpy as np
import torch
import transfer_queue as tq
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync


class PearReplayBuffer(ReplayBufferAsync):
    """verl's asynchronous replay buffer under caps on the sessions in flight, overall and by tool, which also reports
    the pass rates of the groups it judges and the groups ready when it takes a batch, and ends the run on a fault of
    the rollout (``raise_run_fault``, at every read of the queue: each pass of its wait for a batch, a sample's first
    included): a fault fails every group it reaches, which the buffer would otherwise replace without end (pass after
    pass, never reaching a poll, when the fault fails them at once, as a dead replica does), or never fill a batch
    with. With task sampling it hands each judged training group's outcome to ``record_group``, by the task its prompt
    is tagged with. With ``loop_penalty`` (a repetition penalty), a looping trajectory (a loop span or more in its
    extra_fields' loop_spans) fails for the training: the DAPO filter judges its group with its reward at 0
    (_fail_loops), and the pass rates and the task sampler count the groups by the successes all the same. Evicted
    groups are discarded cleanly without displacing mixed groups from the next batch."""

    # the status of a restored prompt group that waits for room under the session cap, next to verl's own statuses
    QUEUED_STATUS = "queued"

    def __init__(
        self,
        *,
        rollout_n: int,
        max_inflight_sessions: int | None,
        max_inflight_sessions_by_tool: dict[str, int] | None,
        raise_run_fault: Callable[[], None],
        loop_penalty: bool,
        **replay_buffer_kwargs,
    ) -> None:
        # set before the parent's constructor, which validates them (_validate_mode_config)
        self.rollout_n = rollout_n
        self.loop_penalty = loop_penalty
        # the trajectories a checkpoint's transfer queue held, which the trainer sets as it resumes: one stored before
        # the agent loop recorded its loop spans has none
        self.restored_keys: set[str] = set()
        # by uid, the successes of the sessions of a group the DAPO filter is about to judge (_fail_loops)
        self._judged_successes: dict[str, list[float]] = defaultdict(list)
        # the judged looping trajectories since the last sample, and those of them that succeeded: their rewards 0
        self._zeroed_episode_n = self._zeroed_success_n = 0
        self.max_inflight_sessions = max_inflight_sessions
        self.max_inflight_sessions_by_tool = dict(max_inflight_sessions_by_tool or {})
        self.raise_run_fault = raise_run_fault  # raises the fault of the rollout that ends the run, once there is one
        # TaskSampler.record_group / record_failure, which a trainer with task sampling wires once built; None without
        self.record_group: Callable[..., None] | None = None
        self.record_failure: Callable[[int], None] | None = None
        super().__init__(**replay_buffer_kwargs)

        # partition_id => {prompt_key: the tools its row selects}, which the session cap per tool counts it under
        self.prompt_tool_selections: dict[str, dict[str, list[str] | None]] = defaultdict(dict)
        # partition_id => {prompt_key: the task of its row}, under task sampling
        self.prompt_tasks: dict[str, dict[str, str]] = defaultdict(dict)
        # partition_id => {prompt_key: the dataset row index}, under task sampling
        self.prompt_rows: dict[str, dict[str, int]] = defaultdict(dict)
        # pass rates of the groups judged since the last sample(), each with the tools its row selects
        self._group_pass_rates: dict[str, list[tuple[float, list[str] | None]]] = defaultdict(list)
        self._ready_group_n: int | None = None  # the groups ready when sample() last selected a batch

    def _validate_mode_config(self) -> None:
        if self.max_inflight_sessions_by_tool and self.max_inflight_sessions is None:
            raise ValueError("max_inflight_sessions_by_tool caps tools within max_inflight_sessions, which it requires")

    def sample(self, global_steps: int, partition_id: str, batch_size: int) -> tuple[KVBatchMeta, dict]:
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        metrics.update(self._pass_rate_metrics(partition_id))
        # the training's: a validation takes every group it dispatched at once
        if partition_id != "val":
            metrics[f"{self._metrics_prefix(partition_id)}/ready_groups"] = self._ready_group_n
        if self.loop_penalty and partition_id != "val":
            prefix = f"{self._metrics_prefix(partition_id)}/repetition"
            # the looping trajectories of the groups judged since the last sample, all failures for the training, and
            # those of them that succeeded
            metrics[f"{prefix}/zeroed_episodes"], self._zeroed_episode_n = self._zeroed_episode_n, 0
            metrics[f"{prefix}/zeroed_successes"], self._zeroed_success_n = self._zeroed_success_n, 0

        return batch, metrics

    def _select_prompt_uids(
        self, partition_id: str, sampleable_keys: set[str], batch_size: int
    ) -> tuple[list[str], dict[str, dict], dict[str, int]]:
        # the batch's groups and those left over for a later one
        self._ready_group_n = len(sampleable_keys)

        return super()._select_prompt_uids(partition_id, sampleable_keys, batch_size)

    def _dapo_filtered_keys(self, partition_id: str) -> tuple[set[str], Counter]:
        if self.loop_penalty and partition_id != "val":
            self._fail_loops(partition_id)

        return super()._dapo_filtered_keys(partition_id)

    def _fail_loops(self, partition_id: str) -> None:
        """The training's failure of a looping trajectory, before the DAPO filter judges the groups finished since its
        last pass (those it has not classified yet): a looping success's rm_scores are set to 0 in the transfer queue,
        the reward the filter judges its group by (algorithm.filter_groups.metric=reward), GRPO's and the length
        bonus's; its success (reward_extra_info) stays, which the group's pass rate and the task sampler count
        (_on_group_judged). A group of successes some of which loop is mixed so; one whose sessions all fail or loop is
        not. A trajectory a checkpoint's transfer queue held may come from an agent loop that recorded no loop spans: it
        has none."""
        uids = self.finished_keys[partition_id] - self._dapo_classification_cache[partition_id].keys()
        keys = [key for key in self.partitions[partition_id] if key.split("_")[0] in uids]
        if not keys:
            return

        data = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["rm_scores", "extra_fields"])
        rm_scores = data["rm_scores"].unbind()
        zeroed_keys, zeroed_scores = [], []
        for key, scores, fields in zip(keys, rm_scores, data.pop("extra_fields").tolist(), strict=True):
            self._judged_successes[key.split("_")[0]].append(float(fields["reward_extra_info"]["success"]))
            if "loop_spans" not in fields and key in self.restored_keys:
                continue
            if not fields["loop_spans"]:
                continue
            self._zeroed_episode_n += 1
            if scores.sum() != 0.0:  # a success, judged here for the first time (a resume judges its groups again)
                zeroed_keys.append(key)
                zeroed_scores.append(torch.zeros_like(scores))
        if not zeroed_keys:
            return

        self._zeroed_success_n += len(zeroed_keys)
        fields = {"rm_scores": torch.nested.as_nested_tensor(zeroed_scores, layout=torch.jagged)}
        tq.kv_batch_put(
            keys=zeroed_keys, partition_id=partition_id, fields=TensorDict(fields, batch_size=len(zeroed_keys))
        )

    def _sync_metadata_from_transfer_queue(self) -> None:
        self.raise_run_fault()
        self.prompt_tool_selections.clear()
        self.prompt_tasks.clear()
        self.prompt_rows.clear()
        super()._sync_metadata_from_transfer_queue()

    def _track_prompt(self, partition_id: str, key: str, tag: dict) -> None:
        self.prompt_tool_selections[partition_id][key] = tag.get("tool_selection")
        # a group dispatched without task sampling (restored from such a launch's checkpoint) has none: none to credit
        if "task" in tag:
            self.prompt_tasks[partition_id][key] = tag["task"]
        if "row_index" in tag:
            self.prompt_rows[partition_id][key] = int(tag["row_index"])
        # not generating, so outside the in-flight count: the refill sends it under the cap
        if tag["status"] != self.QUEUED_STATUS:
            super()._track_prompt(partition_id, key, tag)

    def _on_group_judged(self, partition_id: str, uid: str, values: list[float]) -> None:
        # under the repetition penalty the values are the rewards, a looping success's 0 (_fail_loops): the pass rates
        # and the task sampler count the sessions' successes
        if self.loop_penalty:
            values = self._judged_successes.pop(uid)
        tool_selection = self.prompt_tool_selections[partition_id].get(uid)
        self._group_pass_rates[partition_id].append((float(np.mean(values)), tool_selection))
        # the training's groups alone are judged: a validation's never reach the task sampler
        if self.record_group is not None and uid in self.prompt_tasks[partition_id]:
            row_index = self.prompt_rows[partition_id].get(uid)
            if row_index is None:
                self.record_group(self.prompt_tasks[partition_id][uid], values)
            else:
                self.record_group(self.prompt_tasks[partition_id][uid], values, row_index=row_index)

    def _evict_terminal_groups(
        self,
        global_steps: int,
        partition_id: str,
        eviction_reasons: tuple[set[str], set[str], set[str], Counter],
    ) -> tuple[set[str], int, int, dict]:
        _stale_uids, _dapo_uids, failed_uids, _dapo_counts = eviction_reasons
        if self.record_failure is not None and partition_id != "val":
            for uid in failed_uids:
                row_index = self.prompt_rows[partition_id].get(uid)
                if row_index is not None:
                    self.record_failure(row_index)
        return super()._evict_terminal_groups(global_steps, partition_id, eviction_reasons)

    def _refill_evicted(self, evicted_uids: set[str]) -> None:
        # with a session cap, finished and evicted groups alike free room that _refill_free_room refills up to the cap
        if self.max_inflight_sessions is None:
            super()._refill_evicted(evicted_uids)

    def _refill_free_room(self, partition_id: str) -> bool:
        if self.max_inflight_sessions is None or partition_id == "val":
            return False

        free_groups = (self.max_inflight_sessions - self._inflight_sessions(partition_id)) // self.rollout_n
        refill_kwargs = {}
        if self.max_inflight_sessions_by_tool:  # each capped tool's room, which the refill fits its groups in
            refill_kwargs["free_sessions_by_tool"] = {
                tool: cap - self._inflight_sessions(partition_id, tool)
                for tool, cap in self.max_inflight_sessions_by_tool.items()
            }

        # a refill with no prompts left (a one-pass dataloader) submits nothing: sample and wait as uncapped
        return free_groups > 0 and self.refill_fn(free_groups, **refill_kwargs) > 0

    def _inflight_sessions(self, partition_id: str, tool: str | None = None) -> int:
        """Sessions still generating: those of a pending or running group without a stored trajectory (with ``tool``,
        of the groups whose rows select it)."""
        stored_session_n = Counter(
            uid for uid, _ in {tuple(key.split("_")[:2]) for key in self.partitions[partition_id]}
        )
        # a restored group is pending with the sessions it stored before the checkpoint
        inflight_uids = self.pending_keys[partition_id] | self.running_keys[partition_id]
        if tool is not None:
            tool_selections = self.prompt_tool_selections[partition_id]
            inflight_uids = {uid for uid in inflight_uids if tool in (tool_selections.get(uid) or ())}

        return sum(self.rollout_n - stored_session_n[uid] for uid in inflight_uids)

    def _pass_rate_metrics(self, partition_id: str) -> dict:
        """The DAPO metric's per-group mean over the groups judged since the last sample, for a 0/1 reward: the
        policy's pass rate on this step's prompts (avg@n), also over each tool's groups (avg@n/<tool>), and the share of
        groups it never or always solved (what the filter evicts)."""
        group_pass_rates = self._group_pass_rates.pop(partition_id, [])
        if not group_pass_rates:
            return {}

        rates = np.array([rate for rate, _ in group_pass_rates])
        prefix = self._metrics_prefix(partition_id)
        metrics = {
            f"{prefix}/filter_groups/avg@n": float(rates.mean()),
            f"{prefix}/filter_groups/passrate/zero": float((rates <= 0.0).mean()),
            f"{prefix}/filter_groups/passrate/one": float((rates >= 1.0).mean()),
        }

        for tool in sorted({tool for _, tool_selection in group_pass_rates for tool in tool_selection or ()}):
            tool_rates = [rate for rate, tool_selection in group_pass_rates if tool in (tool_selection or ())]
            metrics[f"{prefix}/filter_groups/avg@n/{tool}"] = float(np.mean(tool_rates))

        return metrics
