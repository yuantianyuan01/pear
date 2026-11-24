from collections import Counter, defaultdict
from collections.abc import Callable

import numpy as np
import transfer_queue as tq
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync


class PearReplayBuffer(ReplayBufferAsync):
    """verl's asynchronous replay buffer under caps on the sessions in flight, overall and by tool, which also reports
    the pass rates of the groups it judges and the groups ready when it takes a batch, and ends the run on a fault of
    the rollout (``raise_run_fault``, at every read of the queue: each pass of its wait for a batch, a sample's first
    included): a fault fails every group it reaches, which the buffer would otherwise replace without end (pass after
    pass, never reaching a poll, when the fault fails them at once, as a dead replica does), or never fill a batch
    with. With task sampling it hands each judged training group's outcome to ``record_group``, by the task its prompt
    is tagged with. With ``keep_loops`` (a repetition penalty), the looping trajectories (a loop span or more in their
    extra_fields' loop_spans) of a group the DAPO filter evicts outlive it, tagged LOOP_ONLY_TAG, and the next batch
    takes them alone, in the room of as many fewer groups as their sessions fill (a rollout_n each, rounded up): the
    trainer trains them on their loops' first tokens alone (PearTrainerMixin._penalize_loops). A checkpoint's resume
    drops those that wait (verl's _reissue_inflight_prompts drops a trajectory without its prompt)."""

    # the status of a restored prompt group that waits for room under the session cap, next to verl's own statuses
    QUEUED_STATUS = "queued"
    # the tag of a looping trajectory kept from an evicted group
    LOOP_ONLY_TAG = "loop_only"
    # the share of a batch's groups whose room the loop-only trajectories may take; those past it are dropped
    LOOP_ROOM_SHARE = 0.25

    def __init__(
        self,
        *,
        rollout_n: int,
        max_inflight_sessions: int | None,
        max_inflight_sessions_by_tool: dict[str, int] | None,
        raise_run_fault: Callable[[], None],
        keep_loops: bool,
        **replay_buffer_kwargs,
    ) -> None:
        # set before the parent's constructor, which validates them (_validate_mode_config)
        self.rollout_n = rollout_n
        self.keep_loops = keep_loops
        # the trajectories a checkpoint's transfer queue held, which the trainer sets as it resumes: one stored before
        # the agent loop recorded its loop spans has none
        self.restored_keys: set[str] = set()
        self._batch_loop_keys: list[str] = []  # the loop-only trajectories the batch being selected takes
        self._dropped_loop_n = 0  # those dropped since the last sample, past the batch's room
        self.max_inflight_sessions = max_inflight_sessions
        self.max_inflight_sessions_by_tool = dict(max_inflight_sessions_by_tool or {})
        self.raise_run_fault = raise_run_fault  # raises the fault of the rollout that ends the run, once there is one
        # TaskSampler.record_group, which a trainer with task sampling wires once it built its sampler; None without
        self.record_group: Callable[[str, list[float]], None] | None = None
        super().__init__(**replay_buffer_kwargs)

        # partition_id => {prompt_key: the tools its row selects}, which the session cap per tool counts it under
        self.prompt_tool_selections: dict[str, dict[str, list[str] | None]] = defaultdict(dict)
        # partition_id => {prompt_key: the task of its row}, under task sampling
        self.prompt_tasks: dict[str, dict[str, str]] = defaultdict(dict)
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
        if self.keep_loops and partition_id != "val":
            # the loop-only trajectories past the room of the batches since the last sample (LOOP_ROOM_SHARE)
            key = f"{self._metrics_prefix(partition_id)}/repetition/dropped_loop_only_rows"
            metrics[key], self._dropped_loop_n = self._dropped_loop_n, 0

        return batch, metrics

    def _select_prompt_uids(
        self, partition_id: str, sampleable_keys: set[str], batch_size: int
    ) -> tuple[list[str], dict[str, dict], dict[str, int]]:
        # the batch's groups and those left over for a later one
        self._ready_group_n = len(sampleable_keys)

        # the loop-only trajectories, oldest first, up to the batch's room for them, in the room of the groups they
        # take; the selection leaves the groups they displace for a later batch
        self._batch_loop_keys = []
        if self.keep_loops and partition_id != "val":
            partition = self.partitions[partition_id]
            loop_keys = sorted(
                (key for key, tag in partition.items() if tag.get(self.LOOP_ONLY_TAG)),
                key=lambda key: (partition[key]["global_steps"], key),
            )
            room = self.rollout_n * int(batch_size * self.LOOP_ROOM_SHARE)
            self._batch_loop_keys, dropped_keys = loop_keys[:room], loop_keys[room:]
            if dropped_keys:
                tq.kv_clear(keys=dropped_keys, partition_id=partition_id)
                for key in dropped_keys:
                    del partition[key]
                self._dropped_loop_n += len(dropped_keys)
            batch_size -= -(-len(self._batch_loop_keys) // self.rollout_n)

        return super()._select_prompt_uids(partition_id, sampleable_keys, batch_size)

    def _materialize_batch(
        self, partition_id: str, selected_prompt_uids: list[str], partition_snapshot: dict[str, dict]
    ) -> KVBatchMeta:
        batch = super()._materialize_batch(partition_id, selected_prompt_uids, partition_snapshot)
        loop_keys, self._batch_loop_keys = self._batch_loop_keys, []
        if not loop_keys:
            return batch

        # the batch's now: the trainer clears them with its other trajectories once it trained on them
        for key in loop_keys:
            del self.partitions[partition_id][key]
        return KVBatchMeta(
            partition_id=partition_id,
            keys=batch.keys + loop_keys,
            tags=batch.tags + [partition_snapshot[key] for key in loop_keys],
        )

    def _evict_terminal_groups(
        self, global_steps: int, partition_id: str, eviction_reasons: tuple[set[str], set[str], set[str], Counter]
    ) -> tuple[set[str], int, int, dict]:
        stale_uids, dapo_uids, failed_uids, _dapo_counts = eviction_reasons
        # the looping trajectories of the groups the DAPO filter alone evicts (a stale or failed group's go with it)
        if self.keep_loops and partition_id != "val":
            self._keep_loops(partition_id, dapo_uids - stale_uids - failed_uids)

        return super()._evict_terminal_groups(global_steps, partition_id, eviction_reasons)

    def _keep_loops(self, partition_id: str, uids: set[str]) -> None:
        """Tags the looping trajectories of the groups ``uids`` LOOP_ONLY_TAG, in the transfer queue and here, so that
        they outlive their groups' eviction (_clear_groups)."""
        partition = self.partitions[partition_id]
        keys = [key for key in partition if key.split("_")[0] in uids]
        if not keys:
            return

        data = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["extra_fields"])
        loop_keys = []
        for key, fields in zip(keys, data.pop("extra_fields").tolist(), strict=True):
            if "loop_spans" not in fields and key in self.restored_keys:
                continue
            if fields["loop_spans"]:
                loop_keys.append(key)
        if not loop_keys:
            return

        tags = [{**partition[key], self.LOOP_ONLY_TAG: True} for key in loop_keys]
        tq.kv_batch_put(keys=loop_keys, partition_id=partition_id, tags=tags)
        partition.update(zip(loop_keys, tags, strict=True))

    def _clear_groups(self, partition_id: str, uids: set[str]) -> None:
        # a group's loop-only trajectories outlive it, until a batch takes them
        partition = self.partitions[partition_id]
        loop_only = {key: tag for key, tag in partition.items() if tag.get(self.LOOP_ONLY_TAG)}
        for key in loop_only:
            del partition[key]
        super()._clear_groups(partition_id, uids)
        partition.update(loop_only)

    def _sync_metadata_from_transfer_queue(self) -> None:
        self.raise_run_fault()
        self.prompt_tool_selections.clear()
        self.prompt_tasks.clear()
        super()._sync_metadata_from_transfer_queue()

    def _track_prompt(self, partition_id: str, key: str, tag: dict) -> None:
        self.prompt_tool_selections[partition_id][key] = tag.get("tool_selection")
        # a group dispatched without task sampling (restored from such a launch's checkpoint) has none: none to credit
        if "task" in tag:
            self.prompt_tasks[partition_id][key] = tag["task"]
        # not generating, so outside the in-flight count: the refill sends it under the cap
        if tag["status"] != self.QUEUED_STATUS:
            super()._track_prompt(partition_id, key, tag)

    def _on_group_judged(self, partition_id: str, uid: str, values: list[float]) -> None:
        tool_selection = self.prompt_tool_selections[partition_id].get(uid)
        self._group_pass_rates[partition_id].append((float(np.mean(values)), tool_selection))
        # the training's groups alone are judged: a validation's never reach the task sampler
        if self.record_group is not None and uid in self.prompt_tasks[partition_id]:
            self.record_group(self.prompt_tasks[partition_id][uid], values)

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
