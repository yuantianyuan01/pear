import json
import os
import pkgutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import ray
import torch
import transfer_queue as tq
from omegaconf import DictConfig
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from pear.agent_loop.episode import EndReason
from pear.agent_loop.repetition import LOOP_ONSET_WINDOW
from pear.envs.tool import EnvironmentTool
from pear.monitor.progress_tracker import ProgressTracker
from pear.trainer.replay_buffer import PearReplayBuffer
from pear.trainer.task_sampler import TaskSampler
from pear.utils.logging_utils import get_logger
from verl.protocol import DataProto
from verl.trainer.ppo.v1 import AgentLoopManagerTQ, PPOTrainer, get_trainer_cls
from verl.trainer.ppo.v1.trainer_base import marked_timer
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync
from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.rl_dataset import collate_fn
from verl.workers.rollout.llm_server import LLMServerManager

logger = get_logger(__name__, default_level="INFO")  # what a resume restored belongs to a run's log


@dataclass
class RestoredGroup:
    """A prompt group in flight at the checkpoint: its uid, its dispatch step and the sessions it had not finished."""

    uid: str
    dispatch_step: int
    unfinished_session_ids: list[int]
    tool_selection: list[str] | None  # the tools its row selects, under whose session caps it runs


class SessionCapMixin:
    """What a verl trainer does differently under PEAR's replay buffer: it builds the buffer, which ends the run on a
    fault the launch's tracker recorded, and tags each prompt with the tools its row selects."""

    def _replay_buffer_class(self, sampler_cls: type) -> type[PearReplayBuffer]:
        # a class PearReplayBuffer does not extend is a custom sampler, which verl's trainer would build instead of
        # its own replay buffer and this one would silently ignore
        if not issubclass(PearReplayBuffer, sampler_cls):
            raise ValueError(
                "trainer.v1.sampler.custom_sampler is not supported: PEAR's trainers build PearReplayBuffer"
            )

        return PearReplayBuffer

    def _replay_buffer_kwargs(self, replay_buffer_kwargs: dict[str, Any]) -> dict[str, Any]:
        max_inflight_sessions = self.config.trainer.v1.sampler.max_inflight_sessions

        return dict(
            replay_buffer_kwargs,
            rollout_n=self.config.actor_rollout_ref.rollout.n,
            max_inflight_sessions=max_inflight_sessions,
            # within the run's cap, what each family's servers take at once
            max_inflight_sessions_by_tool=None if max_inflight_sessions is None else self._session_caps_by_tool(),
            # a fault an agent loop reported to the launch's tracker, which the runner claimed before building this
            raise_run_fault=lambda: ProgressTracker.raise_on_fault(self.progress_tracker),
        )

    def _session_caps_by_tool(self) -> dict[str, int]:
        """The session cap of every tool of the run whose family sets one (BaseEnv.session_cap), by the tool's name:
        its env class."""
        tool_configs = EnvironmentTool.load_configs(self.config.actor_rollout_ref.rollout.multi_turn.tool_config_path)
        session_caps = {
            config["env_class"]: pkgutil.resolve_name(config["env_class"]).session_cap(config)
            for config in tool_configs
        }
        session_caps = {tool: session_cap for tool, session_cap in session_caps.items() if session_cap is not None}
        logger.info("Session caps by tool: %s", session_caps)

        return session_caps

    def _submit_batch_to_rollout(self, batch: TensorDict) -> int:
        if self.replay_buffer.max_inflight_sessions is not None and "__rollout_n__" in batch:
            raise ValueError(
                "max_inflight_sessions counts every group as rollout.n sessions: no per-prompt __rollout_n__"
            )

        return super()._submit_batch_to_rollout(batch)

    def _prompt_tags(self, batch: TensorDict) -> list[dict]:
        tags = super()._prompt_tags(batch)
        # a session cap per tool counts the group under the tools its row selects
        for tag, tool_selection in zip(tags, self._tool_selections(batch), strict=True):
            tag["tool_selection"] = tool_selection

        return tags

    def _stamped_batch(self, rows: list[TensorDict]) -> TensorDict:
        """The rows as one batch that carries the trainer's step."""
        batch = rows[0] if len(rows) == 1 else tu.concat_tensordict(rows)
        tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)

        return batch

    @staticmethod
    def _tool_selections(batch: TensorDict) -> list[list[str] | None]:
        """Each row's ``extra_info.tool_selection`` as a list (None without one): the tools whose session caps count
        its group."""
        extra_infos = tu.get(batch, "extra_info", default=[None] * len(batch))
        if not isinstance(extra_infos, list):  # one value stored for every row of the batch
            extra_infos = [extra_infos] * len(batch)
        tool_selections = [(extra_info or {}).get("tool_selection") for extra_info in extra_infos]

        return [None if tool_selection is None else list(tool_selection) for tool_selection in tool_selections]

    @staticmethod
    def _take_tool_room(
        free_sessions_by_tool: dict[str, int], tool_selection: list[str] | None, session_n: int
    ) -> bool:
        """Whether session_n sessions of a group whose row selects tool_selection fit the room left of every capped
        tool it selects, which they then take."""
        capped_tools = [tool for tool in tool_selection or () if tool in free_sessions_by_tool]
        if any(free_sessions_by_tool[tool] < session_n for tool in capped_tools):
            return False

        for tool in capped_tools:
            free_sessions_by_tool[tool] -= session_n

        return True


class PearTrainerMixin(SessionCapMixin):
    """What PEAR's trainers do on top of a verl trainer of a mode: the replay buffer refills the rollout by the room the
    session caps leave, a resumed run finishes the prompt groups that were in flight at its checkpoint, the rewards of
    a group's successes get its length bonus (length_bonus), and with task_sampling the rows of the adapted env classes
    are drawn by the weights of their tasks (TaskSampler), which the judged groups update."""

    # verl's in-flight statuses and the one of a restored group still waiting for room under the session cap
    INFLIGHT_PROMPT_STATUSES = (*PPOTrainer.INFLIGHT_PROMPT_STATUSES, PearReplayBuffer.QUEUED_STATUS)
    ERROR_KEY_LIMIT = 5  # trajectories an error names at most
    MAX_LENGTH_BONUS = 0.5  # λ: a success's reward stays at 1 - λ/2 or more, above a failure's 0
    TASK_SAMPLER_FILE = "task_sampler.json"  # the task sampler's state, in a checkpoint's step folder
    # with task_sampling.enable, built with the dataset (_init_dataloader); without, the dataloader draws the rows
    task_sampler: TaskSampler | None = None
    _defer_window_commit: bool = False
    _next_prompt: TensorDict | None = None

    def __init__(self, config: DictConfig) -> None:
        # trainer.v1.trainer_mode names the verl trainer whose config a run reads: the one this trainer extends
        mode_trainer = get_trainer_cls(config.trainer.v1.trainer_mode)
        if not isinstance(self, mode_trainer):
            raise ValueError(
                f"trainer.v1.trainer_mode={config.trainer.v1.trainer_mode} selects {mode_trainer.__name__}, "
                f"which {type(self).__name__} does not extend"
            )
        length_bonus = float(config.length_bonus)
        if not 0.0 <= length_bonus <= self.MAX_LENGTH_BONUS:
            raise ValueError(f"length_bonus={length_bonus}: from 0 (off) to {self.MAX_LENGTH_BONUS}")
        length_bonus_floor = float(config.get("length_bonus_floor", 0.0))
        if length_bonus_floor < 0.0:
            raise ValueError(f"length_bonus_floor={length_bonus_floor}: 0 (off) or generated tokens floor >= 0")
        # without the DAPO filter an all-success group would train on its length bonus alone, which the GRPO std
        # normalization turns into full-size advantages
        if length_bonus > 0.0 and not config.algorithm.filter_groups.enable:
            raise ValueError(f"length_bonus={length_bonus} requires algorithm.filter_groups.enable=true")
        # the task sampler counts the outcomes of the groups the DAPO filter judges
        if config.task_sampling.enable and not config.algorithm.filter_groups.enable:
            raise ValueError("task_sampling.enable=true requires algorithm.filter_groups.enable=true")
        repetition_penalty = float(config.repetition_penalty)
        if repetition_penalty < 0.0:
            raise ValueError(f"repetition_penalty={repetition_penalty}: 0 (off) or a loop onset's advantage, negated")
        # a looping episode fails by its rm_scores, which the replay buffer sets to 0 as the DAPO filter judges its group
        # by them (PearReplayBuffer._fail_loops)
        filter_groups = config.algorithm.filter_groups
        if repetition_penalty > 0.0 and not (filter_groups.enable and filter_groups.metric == "reward"):
            raise ValueError(
                f"repetition_penalty={repetition_penalty} requires algorithm.filter_groups.enable=true with "
                "algorithm.filter_groups.metric=reward"
            )
        # an episode ended at its first loop lacks all after it, of which only the repetition penalty trains nothing
        if config.loop_stop and repetition_penalty == 0.0:
            raise ValueError("loop_stop=true requires repetition_penalty > 0")
        noop_stop = int(config.get("noop_stop", 0))
        if noop_stop < 0:
            raise ValueError(f"noop_stop={noop_stop}: 0 (off) or consecutive pure-zero actions >= 1")

        super().__init__(config)
        # restored in-flight prompt groups the refill sends first, under the session cap
        self._reissue_queue: list[RestoredGroup] = []
        # head-of-line prompt held when its tool is at session_cap, so no sampled prompt is ever dropped
        self._next_prompt: TensorDict | None = None
        # the trajectories the transfer queue held at the checkpoint this launch resumed from (_load_checkpoint)
        self._restored_keys: set[str] = set()
        # the launch's progress tracker, which the runner claimed as the launch began (PearTaskRunner.run)
        self.progress_tracker: ray.actor.ActorHandle | None = None

    def _replay_buffer_kwargs(self, replay_buffer_kwargs: dict[str, Any]) -> dict[str, Any]:
        # under a repetition penalty a looping episode fails for the training, and the looping trajectories of the
        # groups the DAPO filter evicts train on their first loop's onset window
        loop_penalty = float(self.config.repetition_penalty) > 0.0
        return {**super()._replay_buffer_kwargs(replay_buffer_kwargs), "loop_penalty": loop_penalty}

    def _init_dataloader(self) -> None:
        super()._init_dataloader()
        if not self.config.task_sampling.enable:
            return

        # an episode row's tool, its one env class, names its task (BaseEnv.task_name) from its env args
        extra_infos = list(self.train_dataset.dataframe["extra_info"])
        families = [extra_info["tool_selection"][0] for extra_info in extra_infos]
        env_classes = {family: pkgutil.resolve_name(family) for family in set(families)}
        tasks = [
            env_classes[family].task_name(json.loads(extra_info["env"]))
            for family, extra_info in zip(families, extra_infos, strict=True)
        ]
        task_sampling = self.config.task_sampling
        self.task_sampler = TaskSampler(
            tasks,
            list(self.train_dataset.dataframe["data_source"]),
            families,
            group_size=self.config.actor_rollout_ref.rollout.n,
            adapted_families=list(task_sampling.env_classes),
            decay=float(task_sampling.decay),
            prior_strength=float(task_sampling.prior_strength),
            epsilon=float(task_sampling.epsilon),
            seed=int(task_sampling.seed),
            pool_families=bool(task_sampling.pool_families),
            task_weight_power=float(task_sampling.task_weight_power),
            warm_windows=[dict(spec) for spec in task_sampling.warm_windows],
        )
        # the replay buffer, built before the dataset, hands the sampler the outcome of each group it judges
        self.replay_buffer.record_group = self.task_sampler.record_group
        self.replay_buffer.record_failure = self.task_sampler.record_failure
        logger.info(
            "Task sampling over the %d tasks of %s; the rows of %s drawn uniformly",
            len(self.task_sampler.tasks),
            list(task_sampling.env_classes),
            sorted(set(families) - set(task_sampling.env_classes)),
        )

    def _next_dataloader_batch(self) -> dict:
        if self.task_sampler is None:
            return super()._next_dataloader_batch()

        # rows the task sampler draws, in place of the dataloader's pass over them
        rows = self.task_sampler.draw(self.config.data.gen_batch_size, auto_commit=not self._defer_window_commit)
        return collate_fn([self.train_dataset[row] for row in rows])

    def _prompt_tags(self, batch: TensorDict) -> list[dict]:
        tags = super()._prompt_tags(batch)
        if self.task_sampler is None:
            return tags

        # the task the replay buffer credits the group's outcome to (TaskSampler.record_group)
        extra_infos = tu.get(batch, "extra_info")
        if not isinstance(extra_infos, list):  # one value stored for every row of the batch
            extra_infos = [extra_infos] * len(batch)
        for tag, extra_info in zip(tags, extra_infos, strict=True):
            tag["task"] = self.task_sampler.row_tasks[extra_info["index"]]
            tag["row_index"] = int(extra_info["index"])

        return tags

    def on_step_begin(self) -> None:
        if self.task_sampler is not None:  # a step of the policy ages the tasks' counted outcomes
            self.task_sampler.decay()
        super().on_step_begin()

    def _save_checkpoint(self) -> None:
        # before verl's save, which marks the checkpoint complete last (latest_checkpointed_iteration.txt)
        if self.task_sampler is not None:
            folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, self.TASK_SAMPLER_FILE), "w") as f:
                json.dump(self.task_sampler.state_dict(), f, indent=1)
        super()._save_checkpoint()

    def fit(self, agent_loop_manager: AgentLoopManagerTQ) -> None:
        # on the launch's tracker, which its runner claimed (progress_tracker): the launch's episodes end from here on
        # (its restored groups', its warmup's, its steps'), the first in the window of its first step
        ProgressTracker.begin_launch(self.progress_tracker, self.global_steps + 1)
        super().fit(agent_loop_manager)

    def _load_checkpoint(self) -> None:
        super()._load_checkpoint()
        # the trajectories the checkpoint's transfer queue holds, which an earlier launch's agent loops stored
        items = tq.kv_list(partition_id="train").get("train", {})
        self._restored_keys = {key for key, tag in items.items() if not tag.get("is_prompt", False)}
        self.replay_buffer.restored_keys = self._restored_keys  # one stored before its loop spans were has none

        if self.task_sampler is not None:
            self._load_task_sampler()

    def _load_task_sampler(self) -> None:
        """The task sampler's state: that of the checkpoint resumed from (verl's _load_checkpoint finds its folder), or
        task_sampling.warm_start without one in the checkpoint (a run's first launch with task sampling)."""
        path = None
        if self.global_steps > 0:  # 0 without a checkpoint to resume from
            trainer_config = self.config.trainer
            folder = (
                trainer_config.resume_from_path
                if trainer_config.resume_mode == "resume_path"
                else os.path.join(trainer_config.default_local_dir, f"global_step_{self.global_steps}")
            )
            if os.path.exists(os.path.join(folder, self.TASK_SAMPLER_FILE)):
                path = os.path.join(folder, self.TASK_SAMPLER_FILE)
        if path is None:
            if self.config.task_sampling.warm_start is None:
                if self.global_steps == 0:
                    logger.info("Task sampler starting fresh from prior (step 0, no warm_start)")
                    return
                raise ValueError(
                    f"task_sampling.enable=true starts from the {self.TASK_SAMPLER_FILE} of the checkpoint resumed from "
                    "or from task_sampling.warm_start (python -m pear.trainer.task_sampler): no checkpoint has one and "
                    "warm_start is unset"
                )
            path = self.config.task_sampling.warm_start

        with open(path) as f:
            dropped = self.task_sampler.load_state_dict(json.load(f))
        logger.info("Task sampler state from %s; dropped the counts of %d tasks no adapted row has", path, len(dropped))

    def _reissue_prompt_groups(self, inflight_uids: list[str], items: dict[str, dict], partition_id: str) -> int:
        """Run the sessions that checkpointed in-flight prompt groups had not stored, under the session cap when one is
        set."""
        # a group keeps the sessions it stored and its dispatch step, so the staleness of the sessions still to run is
        # counted from the policy that generated the stored ones; a group already too stale to be trained starts over
        inflight_uid_set = set(inflight_uids)
        stored_keys_by_uid, unwritten_keys = defaultdict(list), []

        for key, tag in items.items():
            uid = key.split("_", 1)[0]
            if not tag.get("is_prompt", False) and uid in inflight_uid_set:
                # a put registers its keys, writes their fields, then sets their tags: a key without its tag was being
                # written when the checkpoint was taken and holds no data, so its session runs again
                if "status" in tag:
                    stored_keys_by_uid[uid].append(key)
                else:
                    unwritten_keys.append(key)
        if unwritten_keys:
            tq.kv_clear(keys=unwritten_keys, partition_id=partition_id)
            logger.info("Dropped %d trajectories the checkpoint caught before their data landed", len(unwritten_keys))

        stale_uids = {
            uid
            for uid in stored_keys_by_uid
            if self.replay_buffer.is_stale(self.global_steps, items[uid]["global_steps"])
        }
        stale_keys = [key for uid in stale_uids for key in stored_keys_by_uid[uid]]
        if stale_keys:
            tq.kv_clear(keys=stale_keys, partition_id=partition_id)

        rollout_n = self.config.actor_rollout_ref.rollout.n
        restored_groups, complete_uids = [], []
        for uid in inflight_uids:
            stored_session_ids = (
                set() if uid in stale_uids else {int(key.split("_")[1]) for key in stored_keys_by_uid[uid]}
            )
            unfinished_session_ids = [
                session_id for session_id in range(rollout_n) if session_id not in stored_session_ids
            ]
            if not unfinished_session_ids:
                complete_uids.append(uid)
            else:
                dispatch_step = items[uid]["global_steps"] if stored_session_ids else self.global_steps
                restored_groups.append(
                    RestoredGroup(
                        uid=uid,
                        dispatch_step=dispatch_step,
                        unfinished_session_ids=unfinished_session_ids,
                        tool_selection=items[uid].get("tool_selection"),
                    )
                )

        # every session was stored before the group's terminal status was written
        if complete_uids:
            tags = [
                {"is_prompt": True, "status": "finished", "global_steps": items[uid]["global_steps"]}
                for uid in complete_uids
            ]
            tq.kv_batch_put(keys=complete_uids, partition_id=partition_id, tags=tags)

        # the success of each session a restored group stored (its reward_extra_info: the reward the replay buffer
        # judges the group by is a looping success's 0 under the repetition penalty): the progress tracker judges the
        # group from all of its sessions where its last one ends, in this launch; the line is a backfill's
        # window_stats(prior_outcomes)
        saved_keys = [
            key for group in restored_groups if group.uid not in stale_uids for key in stored_keys_by_uid[group.uid]
        ]
        restored_outcomes = defaultdict(list)
        if saved_keys:
            data = tq.kv_batch_get(keys=saved_keys, partition_id=partition_id, select_fields=["extra_fields"])
            for key, fields in zip(saved_keys, data.pop("extra_fields").tolist(), strict=True):
                restored_outcomes[key.split("_", 1)[0]].append(bool(fields["reward_extra_info"]["success"]))
        logger.info("RESTORED_OUTCOMES %s", json.dumps(restored_outcomes))
        ProgressTracker.restore_groups(self.progress_tracker, dict(restored_outcomes))

        if self.replay_buffer.max_inflight_sessions is None:
            self._reissue_groups(restored_groups, partition_id)
        elif restored_groups:
            # sent at once, the restored groups' sessions would exceed the cap: the refill sends them first, as room
            # frees up
            tags = [
                {"is_prompt": True, "status": PearReplayBuffer.QUEUED_STATUS, "global_steps": group.dispatch_step}
                for group in restored_groups
            ]
            tq.kv_batch_put(keys=[group.uid for group in restored_groups], partition_id=partition_id, tags=tags)
            self._reissue_queue = restored_groups

        unfinished_session_n = sum(len(group.unfinished_session_ids) for group in restored_groups)
        kept_session_n = len(inflight_uids) * rollout_n - unfinished_session_n
        logger.info(
            "%s %d in-flight prompts with %d sessions to run; kept %d stored sessions, %d groups complete, "
            "%d stale groups restarted",
            "Re-issued" if self.replay_buffer.max_inflight_sessions is None else "Queued",
            len(restored_groups),
            unfinished_session_n,
            kept_session_n,
            len(complete_uids),
            len(stale_uids),
        )

        return len(restored_groups)

    def _add_batch_to_generate(self) -> None:
        # with a session cap the replay buffer keeps the rollout fed while it samples
        if self.replay_buffer.max_inflight_sessions is None:
            super()._add_batch_to_generate()

    def _add_prompts_to_generate(self, num_prompts: int, free_sessions_by_tool: dict[str, int] | None = None) -> int:
        """Fill the room of num_prompts groups' sessions, the queued restored groups' sessions before fresh prompts; a
        group whose row selects a tool without room for its sessions (free_sessions_by_tool, by tool) stays out."""
        rollout_n = self.config.actor_rollout_ref.rollout.n
        free_session_n = num_prompts * rollout_n
        free_sessions_by_tool = dict(free_sessions_by_tool or {})  # what is left of each capped tool's room

        # the restored groups in their order, up to the first that does not fit the room; one whose tool has no room for
        # it keeps its place in the queue
        reissue_groups, queued_groups = [], []
        for index, group in enumerate(self._reissue_queue):
            session_n = len(group.unfinished_session_ids)
            if session_n > free_session_n:
                queued_groups += self._reissue_queue[index:]
                break
            if self._take_tool_room(free_sessions_by_tool, group.tool_selection, session_n):
                reissue_groups.append(group)
                free_session_n -= session_n
            else:
                queued_groups.append(group)

        self._reissue_queue = queued_groups
        if reissue_groups:
            self._reissue_groups(reissue_groups)
        if free_session_n < rollout_n:
            return len(reissue_groups)

        if not free_sessions_by_tool:
            batch = self._next_train_batch(free_session_n // rollout_n)
            return len(reissue_groups) + self._submit_batch_to_rollout(batch)

        # fresh prompts one at a time in exact sampler order: if the next prompt's tool has no room, hold it at the
        # head of the line and stop refilling instead of dropping it and letting uncapped tools steal its slot.
        # Warm-window draws only commit when actually dispatched so a held prompt never burns a slot before launch.
        rows = []
        self._defer_window_commit = True
        try:
            while free_session_n >= rollout_n:
                if self._next_prompt is None:
                    self._next_prompt = self._fetch_one_gen_batch()
                if not self._take_tool_room(
                    free_sessions_by_tool, self._tool_selections(self._next_prompt)[0], rollout_n
                ):
                    break
                if self.task_sampler is not None:
                    extra_info = tu.get(self._next_prompt, "extra_info")
                    row_index = extra_info[0]["index"] if isinstance(extra_info, list) else extra_info["index"]
                    self.task_sampler.commit_window_row(int(row_index))
                rows.append(self._next_prompt)
                self._next_prompt = None
                free_session_n -= rollout_n
        finally:
            self._defer_window_commit = False

        if not rows:
            return len(reissue_groups)

        return len(reissue_groups) + self._submit_batch_to_rollout(self._stamped_batch(rows))

    def _val_metrics_update(
        self,
        data_sources: list[str],
        sample_uids: list[str],
        reward_extra_infos_dict: dict[str, list],
        sample_turns: list[int],
        expected_acc_counts: dict[tuple[str, str], int] | None = None,
    ) -> dict[str, float]:
        """verl's validation metrics with the episodes' successes by data source (the rows' data_source) and over all,
        as counts and rates (val-success/<source>/{episodes,successes,rate}), and the episodes lost to a failed session,
        which none of them counts (val-success/lost_episodes)."""
        metrics = super()._val_metrics_update(
            data_sources, sample_uids, reward_extra_infos_dict, sample_turns, expected_acc_counts=expected_acc_counts
        )

        # a finished episode's success (PearAgentLoop.run's reward_extra_info), by its row's data source
        successes_by_source = defaultdict(list)
        for data_source, success in zip(data_sources, reward_extra_infos_dict["success"], strict=True):
            successes_by_source[str(data_source)].append(float(success))
        if data_sources:  # none when every session failed: lost_episodes alone tells it
            successes_by_source["all"] = [s for successes in successes_by_source.values() for s in successes]

        summary = {}
        for source, successes in successes_by_source.items():
            summary[f"val-success/{source}/episodes"] = len(successes)
            summary[f"val-success/{source}/successes"] = int(sum(successes))
            summary[f"val-success/{source}/rate"] = sum(successes) / len(successes)
        summary["val-success/lost_episodes"] = sum(expected_acc_counts.values()) - len(data_sources)
        logger.info("Validation at step %d: %s", self.global_steps, summary)

        return {**metrics, **summary}

    def _compute_metrics(
        self, batch: KVBatchMeta, metrics: dict, timing_raw: dict, global_steps: int, epoch: int
    ) -> None:
        """verl's metrics of the step with PEAR's: the rollout of the episodes that ended since the previous step was
        logged, as the progress panel counts them, with their grounding and movement (rollout/*,
        pear.monitor.rollout_window.window_stats), the generation per assistant turn of the batch's trajectories
        (turn_token_metrics), the run's nodes (training/nnodes) and with task_sampling the task sampler's
        (task_sampling/*, TaskSampler.metrics)."""
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)

        # the step's window ends here: an episode that ends from now on is the next step's
        stats = ProgressTracker.close_step(self.progress_tracker, global_steps)
        metrics.update(
            {
                "rollout/episodes_done": stats["finished"],
                "rollout/success": stats["success"],
                "rollout/judged_groups": stats["judged"],
                "rollout/kept_groups": stats["accept_groups"],
                "rollout/all_fail_groups": stats["zero"],
                "rollout/all_pass_groups": stats["one"],
            }
        )
        if stats["finished"]:
            metrics["rollout/success_rate"] = stats["success"] / stats["finished"]
        # every reason an episode ends by, at 0 when none of the step's episodes ended by it
        for reason, count in {**{reason.value: 0 for reason in EndReason}, **stats["end_reason"]}.items():
            metrics[f"rollout/end_reason/{reason}"] = count
        # the episodes whose frames file the storage refused (FRAMES_WRITE_FAILED in the log): 0 while it keeps them
        metrics["rollout/frames_write_failures"] = stats["frames_write_failures"]
        # the groups whose start their env refused (INVALID_START in the log), which the replay buffer dropped for
        # others (among training/rollout_failure/evicted_samples): 0 while every start is played
        metrics["rollout/invalid_starts"] = stats["invalid_starts"]
        # the grounding in the turns' thinking and the actions' movement (rollout/grounding/*, rollout/move/*), over
        # every env class and each of the tool config's (by_env/<class>/, with its counts), each env class's turns
        # whose thinking was closed at its tool's cap (rollout/think_cap/by_env/<class>/) and its loops
        # (rollout/repetition/by_env/<class>/), each ratio left out when the window has no turn or action it reads;
        # an episode's turns and actions count whole in the step where it ended, so behind a per-policy-version
        # analysis, its failures most (pear.monitor.behavior)
        metrics.update(stats["behavior"])

        # the batch's trajectories, without its padding rows (verl's copies of one of them)
        keys = [key for key, tag in zip(batch.keys, batch.tags, strict=True) if not tag.get("is_padding", False)]
        data = tq.kv_batch_get(keys=keys, partition_id=batch.partition_id, select_fields=["extra_fields"])
        extra_fields = data.pop("extra_fields").tolist()
        # a trajectory this launch restored from its checkpoint may come from an agent loop that did not count its
        # turns' tokens; every other carries them
        missing_keys = [key for key, fields in zip(keys, extra_fields, strict=True) if "turn_tokens" not in fields]
        unrestored_keys = [key for key in missing_keys if key not in self._restored_keys]
        if unrestored_keys:
            raise ValueError(
                f"{len(unrestored_keys)} trajectories of the batch carry no turn_tokens and were not restored from the "
                f"checkpoint: {unrestored_keys[: self.ERROR_KEY_LIMIT]}"
            )
        if missing_keys:
            logger.warning(
                "%d of the batch's %d trajectories, restored from the checkpoint, carry no turn_tokens: the generation "
                "metrics leave them out",
                len(missing_keys),
                len(keys),
            )
        turn_tokens = [fields["turn_tokens"] for fields in extra_fields if "turn_tokens" in fields]
        if turn_tokens:
            metrics.update(self.turn_token_metrics(turn_tokens))

        # a series of runs resumed on another number of nodes shows where it changed
        metrics["training/nnodes"] = self.config.trainer.nnodes
        if self.task_sampler is not None:
            metrics.update(self.task_sampler.metrics())

    @staticmethod
    def turn_token_metrics(turn_tokens: list[dict[str, list[int]]]) -> dict[str, float]:
        """The generation of a batch's trajectories, from the turn_tokens of each (PearAgentLoop.run): the generated and
        the thinking tokens of an assistant turn, mean and median over the batch's turns; the thinking of the first
        turns and of the later ones; the share of the turns that never closed their thinking, every token of which
        counts as thinking (one the agent loop's THINK_CLOSE closed is closed); and the assistant turns of a
        trajectory."""
        generated = np.array([n for tokens in turn_tokens for n in tokens["generated"]])
        thinking = np.array([n for tokens in turn_tokens for n in tokens["thinking"]])
        later_thinking = [n for tokens in turn_tokens for n in tokens["thinking"][1:]]
        metrics = {
            "training/turn_tokens/generated/mean": float(generated.mean()),
            "training/turn_tokens/generated/median": float(np.median(generated)),
            "training/turn_tokens/thinking/mean": float(thinking.mean()),
            "training/turn_tokens/thinking/median": float(np.median(thinking)),
            "training/turn_tokens/thinking/first_turn/mean": float(
                np.mean([tokens["thinking"][0] for tokens in turn_tokens])
            ),
            "training/turn_tokens/thinking/unclosed_frac": float((thinking == generated).mean()),
            "training/assistant_turns/mean": float(np.mean([len(tokens["generated"]) for tokens in turn_tokens])),
        }
        if later_thinking:  # none in a batch of one-turn episodes
            metrics["training/turn_tokens/thinking/later_turns/mean"] = float(np.mean(later_thinking))

        return metrics

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        batch = super()._compute_advantage(batch, metrics)
        if float(self.config.repetition_penalty) > 0.0:
            self._penalize_loops(batch, metrics)

        return batch

    def _penalize_loops(self, batch: KVBatchMeta, metrics: dict) -> None:
        """The repetition penalty (repetition_penalty: a) on the advantages GRPO gave the batch in the transfer queue,
        from the rewards of 0 its looping trajectories have (PearReplayBuffer._fail_loops). Of a trajectory with loop
        spans (its extra_fields' loop_spans, each loop from its onset to its end: PearAgentLoop), its first loop (by its
        onset) is the decision the penalty judges: the generated tokens of [onset - W, onset + W) (W: LOOP_ONSET_WINDOW,
        the window cut at the loop's end) get the advantage -a (its window), and every generated token after the window,
        to the response's end, leaves the loss (cut): the rest of the loop, its exit, the later turns and their loops,
        so that neither staying in the loop nor leaving it gets credit. A cut token gets the advantage 0 and is out of
        response_mask and loss_mask, so that neither the loss nor its token-mean's count of the mini-batch's tokens
        takes it. The tokens before the window, the way into the loop, keep GRPO's advantage, a looping episode's that
        of a failure. The rows with a span, the window tokens and the cut tokens go to rollout/repetition/*. A
        trajectory a checkpoint's transfer queue held may come from an agent loop that recorded no loop spans: it has
        none."""
        penalty = float(self.config.repetition_penalty)
        rows = [(key, tag) for key, tag in zip(batch.keys, batch.tags, strict=True) if not tag.get("is_padding", False)]
        data = tq.kv_batch_get(
            keys=[key for key, _ in rows], partition_id=batch.partition_id, select_fields=["extra_fields"]
        )
        spans = {}  # by key: its loop spans
        for (key, _), fields in zip(rows, data.pop("extra_fields").tolist(), strict=True):
            if "loop_spans" not in fields and key in self._restored_keys:
                continue
            if fields["loop_spans"]:
                spans[key] = fields["loop_spans"]

        window_n = cut_n = 0
        if spans:
            keys = list(spans)
            fields = ["advantages", "response_mask", "loss_mask"]
            data = tq.kv_batch_get(keys=keys, partition_id=batch.partition_id, select_fields=fields)
            advantages, response_masks, loss_masks = (list(data[field].unbind()) for field in fields)
            for row, key in enumerate(keys):
                key_spans = spans[key]
                generated = response_masks[row].bool()
                for start, end in key_spans:
                    if not 0 <= start < end <= len(generated):
                        raise ValueError(f"{key}'s loop span [{start}, {end}) is not in its {len(generated)} tokens")
                onset, end = min(key_spans)  # the first loop
                window_end = min(onset + LOOP_ONSET_WINDOW, end)
                # of the generated tokens alone (a turn's injected THINK_CLOSE and the observations are none)
                window, cut = torch.zeros_like(generated), generated.clone()
                window[max(onset - LOOP_ONSET_WINDOW, 0) : window_end] = True
                window &= generated
                cut[:window_end] = False
                trained = generated & ~cut  # the tokens the loss takes
                penalized = torch.full_like(advantages[row], -penalty)
                kept = torch.where(trained, advantages[row], torch.zeros_like(advantages[row]))
                advantages[row] = torch.where(window, penalized, kept)
                response_masks[row] = response_masks[row] * trained
                loss_masks[row] = loss_masks[row] * trained
                window_n += int(window.sum())
                cut_n += int(cut.sum())
            output = {
                field: torch.nested.as_nested_tensor(values, layout=torch.jagged)
                for field, values in zip(fields, (advantages, response_masks, loss_masks), strict=True)
            }
            tq.kv_batch_put(keys=keys, partition_id=batch.partition_id, fields=TensorDict(output, batch_size=len(keys)))

        metrics["rollout/repetition/penalized_rows"] = len(spans)
        metrics["rollout/repetition/window_tokens"] = window_n
        metrics["rollout/repetition/cut_tokens"] = cut_n

    def _shape_scores(self, data: DataProto, batch_keys: list[str], metrics: dict) -> None:
        """The length bonus of each group's successes (length_bonus: λ), in the rewards GRPO's advantages take.
        When length_bonus_floor == 0 (symmetric): a success of L generated tokens gets
        1 + λ (0.5 - (L - Lmin) / (Lmax - Lmin)), in [1 - λ/2, 1 + λ/2], when the group has two successes or more of
        different lengths. When length_bonus_floor > 0 (one-sided dead-zone penalty): any success with L <= floor keeps
        reward 1.0 untouched; only successes above floor are penalized via 1 - λ (max(L, floor) - floor) /
        (Lmax - floor), in [1 - λ, 1]. A failure's reward stays 0, and so does every success metric."""
        length_bonus = float(self.config.length_bonus)
        if length_bonus == 0.0:
            return
        floor = float(self.config.get("length_bonus_floor", 0.0))

        # one trajectory per session: the agent loop's single output
        sessions = [key.rsplit("_", 1)[0] for key in batch_keys]
        if len(set(sessions)) != len(sessions):
            raise ValueError("the length bonus takes one trajectory per session; a session of the batch has several")
        # a reward is the episode's success (PearAgentLoop.run), on its last response token; a looping one's 0 under the
        # repetition penalty
        rm_scores = data.batch["rm_scores"]
        successes = rm_scores.sum(dim=-1)
        if not torch.all((successes == 0.0) | (successes == 1.0)):
            raise ValueError("the length bonus shapes rewards of 0 or 1: a reward of the batch is neither")
        lengths = data.batch["response_mask"].sum(dim=-1).double()
        uids = data.non_tensor_batch["uid"]

        rewards = successes.clone()
        bonuses = []
        for uid in sorted(set(uids)):
            rows = torch.from_numpy(np.flatnonzero(uids == uid))
            rows = rows[successes[rows] == 1.0]
            if len(rows) < 2:
                continue
            if floor > 0.0:
                effective = lengths[rows].clamp(min=floor)
                shortest, longest = effective.min(), effective.max()
                if shortest == longest:
                    continue
                bonus = -length_bonus * (effective - floor) / (longest - floor)
            else:
                shortest, longest = lengths[rows].min(), lengths[rows].max()
                if shortest == longest:
                    continue
                bonus = length_bonus * (0.5 - (lengths[rows] - shortest) / (longest - shortest))
            rewards[rows] = (1.0 + bonus).to(rewards.dtype)
            bonuses.append(bonus)

        # a success's rm_scores row is 1 on one token: the row times its reward; a failure's stays 0
        data.batch["token_level_scores"] = rm_scores * rewards.unsqueeze(-1)
        applied = torch.cat(bonuses) if bonuses else torch.zeros(1, dtype=torch.float64)
        metrics.update(
            {
                "rollout/length_bonus/mean": float(applied.mean()),
                "rollout/length_bonus/min": float(applied.min()),
                "rollout/length_bonus/max": float(applied.max()),
                "rollout/length_bonus/groups": len(bonuses),
            }
        )

    def _reissue_groups(self, restored_groups: list[RestoredGroup], partition_id: str = "train") -> None:
        """Dispatch the sessions restored prompt groups have yet to run, one batch per dispatch step."""
        for dispatch_step in sorted({group.dispatch_step for group in restored_groups}):
            step_groups = [group for group in restored_groups if group.dispatch_step == dispatch_step]
            uids = [group.uid for group in step_groups]
            batch = tq.kv_batch_get(keys=uids, partition_id=partition_id)
            # the batch's step tags the trajectories it produces: the new sessions join the stored ones under it
            tu.assign_non_tensor_data(batch, "global_steps", dispatch_step)
            tu.assign_non_tensor_stack(
                batch, "__unfinished_session_ids__", [group.unfinished_session_ids for group in step_groups]
            )

            tags = [{"is_prompt": True, "status": "pending", "global_steps": dispatch_step} for _ in uids]
            tq.kv_batch_put(keys=uids, partition_id=partition_id, tags=tags)
            self.agent_loop_manager.generate_sequences(batch)


class PearTrainer(PearTrainerMixin, PPOTrainerSeparateAsync):
    """verl's separate-async trainer under session caps: the actor on the trainer machines, standalone replicas on the
    rollout machines."""

    def _setup(self) -> None:
        # next to hybrid replicas the standalone ranks follow theirs, which the training worker group sets
        if self._enable_hybrid_replicas:
            super()._setup()
            return

        # without them the standalone servers start while the training engines initialize (on nodes of another role)
        with ThreadPoolExecutor(max_workers=1) as executor:
            self._standalone_server_manager_future = executor.submit(
                LLMServerManager.create, config=self._standalone_config(), start_rank=0
            )
            super()._setup()

    def _create_standalone_server_manager(self) -> LLMServerManager:
        if self._enable_hybrid_replicas:
            return super()._create_standalone_server_manager()

        return self._standalone_server_manager_future.result()


class PearColocateTrainer(PearTrainerMixin, PPOTrainerColocateAsync):
    """verl's colocate-async trainer under session caps: the replicas generate on the actor's GPUs (hybrid replicas)
    until a batch is ready, then lend the memory of their KV cache to the actor's update and take its weights in place.
    Its phases are timed and logged as the trainer's own (verl's trainer_base.marked_timer).

    A sleep, verl's way to free a colocated replica, would discard the rollout kernels' device state with the weights
    (pear/rollout/config.py): the replicas keep their weights, that state and their CUDA graphs on the GPUs and release
    their KV cache alone."""

    def __init__(self, config: DictConfig) -> None:
        rollout = config.actor_rollout_ref.rollout
        if not config.actor_rollout_ref.hybrid_engine or rollout.free_cache_engine or not rollout.enable_sleep_mode:
            raise ValueError(
                "trainer.v1.trainer_mode=colocate_async runs the replicas on the actor's GPUs "
                "(actor_rollout_ref.hybrid_engine=true) and releases their KV cache alone, through vLLM's CuMem "
                "allocator (rollout.enable_sleep_mode=true, rollout.free_cache_engine=false)"
            )

        super().__init__(config)

    def _load_checkpoint(self) -> None:
        # a resumed run loads the actor's state here, beside the replicas' KV cache (with its AdamW moments on the GPUs
        # these alone fill them; a fresh run's appear in its first update, with the KV cache released): the load runs
        # with the KV cache released too, and the init's sync (on_init_end) gives it back
        self.checkpoint_manager.abort_replicas()
        self.checkpoint_manager.release_kv_cache_replicas()
        super()._load_checkpoint()

    def on_init_end(self) -> None:
        super().on_init_end()
        self.checkpoint_manager.resume_kv_cache_replicas()
        self.checkpoint_manager.resume_generation_replicas()

    def on_sample_end(self) -> None:
        # partial rollout: the interrupted requests wait at the replicas' gates and resume on the new weights
        with marked_timer("abort_generation", self.timing_raw, color="red"):
            self.checkpoint_manager.abort_replicas()
        with marked_timer("release_kv_cache", self.timing_raw, color="red"):
            self.checkpoint_manager.release_kv_cache_replicas()
        if self.curr_step_profile:
            self._stop_rollout_profiling()

    def on_step_end(self) -> None:
        # into the replicas' weights in place, from each GPU's actor rank to its replica rank over CUDA IPC
        with marked_timer("update_weights", self.timing_raw, color="red"):
            self.checkpoint_manager.update_weights(self.global_steps)
        with marked_timer("resume_kv_cache", self.timing_raw, color="red"):
            self.checkpoint_manager.resume_kv_cache_replicas()
        with marked_timer("resume_generation", self.timing_raw, color="red"):
            self.checkpoint_manager.resume_generation_replicas()
