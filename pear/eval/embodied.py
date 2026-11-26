import json
import os
import time
from collections import Counter, defaultdict
from copy import deepcopy
from typing import Any

import hydra
import numpy as np
import ray
import torch
import transfer_queue as tq
from omegaconf import DictConfig

from pear.monitor.driver_log import STEP_PHASE
from pear.monitor.progress_tracker import ProgressTracker
from pear.trainer.config import RunConfig
from pear.trainer.replay_buffer import PearReplayBuffer
from pear.trainer.runner import PearTaskRunner
from pear.trainer.trainer import SessionCapMixin
from verl.experimental.reward_loop import RewardLoopManager
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.v1 import AgentLoopManagerTQ
from verl.trainer.ppo.v1.trainer_base import PPOTrainer, marked_timer
from verl.utils import tensordict_utils as tu
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerManager


class EvaluationReplayBuffer(PearReplayBuffer):
    """PEAR's replay buffer for an evaluation's one pass over its episodes: a group that failed is handed over as a
    finished one is, with the trajectories it stored (none for a start its env refused), where training's buffer
    evicts it for a replacement the single pass never submits, and the evaluation would wait for it without end. It
    keeps the uids of the groups its last sample handed over, and which of them failed."""

    def __init__(self, **replay_buffer_kwargs) -> None:
        super().__init__(loop_penalty=False, **replay_buffer_kwargs)  # an evaluation trains on nothing
        self.sampled_uids: list[str] = []  # the groups of the last sample
        self.failed_uids: set[str] = set()  # those of them that failed

    def _terminal_eviction_reasons(self, global_steps: int, partition_id: str):
        stale_uids, dapo_uids, _failed_uids, dapo_counts = super()._terminal_eviction_reasons(
            global_steps, partition_id
        )
        return stale_uids, dapo_uids, set(), dapo_counts

    def _select_prompt_uids(
        self, partition_id: str, sampleable_keys: set[str], batch_size: int
    ) -> tuple[list[str], dict[str, dict], dict[str, int]]:
        selected = super()._select_prompt_uids(partition_id, sampleable_keys, batch_size)
        self.sampled_uids = list(selected[0])
        self.failed_uids = set(self.sampled_uids) & self.failure_keys[partition_id]
        return selected


class EmbodiedEvaluationTrainer(SessionCapMixin, PPOTrainer):
    """The training rollout on a policy's episodes, every finished group recorded instead of trained on, and every
    session whose start its env refused (InvalidStart) recorded as refused."""

    LOAD_FORMAT = "auto"  # vLLM reads the policy's safetensors from the model path
    # for the report of a refused start to reach the launch's tracker after its group's failure is published (its
    # sessions report it as they fail, before the group's status is written): a failed group still unreported then
    # failed for another reason, which ends the evaluation
    REFUSAL_REPORT_WAIT_S = 60.0
    REFUSAL_POLL_S = 1.0

    def _setup(self) -> None:
        # the separate-async trainer's standalone replicas and nothing of the training side: the replicas load the
        # policy from the model path, the replay buffer (SessionCapMixin's) caps and refills the sessions as in training
        self._init_tokenizer()
        self._init_dataloader()
        self.global_steps = int(self.config.trainer.eval_step)
        # by uid, the data source and env arguments of every group submitted: a refused start's record has no episode
        self.episode_rows: dict[str, tuple[str, dict[str, Any]]] = {}
        self.reward_loop_manager = RewardLoopManager(config=self.config, rm_resource_pool=None)

        config = deepcopy(self.config)
        # verl's default "dummy" leaves random weights for the trainer's first sync, and no trainer syncs here
        config.actor_rollout_ref.rollout.load_format = self.LOAD_FORMAT
        memory = config.actor_rollout_ref.rollout.get("standalone_gpu_memory_utilization")
        if memory is not None:
            config.actor_rollout_ref.rollout.gpu_memory_utilization = memory
        self.server_manager = LLMServerManager.create(config=config)

    def _replay_buffer_class(self, sampler_cls: type) -> type[PearReplayBuffer]:
        super()._replay_buffer_class(sampler_cls)  # refuses a custom sampler
        return EvaluationReplayBuffer

    def get_llm_client(self) -> FullyAsyncLLMServerClient:
        return self.server_manager.get_client(client_cls=FullyAsyncLLMServerClient)

    def fit(self, agent_loop_manager: AgentLoopManagerTQ) -> None:
        # on the evaluation's own progress tracker, which its runner claimed (progress_tracker): its episodes, which no
        # training's tracker counts, in the window of its one step, which the progress panel shows
        ProgressTracker.begin_launch(self.progress_tracker, self.global_steps)
        # an evaluation is one step, eval_step, which its driver log tells as a training tells its steps: by the
        # step's phase line, which the progress panel counts
        with marked_timer(STEP_PHASE, {}):
            self.agent_loop_manager = agent_loop_manager
            self.train_dataloader_it = iter(self.train_dataloader)
            self.next_episode = None  # the episode the refill submits next, held while its tool has no room

            output_dir = self.config.trainer.validation_data_dir
            records_path = os.path.join(output_dir, f"eval_{self.global_steps}.jsonl")
            summary_path = os.path.join(output_dir, f"eval_{self.global_steps}_summary.json")
            os.makedirs(output_dir, exist_ok=True)
            # the summary stands for an evaluation that recorded every episode: an earlier evaluation's is removed first
            if os.path.exists(summary_path):
                os.remove(summary_path)

            records = []
            with open(records_path, "w") as records_file:
                # a group at a time, while the cap keeps the replicas refilled: its records are in the file as soon as
                # the replay buffer hands it over, so an evaluation that is ended early keeps the episodes it finished.
                # A failed group is handed over too (EvaluationReplayBuffer), with a refused record for each of its
                # sessions that stored no trajectory
                for _ in range(len(self.train_dataset)):
                    batch = self.replay_buffer.sample(
                        global_steps=self.global_steps, partition_id="train", batch_size=1
                    )[0]
                    [uid] = self.replay_buffer.sampled_uids
                    group_records = self._records(batch) if batch.keys else []
                    if uid in self.replay_buffer.failed_uids:
                        group_records += self._refused_records(
                            uid, self.config.actor_rollout_ref.rollout.n - len(group_records)
                        )
                    records_file.writelines(json.dumps(record, default=self.to_json) + "\n" for record in group_records)
                    records_file.flush()
                    records.extend(group_records)
                    if batch.keys:
                        tq.kv_clear(keys=batch.keys, partition_id=batch.partition_id)

            summary = self.summarize(self.global_steps, records)
            with open(summary_path, "w") as summary_file:
                json.dump(summary, summary_file, indent=1)
            print(json.dumps(summary))

    def on_step_end(self) -> None:
        return

    def on_sample_end(self) -> None:
        return

    def _add_prompts_to_generate(self, num_prompts: int, free_sessions_by_tool: dict[str, int] | None = None) -> int:
        # one pass over the episodes in order: once they run out the refill submits nothing and the replay buffer only
        # samples; an episode whose tool has no room for its sessions (free_sessions_by_tool, the buffer's caps by
        # tool) waits for the next refill, where training's refill skips it to a later pass of the dataloader
        rollout_n = self.config.actor_rollout_ref.rollout.n
        free_sessions_by_tool = dict(free_sessions_by_tool or {})  # what is left of each capped tool's room
        episodes = []

        while len(episodes) < num_prompts:
            if self.next_episode is None:
                try:
                    self.next_episode = self._fetch_one_gen_batch()
                except StopIteration:
                    break
            if not self._take_tool_room(free_sessions_by_tool, self._tool_selections(self.next_episode)[0], rollout_n):
                break
            episodes.append(self.next_episode)
            self.next_episode = None

        if not episodes:
            return 0

        for episode in episodes:  # a row each (data.train_batch_size 1)
            [uid], [data_source], [extra_info] = (
                episode["uid"],
                tu.get(episode, "data_source"),
                tu.get(episode, "extra_info"),
            )
            self.episode_rows[uid] = (str(data_source), json.loads(extra_info["env"]))

        return self._submit_batch_to_rollout(self._stamped_batch(episodes))

    def _next_dataloader_batch(self) -> dict:
        return next(self.train_dataloader_it)  # StopIteration at the end: no second pass, unlike training

    def _refused_records(self, uid: str, session_n: int) -> list[dict[str, Any]]:
        """The records of the ``session_n`` sessions of the failed group ``uid`` that stored no trajectory, once its env
        refused their start (InvalidStart): each the group's data source and env arguments with ``refused`` set, no
        episode and no score. The sessions report a refused start to the launch's tracker (its start_refused),
        waited for up to REFUSAL_REPORT_WAIT_S; a group that failed otherwise ends the
        evaluation."""
        deadline = time.monotonic() + self.REFUSAL_REPORT_WAIT_S
        while not ProgressTracker.call(self.progress_tracker, "start_refused", uid):
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"the group {uid} of {self.episode_rows[uid][1]} failed, and its env refused no start of it "
                    "(InvalidStart): the log has its sessions' errors"
                )
            time.sleep(self.REFUSAL_POLL_S)

        data_source, env = self.episode_rows[uid]
        return [
            {"step": self.global_steps, "uid": uid, "data_source": data_source, "refused": True, "env": env}
            for _ in range(session_n)
        ]

    def _records(self, batch: tq.KVBatchMeta) -> list[dict[str, Any]]:
        texts = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["prompts", "responses"]
        )
        pad = self.tokenizer.pad_token_id
        inputs = self.tokenizer.batch_decode(self.dense(texts["prompts"], pad), skip_special_tokens=True)
        outputs = self.tokenizer.batch_decode(self.dense(texts["responses"], pad), skip_special_tokens=True)

        # non-tensor columns come back as a LinkedList, a NonTensorStack or a numpy array depending on the backend
        fields = ["uid", "rm_scores", "num_turns", "data_source", "extra_fields"]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)

        return self.assemble(
            self.global_steps,
            list(data["uid"]),
            self.dense(data["rm_scores"], 0).sum(dim=1).tolist(),
            list(data["num_turns"]),
            list(data["data_source"]),
            list(data["extra_fields"]),
            inputs,
            outputs,
        )

    @staticmethod
    def dense(column: torch.Tensor, padding: int) -> torch.Tensor:
        """A tensor column of the transfer queue as one tensor: jagged when its rows differ in length, stacked when
        not."""
        return column.to_padded_tensor(padding) if column.is_nested else column

    @staticmethod
    def assemble(
        step: int,
        uids: list[str],
        scores: list[float],
        turns: list[int],
        sources: list[str],
        extras: list[dict[str, Any]],
        inputs: list[str],
        outputs: list[str],
    ) -> list[dict[str, Any]]:
        """One record per trajectory from the transfer queue's columns."""
        return [
            {
                "step": step,
                "uid": uid,
                "data_source": source,
                "score": score,
                "num_turns": int(turn),
                "extra_fields": extra,
                "input": text_in,
                "output": text_out,
            }
            for uid, score, turn, source, extra, text_in, text_out in zip(
                uids, scores, turns, sources, extras, inputs, outputs, strict=True
            )
        ]

    @staticmethod
    def summarize(step: int, records: list[dict[str, Any]]) -> dict[str, Any]:
        """The mean score of the episodes, overall and per data source, and apart from them the sessions whose start
        their env refused (``refused`` records), overall and per data source."""
        scores = defaultdict(list)
        refused = Counter()
        for record in records:
            if "refused" in record:
                refused[record["data_source"]] += 1
            else:
                scores[record["data_source"]].append(record["score"])

        return {
            "step": step,
            "episodes": sum(len(s) for s in scores.values()),
            "score": float(np.mean([score for s in scores.values() for score in s])),
            "by_data_source": {
                source: {"episodes": len(s), "score": float(np.mean(s))} for source, s in sorted(scores.items())
            },
            "refused": sum(refused.values()),
            "refused_by_data_source": dict(sorted(refused.items())),
        }

    @staticmethod
    def to_json(value: Any) -> Any:
        """JSON for what the transfer queue hands back: numpy and torch values."""
        return value.tolist() if hasattr(value, "tolist") else str(value)


@ray.remote
class EmbodiedEvaluationRunner(PearTaskRunner):
    """The runner of an evaluation: the evaluation trainer, and no distillation teacher."""

    def build_trainer(self, config: DictConfig) -> PPOTrainer:
        return EmbodiedEvaluationTrainer(config=config)

    def teacher_client(self, trainer: PPOTrainer) -> None:
        return None


class EmbodiedEvaluation:
    """An evaluation from its composed config: verl's launch with the evaluation's runner."""

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    def run(self) -> None:
        # an evaluation's episodes run their loops out, as the policy would (pear/configs/base.yaml)
        if self.config.loop_stop:
            raise ValueError("loop_stop=true is a training's: an evaluation's episodes run their loops out")
        RunConfig(self.config).prepare()

        # without the two checks of a training (pear/trainer/main.py): validate_config checks the actor's batch sizes
        # and losses, and an evaluation has no actor; auto_set_device changes trainer.device only on a machine whose
        # accelerator is not the configured one
        run_ppo(self.config, task_runner_class=EmbodiedEvaluationRunner)


@hydra.main(config_path="../configs", config_name="embodied", version_base=None)
def main(config: DictConfig) -> None:
    EmbodiedEvaluation(config).run()


if __name__ == "__main__":
    main()
