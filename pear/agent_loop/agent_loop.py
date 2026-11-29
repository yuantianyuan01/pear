from __future__ import annotations

import datetime
import hashlib
import io
import json
import os
import re
import time
import zipfile
from typing import Any

import numpy as np
from ray.exceptions import ActorDiedError
from vllm.v1.engine.exceptions import EngineDeadError

from pear.agent_loop.episode import EndReason, Episode
from pear.agent_loop.protocol import InvalidAction
from pear.agent_loop.repetition import loop_spans
from pear.agent_loop.tool_parser import NoToolCall
from pear.monitor.behavior import is_one_arm, move, top_token_density, top_word_density, turn_coords
from pear.monitor.progress_tracker import ProgressTracker
from pear.sim.env import EpisodeLost, InvalidStart
from pear.utils.file_utils import append_line
from pear.utils.logging_utils import get_logger
from pear.utils.system_utils import host_pid
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.utils.profiler import simple_timer
from verl.utils.tokenizer.continuous_token import MergeResult

logger = get_logger(__name__)


# Registered by pear/agent_loop/config.yaml (name + _target_): verl keeps that whole entry in its registry; a
# code registration would overwrite it with a bare _target_ the moment this module is imported.
class PearAgentLoop(ToolAgentLoop):
    """``ToolAgentLoop`` with the environment family's turn structure (observations as user turns, chunked episodes)."""

    LOG_TAIL_CHARS = 300  # of the answer, logged when it has no usable json block
    # restarts of a trajectory whose environment state was lost (its environment process crashed): a third lost run
    # in a row fails the trajectory (and so its group)
    MAX_RESTARTS = 2
    # under the run directory: the trajectory dump, a JSON line per dumped episode in episodes-<host>-<pid>.jsonl
    DUMP_DIR_NAME = "trajectories"
    # under the run directory: every episode's frames file (episode_frames), <UTC hour of its end>/<episode uid>.zip
    FRAMES_DIR_NAME = "frames"
    FRAMES_HOUR_FORMAT = "%Y%m%dT%HZ"  # a directory per hour: ~2800 files of a 1700-episode step every ~40 min
    # how a frames file stores each frame: JPEG at quality 90 without chroma subsampling (pear/configs/base.yaml says
    # why); a frame of another mode than RGB or L is no JPEG and fails its trajectory
    FRAME_FORMAT, FRAME_SUFFIX, FRAME_OPTIONS = "JPEG", "jpg", {"quality": 90, "subsampling": 0}
    # the label of a frame in its observation, which names its camera (EnvironmentTool._observation)
    CAMERA_LABEL = re.compile(r"\[(.+)\]")
    # the color codes around the server's title in the first line of a RayTaskError's message
    RAY_COLOR = re.compile(r"\x1b\[\d+m")
    # what closes the thinking of a turn at its tool's cap (turn_think_cap): a thinking budget's closing sentence, then
    # {think_end} (the family's THINK_END) between newlines, as the chat template puts it before an answer, then the
    # opening of the protocol's json block (JsonBlockProtocol), so that the answer starts inside it: the model writes
    # the action and the closing fence, and the parse of the whole turn reads the three as one block
    THINK_CLOSE = (
        "\n\nConsidering the limited time, I have to give the action based on the thinking so far now.\n{think_end}\n\n"
        "```json\n"
    )
    # under loop_stop (pear/configs/base.yaml), the generated tokens of a turn's call at most, after each of which that
    # reached it the turn's tokens so far are checked for a loop. A continuation's prompt is the last one's with its
    # tokens: its prefix cache hits up to its last full block (784 tokens on linear-attention replicas, the recurrent
    # state kept at the block boundaries), so each costs a prefill of up to a block. A run (LOOP_RUN_TOKENS) is found at
    # the first check 64 tokens after its onset; at 1024 an episode ends 64 to 1088 tokens after its loop's onset, which
    # without the stop ran a median 78.7k tokens, and a turn under 1024 tokens (a typical turn) is one call
    LOOP_CHECK_TOKENS = 1024

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # the trajectory's state (one loop instance per trajectory)
        self.tool = None  # the environment its row selects (run): one of the run's tools, a family's each, by env class
        self.response_budget: int | None = None  # the trajectory's response tokens (run): its tool's, else the run's
        # the thinking tokens a turn may generate before THINK_CLOSE closes it, the answer's tokens after the close and
        # THINK_CLOSE's tokens (run): its tool's turn_think_cap and turn_answer_allowance, all None for a tool without
        self.think_cap: int | None = None
        self.answer_allowance: int | None = None
        self.think_close_ids: list[int] | None = None
        # whether the episode ends at its first loop (run): loop_stop, a training trajectory's alone
        self.loop_stop: bool | None = None
        # max consecutive pure-zero actions before ending a training episode as EndReason.NOOP (0: off)
        self.noop_stop: int = 0
        self._consec_noops: int = 0
        self.episode: Episode | None = None  # created when a run of the trajectory starts (run)
        self.end_reason: EndReason | None = None  # how the episode ended, once it has
        self.seen_state: dict[str, dict[str, float]] | None = None  # the robot's state the model's next turn reads
        # the episode's turns as the trajectory dump writes them, each with its generated tokens (a turn's text once
        # the episode is dumped)
        self.turns: list[dict[str, Any]] = []
        self.turn_coords: list[int] = []  # the pixel coordinates in each turn's thinking (pear.monitor.behavior)
        # the response's tokens of each loop of the turns, from its onset to its end, as [start, end) positions in the
        # response (pear.agent_loop.repetition), which the trainer's repetition penalty reads
        self.loop_spans: list[list[int]] = []
        # the content of each observation the model read, its user turns' in order (the initial one first): turn k
        # answered the k-th; the frames file's (references to the conversation's own blocks, no copies of the frames)
        self.observations: list[list[dict[str, Any]]] = []
        # the token that closes a turn's thinking: the family's parser's THINK_END, one token of the model's vocabulary
        # (an unknown token converts to the tokenizer's unknown one, or to None); a family without THINK_END does not
        # think, and has none
        self.think_end_id: int | None = None
        think_end = self.tool_parser.THINK_END
        if think_end is not None:
            self.think_end_id = self.tokenizer.convert_tokens_to_ids(think_end)
            if self.think_end_id is None or self.tokenizer.convert_ids_to_tokens(self.think_end_id) != think_end:
                raise ValueError(f"the parser's THINK_END {think_end!r} is no token of the tokenizer's vocabulary")

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        # the row's tool (EpisodeDataset), the only one verl's run then parses the answers for
        self.tool = self.tools[kwargs["extra_info"]["tool_selection"][0]]
        # a family may stop its episodes before the run's response length (its tool config's response_budget)
        self.response_budget = int(self.tool.config.get("response_budget") or self.response_length)
        # and cap the thinking of each turn (its tool config's turn_think_cap with turn_answer_allowance, both or
        # neither: EnvironmentTool), which only a family that thinks can
        self.think_cap = self.tool.config.get("turn_think_cap")
        self.answer_allowance = self.tool.config.get("turn_answer_allowance")
        if self.think_cap is not None:
            if self.think_end_id is None:
                raise ValueError(
                    f"{self.tool.env_class.__name__}'s tool config caps a turn's thinking (turn_think_cap), but the "
                    "model's parser has no THINK_END: it does not think"
                )
            think_close = self.THINK_CLOSE.format(think_end=self.tool_parser.THINK_END)
            self.think_close_ids = self.tokenizer.encode(think_close, add_special_tokens=False)
            if self.think_close_ids.count(self.think_end_id) != 1:  # the parser reads the answer after it
                raise ValueError(f"THINK_CLOSE {think_close!r} does not tokenize to one THINK_END token")
        # a trajectory of verl's validation (PearAgentLoopManager marks every dispatch): no part of the training's
        # progress
        validation = bool(kwargs["validation"])
        # a training episode ends at its first loop under loop_stop; a validation's runs its loops out
        self.loop_stop = bool(self.config.loop_stop) and not validation
        # a training episode ends after noop_stop consecutive pure-zero actions; validation ignores it
        self.noop_stop = 0 if validation else int(self.config.get("noop_stop", 0))

        # each run of the trajectory is an episode of its own, from the row's env args (EpisodeDataset), which the
        # tool closes however the run ends; a run whose episode was lost (a stateful one) cannot go on: the
        # trajectory starts over in a new episode, the lost run discarded; a start its env refused (InvalidStart)
        # fails the trajectory at once, and its group with it, which the training's replay buffer drops for another
        # start: the step's rollout/invalid_starts counts the groups
        for restart in range(self.MAX_RESTARTS + 1):
            self.episode, self.end_reason = Episode(json.loads(kwargs["extra_info"]["env"])), None
            self.turns, self.turn_coords, self.loop_spans = [], [], []
            self._consec_noops = 0
            # by turn, the video of the call its action made, of a family whose steps record one (EnvResult's
            # "video": mp4 bytes): the frames file's alone, never the conversation's, the call log's or the dump's
            self.turn_videos: dict[int, bytes] = {}
            try:
                output = await super().run(sampling_params, **kwargs)
                break
            except InvalidStart as exc:
                logger.warning(
                    "INVALID_START env=%s uid=%s episode_uid=%s: %s",
                    self.episode.env_args,
                    kwargs["uid"],
                    self.episode.uid,
                    exc,
                )
                if not validation:  # to the tracker of the launch, which counts the training's groups
                    ProgressTracker.report_invalid_start(self.config.run_dir, kwargs["uid"])
                raise
            except EpisodeLost as exc:
                if restart == self.MAX_RESTARTS:
                    raise
                logger.warning(
                    "TRAJECTORY_RESTART env=%s uid=%s restart=%d: %s",
                    self.episode.env_args,
                    self.episode.uid,
                    restart + 1,
                    exc,
                )
            finally:
                await self.tool.close(self.episode)

        # the reward is the environment's success; with reward_score set here verl calls no reward function, and the
        # extra info becomes the val-aux/<data_source>/<key> metrics
        output.reward_score = float(self.episode.success)
        output.extra_fields["reward_extra_info"] = {
            "success": float(self.episode.success),
            "done": float(self.episode.done),
        }

        # the episode's record for the val dumps and the evaluation's records, as a dict (verl ships extra_fields as
        # JSON); written only now: verl takes an empty extra_fields as the mark of the first generation
        output.extra_fields["episode"] = self.episode.record()
        # each turn's generated tokens and those of its thinking (THINK_CLOSE's none of either), which the trainer's
        # metrics reduce over a step's batch (PearTrainerMixin.turn_token_metrics)
        output.extra_fields["turn_tokens"] = {
            "generated": [turn["gen_tokens"] for turn in self.turns],
            "thinking": [turn["think_tokens"] for turn in self.turns],
        }
        # the loops' spans in the response, each from its onset to its end, which the trainer's repetition penalty
        # reads (PearReplayBuffer._fail_loops, PearTrainerMixin._penalize_loops)
        output.extra_fields["loop_spans"] = self.loop_spans

        # the episode's end on this host's clock, with its zone: a resumed run plays again the sessions that ended after
        # its checkpoint, whose two episodes it tells apart and orders
        ended = datetime.datetime.now().astimezone()
        ended_at = ended.isoformat()
        # every episode's frames, a file each (episode_frames.save): "saved", "failed" when the storage refused the
        # file (the episode goes on: rollout/frames_write_failures counts a step's), "off" without the frames files
        frames = "off"
        if self.config.episode_frames.save:
            hour = ended.astimezone(datetime.timezone.utc).strftime(self.FRAMES_HOUR_FORMAT)
            path = os.path.join(self.config.run_dir, self.FRAMES_DIR_NAME, hour, f"{self.episode.uid}.zip")
            episode = {
                "episode_uid": self.episode.uid,
                "uid": kwargs["uid"],
                "session_id": int(kwargs["session_id"]),
                "step": int(kwargs["global_steps"]),
                "min_policy_version": output.extra_fields["min_global_steps"],
                "max_policy_version": output.extra_fields["max_global_steps"],
                "validation": validation,
                "env_class": self.tool.env_class.__name__,
                "task": self.tool.env_class.task_name(self.episode.env_args),
                "env": self.episode.env_args,
                "success": self.episode.success,
                "end_reason": self.end_reason.value,
                "ended_at": ended_at,
            }
            frames = await self.loop.run_in_executor(None, self._write_frames, path, episode)
        # uid is the prompt's id, shared by the n trajectories of a group; global_steps is the training step (both from
        # verl's batch); session_id is the group's session, which a resumed run plays again: with the policy versions
        # (the replicas' weights at the episode's first and last token) it pairs a frames file with its record
        # episode_uid is the Episode's own, by which the turn log and the call log name it; env_class is its tool's env
        # class's name, by which the behavior metrics split a run of several (by_env)
        record = {
            "env": self.episode.env_args,
            "env_class": self.tool.env_class.__name__,
            "task": self.tool.env_class.task_name(self.episode.env_args),
            "success": self.episode.success,
            "done": self.episode.done,
            "end_reason": self.end_reason.value,
            "num_chunks": self.episode.num_chunks,
            "executed_steps": len(self.episode.actions),
            "uid": kwargs["uid"],
            "session_id": int(kwargs["session_id"]),
            "episode_uid": self.episode.uid,
            "step": int(kwargs["global_steps"]),
            "min_policy_version": output.extra_fields["min_global_steps"],
            "max_policy_version": output.extra_fields["max_global_steps"],
            "validation": validation,
            "ended_at": ended_at,
            "frames": frames,
        }
        logger.warning("EPISODE_END %s", record)
        if not validation:  # to the tracker of the launch, which runs in the run's directory
            # with what the grounding, movement, thinking-cap and repetition metrics read of the episode
            # (pear.monitor.behavior), which the log line leaves out: the actions the environment carried out are the
            # turns' with an action and no parse failure (an action that is none of the schema's has one), a family of
            # one arm's alone; the capped turns those whose thinking THINK_CLOSE closed; the looping turns and the
            # generated tokens of their loops; the top-word densities of the turns with a word of thinking
            moves = []
            if is_one_arm(self.tool.env_class.SCHEMA):
                moves = [
                    move(turn["action"], turn["executed"], turn["outcome"])
                    for turn in self.turns
                    if turn["action"] is not None and turn["parse_failure"] is None
                ]
            capped_turns = sum(turn["think_capped"] for turn in self.turns)
            loop_turns = sum(turn["loop_tokens"] > 0 for turn in self.turns)
            densities = [turn["top_word_density"] for turn in self.turns if turn["top_word_density"] is not None]
            token_densities = [
                turn["top_token_density"] for turn in self.turns if turn["top_token_density"] is not None
            ]
            ProgressTracker.report_trajectory(
                self.config.run_dir,
                {
                    **record,
                    "turn_coords": self.turn_coords,
                    "moves": moves,
                    "capped_turns": capped_turns,
                    "loop_turns": loop_turns,
                    "loop_tokens": sum(turn["loop_tokens"] for turn in self.turns),
                    "top_word_densities": densities,
                    "top_token_densities": token_densities,
                },
            )

        if self.dumps_group(kwargs["uid"], validation, float(self.config.trajectory_dump.group_fraction)):
            # the policy versions are the replicas' weights (the trainer's step that made them) at the episode's first
            # and last token: a turn interrupted by a weight sync resumes on the next version
            dump = {
                "validation": validation,
                "step": int(kwargs["global_steps"]),
                "min_policy_version": output.extra_fields["min_global_steps"],
                "max_policy_version": output.extra_fields["max_global_steps"],
                "uid": kwargs["uid"],
                "session_id": int(kwargs["session_id"]),
                "ended_at": ended_at,
                "episode_uid": self.episode.uid,
                "env": self.episode.env_args,
                "success": self.episode.success,
                "done": self.episode.done,
                "end_reason": self.end_reason.value,
                "num_turns": len(self.turns),
                "executed_steps": len(self.episode.actions),
                "turns": self.turns,
            }
            await self.loop.run_in_executor(None, self._write_dump, dump)

        return output

    @staticmethod
    def dumps_group(uid: str, validation: bool, group_fraction: float) -> bool:
        """Whether the trajectory dump writes the episodes of the prompt group ``uid``: none at a group_fraction of 0;
        above it every validation episode, and a training group whose uid hashes below the fraction (the same answer in
        every process for the group's n trajectories, a resumed run's included)."""
        if group_fraction <= 0:
            return False

        uid_hash = int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "big")

        return validation or uid_hash < group_fraction * 2**64

    def _write_dump(self, dump: dict[str, Any]) -> None:
        """Writes a dumped episode as one JSON line in <run_dir>/trajectories/episodes-<host>-<pid>.jsonl, each turn's
        tokens decoded as its text (thinking and answer); called off the event loop."""
        try:  # a diagnostic: it never ends an episode
            for turn in dump["turns"]:
                turn["text"] = self.tokenizer.decode(turn.pop("token_ids"))
            directory = os.path.join(self.config.run_dir, self.DUMP_DIR_NAME)
            os.makedirs(directory, exist_ok=True)
            append_line(os.path.join(directory, f"episodes-{host_pid()}.jsonl"), json.dumps(dump))
        except Exception as exc:
            logger.warning("trajectory dump failed: %r", exc)

    def _write_frames(self, path: str, episode: dict[str, Any]) -> str:
        """Writes the episode's frames file at ``path``, once and whole (one write of the finished zip, no temporary
        file: on RapidFS a renamed file's old name comes back, a copy of it, seconds later): a zip of each frame
        the model decided on, ``<turn>_<camera>.jpg`` (turn 0 the initial observation's), and episode.json: ``episode``
        with ``turns``, each turn's cameras and their files in the order the model read them, and the video of the
        call a turn's action made, ``<turn>_video.mp4`` (its turn's "video"), of a family whose steps record one.
        Returns "saved", or
        "failed" when the storage refused it (logged as FRAMES_WRITE_FAILED: a diagnostic never ends a healthy run).
        Any error of building the file is the code's (a frame without its camera's label, one the encoder refuses as
        PIL's OSError for an RGBA frame, observations that are not the turns'), which every episode would hit: it ends
        the run (ProgressTracker.report_fault) and fails this episode. Called off the event loop."""
        buffer, turns = io.BytesIO(), []
        try:
            # turn k answered the k-th observation: a turn added or an observation lost would pair frames and turns
            # wrongly
            assert len(self.observations) == len(self.turns), (
                f"{len(self.observations)} observations for {len(self.turns)} turns"
            )
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:  # the frames are compressed already
                for turn, blocks in enumerate(self.observations):
                    cameras, files = [], []
                    for index, block in enumerate(blocks):
                        if block["type"] != "image":
                            continue
                        label = blocks[index - 1] if index else None
                        is_text = label is not None and label["type"] == "text"
                        match = self.CAMERA_LABEL.fullmatch(label["text"]) if is_text else None
                        if match is None:
                            raise ValueError(
                                f"turn {turn}'s frame {len(files)} follows no [camera] label but {label!r}"
                            )
                        cameras.append(match.group(1))
                        files.append(f"{turn:03d}_{cameras[-1]}.{self.FRAME_SUFFIX}")
                        frame = io.BytesIO()
                        block["image"].save(frame, format=self.FRAME_FORMAT, **self.FRAME_OPTIONS)
                        archive.writestr(files[-1], frame.getvalue())
                    entry = {"turn": turn, "cameras": cameras, "files": files}
                    if turn in self.turn_videos:  # the video of the call this turn's action made
                        entry["video"] = f"{turn:03d}_video.mp4"
                        archive.writestr(entry["video"], self.turn_videos[turn])
                    turns.append(entry)
                archive.writestr("episode.json", json.dumps({**episode, "turns": turns}))
        except Exception as exc:
            fault = f"the frames file of episode {episode['episode_uid']} of {episode['env_class']} failed: {exc!r}"
            ProgressTracker.report_fault(self.config.run_dir, fault)
            raise

        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as file:
                file.write(buffer.getbuffer())
        except OSError as exc:
            logger.error("FRAMES_WRITE_FAILED episode_uid=%s path=%s: %r", episode["episode_uid"], path, exc)
            return "failed"

        return "saved"

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        """Opens the episode and builds the system and first user message from its initial observation."""
        if agent_data.messages:
            raise ValueError(
                f"the dataset row carries a prompt; EpisodeDataset rows must not: {agent_data.messages[:1]}"
            )

        # the initial observation: the task instruction and the first frames
        content, result = await self.tool.open(self.episode)
        self.seen_state = result["state"]

        agent_data.image_data, self.observations = [], []  # the episode's observations begin with its initial one
        self._add_messages(
            agent_data,
            {"role": "system", "content": self.tool.system_prompt(result)},
            {"role": "user", "content": content},
        )

        # the system prompt carries the whole protocol: no tool schema may reach the model (_prompt_tool_schemas); a
        # prompt that names a tool all the same fails the episode instead of being trained on or scored
        state = await super()._handle_pending_state(agent_data, sampling_params)
        prompt = await self.loop.run_in_executor(None, self.tokenizer.decode, agent_data.prompt_ids)
        if any(name in prompt for name in self.tools):
            raise RuntimeError(f"the prompt renders a tool schema ({sorted(self.tools)}): no prompt may carry one")

        return state

    async def _handle_generating_state(
        self, agent_data: AgentData, sampling_params: dict[str, Any], ignore_termination: bool = False
    ) -> AgentState:
        # verl's response so far = every token after the initial prompt (the mask has one entry per such token, 1 for
        # generated, 0 for injected); _resume_generating left room in it, so the turn gets at least one token. A turn
        # may use all of the episode's remaining budget, but in a family whose tool caps the thinking of a turn
        # (think_cap): that many tokens at most, before it goes on to its answer
        max_tokens = self.response_budget - len(agent_data.response_mask)
        if self.think_cap is not None:
            max_tokens = min(max_tokens, self.think_cap)
        think_capped = False  # THINK_CLOSE closed the turn's thinking
        budget_spent = False  # the cap cut the turn with no room left for THINK_CLOSE and a token of answer
        messages_n = len(agent_data.messages)  # the conversation's before the turn's
        turn_start = len(agent_data.response_mask)  # the turn's first position in the response
        try:
            await self._generate(agent_data, sampling_params, max_tokens, ignore_termination, turn_start)
            # the cap cut the turn, not the episode's budget (whose end comes below) nor a loop (which stops a turn
            # short of its max_tokens): a turn cut in its thinking gets THINK_CLOSE, one cut in its answer nothing, and
            # its answer goes on in answer_allowance tokens of the remaining budget. Without room for THINK_CLOSE and a
            # token of answer, the episode ends by its budget, keeping nothing of THINK_CLOSE (as _resume_generating a
            # message that does not fit)
            close_ids = None  # what goes between the cut generation and its answer's
            if (
                self.think_cap is not None
                and len(agent_data.response_ids) == max_tokens
                and len(agent_data.response_mask) < self.response_budget
            ):
                close_ids = [] if self.think_end_id in agent_data.response_ids else self.think_close_ids
                if len(agent_data.response_mask) + len(close_ids) >= self.response_budget:
                    close_ids, budget_spent = None, True
            if close_ids is not None:
                think_capped, cut_ids = bool(close_ids), agent_data.response_ids
                # THINK_CLOSE as verl merges a message into the context: mask 0, log-prob 0, a placeholder head; never
                # trained on, its tokens count in the episode's budget
                close = MergeResult(token_ids=agent_data.prompt_ids + close_ids, appended_token_count=len(close_ids))
                agent_data.prompt_ids = close.token_ids
                agent_data.response_mask, response_logprobs = self.continuous_token_builder.align_response_metadata(
                    close, agent_data.response_mask, agent_data.response_logprobs or None
                )
                if agent_data.response_logprobs:
                    agent_data.response_logprobs = response_logprobs
                if agent_data.response_topk_ids is not None:
                    agent_data.response_topk_ids, agent_data.response_topk_log_probs = (
                        self.continuous_token_builder.align_response_topk(
                            close, agent_data.response_topk_ids, agent_data.response_topk_log_probs
                        )
                    )
                answer_tokens = min(self.response_budget - len(agent_data.response_mask), self.answer_allowance)
                await self._generate(agent_data, sampling_params, answer_tokens, ignore_termination, turn_start)
                agent_data.assistant_turns -= 1  # the base class counted each generation: they are one turn
                # the whole turn, which the turn log, the trajectory dump and the parser read: the base class parsed
                # each generation alone, with a message of each, which the turn's parse and message replace (the answer
                # of a turn cut in it begins in the cut generation)
                agent_data.response_ids = cut_ids + close_ids + agent_data.response_ids
                content, agent_data.tool_calls = await self.tool_parser.extract_tool_calls(
                    agent_data.response_ids, [self.tool.tool_schema]
                )
                del agent_data.messages[messages_n:]
                agent_data.messages.append(self._build_assistant_message(content, agent_data))
        except (EngineDeadError, ActorDiedError) as exc:
            # a replica whose engine died (EngineDeadError, which its server's generate raises: a RayTaskError of it
            # here) or whose server is gone (ActorDiedError) fails at once every session the load balancer goes on
            # sending it, and so every group they reach: it ends the run, which the trainer stops at its next sample
            # or wait for a batch (ProgressTracker.report_fault), and fails this episode. A RayTaskError's first line
            # names the server (its title, pid, ip and actor id) and its last the server's error, its traceback in
            # between; an ActorDiedError's lines name the actor and how it died
            lines = [line.strip() for line in self.RAY_COLOR.sub("", str(exc)).splitlines()]
            if isinstance(exc, EngineDeadError):
                lines = [lines[0], lines[-1]]
            fault = f"a rollout server is dead, which fails every session sent to it: {' '.join(lines)}"
            ProgressTracker.report_fault(self.config.run_dir, fault)
            raise
        # the turn's text, which the turn log writes and whose thinking's pixel coordinates the grounding metrics count
        text = await self.loop.run_in_executor(None, self.tokenizer.decode, agent_data.response_ids)
        self.turn_coords.append(turn_coords(text, self.tool_parser.THINK_END))
        token_ids = np.asarray(agent_data.response_ids, dtype=np.int32)
        # the turn's tokens the model generated, by the mask of its positions: THINK_CLOSE is none of them
        assert len(agent_data.response_mask) - turn_start == len(token_ids), "the turn's tokens are not its positions'"
        generated = np.asarray(agent_data.response_mask[turn_start:]) == 1
        # the loops in them (thinking and answer): each from the first token of its repeats to its last, in the
        # response's positions, none of the turn's recovery and action after them
        spans = await self.loop.run_in_executor(None, loop_spans, token_ids[generated])
        positions = turn_start + np.flatnonzero(generated)  # of the generated tokens, in the response
        self.loop_spans += [[int(positions[start]), int(positions[end - 1]) + 1] for start, end in spans]
        loop_tokens = sum(end - start for start, end in spans)
        self._log_turn(text, think_capped, loop_tokens > 0)
        # the turn's thinking: its generated tokens before the last </think>, after which the parser reads the answer;
        # all of them for a turn that never closed it (as one the budget cut); none in a family that does not think
        if self.think_end_id is None:
            think_tokens = 0
        else:
            think_ends = np.flatnonzero(token_ids == self.think_end_id)
            think_tokens = int(generated[: think_ends[-1]].sum()) if think_ends.size else int(generated.sum())
        # what the trajectory dump writes of the turn, its action and what the action did filled in as they come; the
        # turn's policy version is the replicas' weights at its last token (verl keeps the episode's latest)
        self.turns.append(
            {
                "turn": len(self.turns),
                "policy_version": agent_data.extra_fields["max_global_steps"],
                "obs_steps": len(self.episode.actions),  # native steps executed before the observation it answers
                "state": self.seen_state,
                "gen_tokens": int(generated.sum()),
                "think_tokens": think_tokens,
                "think_capped": think_capped,
                "loop_tokens": loop_tokens,  # 0: no loop
                # the most frequent word's count per 1000 words of its thinking, None without a word of thinking
                "top_word_density": top_word_density(text, self.tool_parser.THINK_END),
                # the most frequent token ID's count per 1000 thinking tokens (catches non-word symbol collapses)
                "top_token_density": top_token_density(token_ids, generated, self.think_end_id),
                "action": None,
                "parse_failure": None,
                "outcome": None,
                "executed": 0,
                "native_actions": [],
                "token_ids": token_ids,
            }
        )

        # the state the base class returned is not used: the turn's outcome is read from what it left, in this order
        if self.loop_stop and spans:  # the episode's first loop ends it, before any action of the turn
            self.end_reason = EndReason.LOOP
            return AgentState.TERMINATED

        if budget_spent or len(agent_data.response_mask) >= self.response_budget:  # it used up the episode's budget
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED

        if not agent_data.tool_calls:  # the base class's parse found no usable json block: parse again for the reason
            try:
                await self.tool_parser.parse(agent_data.response_ids, [self.tool.tool_schema])
            except NoToolCall as exc:
                logger.warning(
                    "PARSE_FAILURE env=%s error=%r answer_tail=%r",
                    self.episode.env_args,
                    str(exc),
                    exc.answer[-self.LOG_TAIL_CHARS :],
                )
                self.turns[-1]["parse_failure"] = str(exc)
                self.end_reason = EndReason.PARSE
                return AgentState.TERMINATED

        return AgentState.PROCESSING_TOOLS

    async def _generate(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
        max_tokens: int,
        ignore_termination: bool,
        turn_start: int,
    ) -> None:
        """verl's generation of up to ``max_tokens`` tokens of the turn that begins at ``turn_start`` in the response:
        one call, or under loop_stop calls of LOOP_CHECK_TOKENS tokens at most, the next only after one that ended at
        its own max_tokens short of ``max_tokens`` with no token a generation ends by, and whose turn's generated
        tokens so far (THINK_CLOSE none of them) have no loop. agent_data.response_ids are then the calls' tokens, one
        assistant turn of one message, its parse (the base class's of each call replaced); each call's tokens, their
        log-probs, sampler heads and mask are merged into the context as one call's would be."""
        segment_max = self.LOOP_CHECK_TOKENS if self.loop_stop else max_tokens
        messages_n, token_ids = len(agent_data.messages), []
        while True:
            call_max = min(segment_max, max_tokens - len(token_ids))
            await super()._handle_generating_state(
                agent_data, {**sampling_params, "max_tokens": call_max}, ignore_termination
            )
            token_ids += agent_data.response_ids
            # the generation ended: short of its max_tokens, at the turn's, or at its max_tokens by a token it ends by,
            # its last (vLLM keeps it in the tokens): a special one, as the model's EOS tokens are, or a parser's stop
            if (
                len(agent_data.response_ids) < call_max
                or len(token_ids) == max_tokens
                or agent_data.response_ids[-1] in self.tokenizer.all_special_ids
                or agent_data.response_ids[-1] in self.tool_parser.stop_token_ids
            ):
                break
            turn_n = len(agent_data.response_mask) - turn_start  # the turn's positions so far, the context's last
            generated = np.asarray(agent_data.response_mask[turn_start:]) == 1
            turn_ids = np.asarray(agent_data.prompt_ids[len(agent_data.prompt_ids) - turn_n :], dtype=np.int32)
            turn_ids = turn_ids[generated]
            if await self.loop.run_in_executor(None, loop_spans, turn_ids):
                break
            agent_data.assistant_turns -= 1  # the base class counts each call: the next is the same turn

        if len(token_ids) > len(agent_data.response_ids):  # several calls, one generation
            agent_data.response_ids = token_ids
            content, agent_data.tool_calls = await self.tool_parser.extract_tool_calls(
                token_ids, [self.tool.tool_schema]
            )
            del agent_data.messages[messages_n:]
            agent_data.messages.append(self._build_assistant_message(content, agent_data))

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        with simple_timer("tool_calls", agent_data.metrics):
            action = json.loads(agent_data.tool_calls[0].arguments)
            self.turns[-1]["action"] = action
            try:
                content, result = await self.tool.step(self.episode, action)
            except InvalidAction as exc:  # the block is not a valid action: the tool's reason
                logger.warning("PARSE_FAILURE env=%s error=%r", self.episode.env_args, str(exc))
                self.turns[-1]["parse_failure"] = str(exc)
                self.end_reason = EndReason.PARSE
                return AgentState.TERMINATED

        # a one-arm family's action ends by one of its controller's outcomes, which its move metrics name (by_env):
        # another is the family's fault, which every episode of the family would hit: it ends the run, which the
        # trainer stops at its next sample or wait for a batch (ProgressTracker.report_fault), and fails this episode
        env_class = self.tool.env_class
        if (
            is_one_arm(env_class.SCHEMA)
            and result["outcome"] is not None
            and result["outcome"] not in env_class.OUTCOMES
        ):
            fault = (
                f"an action of {env_class.__name__} ended by {result['outcome']!r}, none of its OUTCOMES "
                f"{env_class.OUTCOMES}"
            )
            ProgressTracker.report_fault(self.config.run_dir, fault)
            raise ValueError(fault)
        self.episode.update(result)
        self.seen_state = result["state"]
        self.turns[-1].update(outcome=result["outcome"], executed=result["executed"], native_actions=result["actions"])
        # a family whose steps record their control steps' frames: None for a call without one (its
        # first control step ended the episode, whose frame is the next scene's)
        if "video" in result and result["video"] is not None:
            if not isinstance(result["video"], bytes) or not result["video"]:
                raise TypeError(f"{env_class.__name__}'s step video is {type(result['video']).__name__}, not mp4 bytes")
            self.turn_videos[len(self.turns) - 1] = result["video"]

        if self.episode.done:
            self.end_reason = EndReason.ENV
            return AgentState.TERMINATED

        if self.noop_stop > 0:
            is_pure_zero = all(value == 0 for part in action.values() for value in part.values())
            self._consec_noops = self._consec_noops + 1 if is_pure_zero else 0
            if self._consec_noops >= self.noop_stop:
                self.end_reason = EndReason.NOOP
                return AgentState.TERMINATED

        return await self._resume_generating(agent_data, {"role": "user", "content": content})

    def _prompt_tool_schemas(self, agent_data: AgentData) -> list[dict[str, Any]]:
        # verl's are those of the tools the row selects (extra_info.tool_selection): a prompt of PEAR's renders none
        return []

    def _log_turn(self, text: str, think_capped: bool, loop: bool) -> None:
        """Writes the turn the model just generated, its ``text``, as one JSON line in
        $PEAR_LOG_DIR/turns_<host>-<pid>.jsonl: the episode's uid, env class, task and env args, the turn, the text,
        whether THINK_CLOSE closed its thinking (``think_capped``: the text has THINK_CLOSE) and whether it loops
        (``loop``: pear.agent_loop.repetition)."""
        # the reasoning can be read while the episodes run; the val dump has it only at the end of a validation
        if os.environ.get("PEAR_LOG_TURNS") == "0":  # PEAR_LOG_TURNS='0' in the workers' environment turns it off
            return

        try:  # a diagnostic: it never ends an episode
            record = {
                "time": round(time.time(), 1),
                "uid": self.episode.uid,
                "env_class": self.tool.env_class.__name__,
                "task": self.tool.env_class.task_name(self.episode.env_args),
                "env": self.episode.env_args,
                "turn": self.episode.num_chunks,
                "text": text,
                "think_capped": think_capped,
                "loop": loop,
            }
            append_line(os.path.join(os.environ["PEAR_LOG_DIR"], f"turns_{host_pid()}.jsonl"), json.dumps(record))
        except Exception as exc:
            logger.warning("turn log failed: %r", exc)

    async def _resume_generating(self, agent_data: AgentData, message: dict) -> AgentState:
        """Returns to GENERATING with one more user message (tokenized incrementally, mask 0), or ends the episode when
        the message does not fit the budget, keeping nothing of it."""
        merge_result, response_mask, response_logprobs = await self.ct_merge_context_msg(
            agent_data.messages,
            agent_data.messages + [message],
            agent_data.prompt_ids,
            agent_data.response_mask,
            agent_data.response_logprobs or None,
            tools=[],
        )
        if len(response_mask) >= self.response_budget:
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED

        self._add_messages(agent_data, message)
        agent_data.prompt_ids = merge_result.token_ids
        agent_data.response_mask = response_mask
        if agent_data.response_logprobs:
            agent_data.response_logprobs = response_logprobs or []
        if agent_data.response_topk_ids is not None:  # score centering: the message's tokens get placeholder heads
            agent_data.response_topk_ids, agent_data.response_topk_log_probs = (
                self.continuous_token_builder.align_response_topk(
                    merge_result,
                    agent_data.response_topk_ids,
                    agent_data.response_topk_log_probs,
                )
            )

        agent_data.user_turns += 1

        return AgentState.GENERATING

    def _add_messages(self, agent_data: AgentData, *messages: dict) -> None:
        """Adds ``messages`` to the conversation with their images, which the replica and the trainer pair with the
        messages' image tokens; an observation's content is kept for the frames file too."""
        # every message enters the conversation here: one added elsewhere would come without its images
        agent_data.messages.extend(messages)

        for message in messages:
            if isinstance(message["content"], list):  # an observation: the system prompt is plain text
                agent_data.image_data.extend(
                    block["image"] for block in message["content"] if block.get("type") == "image"
                )
                self.observations.append(message["content"])
