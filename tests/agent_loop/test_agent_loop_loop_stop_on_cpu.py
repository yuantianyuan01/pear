# A training episode that ends at its first loop (loop_stop): a turn generates in calls of
# PearAgentLoop.LOOP_CHECK_TOKENS tokens at most, merged as one call's would be, each that reached its max_tokens
# followed by a check of the turn's tokens so far; a loop found ends the episode (end_reason loop, a failure). verl's
# own generating state runs on a server that continues a generation across calls as vLLM does
import asyncio
import json
import random
import re
import types

import numpy as np
import pytest
from omegaconf import OmegaConf

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.episode import EndReason, Episode
from pear.envs.libero.env import LiberoEnv
from pear.models.qwen3_5.tool_parser import Qwen3_8ToolParser
from pear.monitor.progress_tracker import ProgressTracker
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder
from verl.workers.rollout.replica import TokenOutput

ENV_CLASS = "tests.ReachingEnv"  # the env class of the row's tool, which its row selects
THINK_END_ID = 0x110000  # the harness tokenizer's one token for </think>, past every character's code point
EOS_ID = 0x110001  # and its EOS, a special token, as the model's are
SPECIAL = {"</think>": THINK_END_ID, "<eos>": EOS_ID}
BUDGET = 20_000  # the episode's response tokens
CALL = PearAgentLoop.LOOP_CHECK_TOKENS
PROMPT = "the system prompt and the first frames"
K = 3  # the sampler's top-k heads
STILL_ARM = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
REACH = {"arm": {**STILL_ARM, "z": -15.9}, "gripper": {"width": 0.0}}  # the first turn's action
GRASP = {"arm": STILL_ARM, "gripper": {"width": -1.0}}  # the second's, which ends the episode
ANSWER = "</think>\n```json\n" + json.dumps(REACH) + "\n```<eos>"


def thinking(n: int, seed: int = 0) -> str:
    """n characters of thinking without a loop: letters and spaces drawn at random, no "a" among them."""
    draws = random.Random(seed)
    return "".join(draws.choice("bcdefghijklmnopqrstuvwxyz ") for _ in range(n))


def tokens(text: str) -> list[int]:
    """The text as the harness's tokenizer has it: a token per character, </think> and <eos> one each."""
    token_ids = []
    for part in re.split("(</think>|<eos>)", text):
        token_ids += [SPECIAL[part]] if part in SPECIAL else [ord(character) for character in part]

    return token_ids


def decoded(token_ids) -> str:
    names = {value: name for name, value in SPECIAL.items()}
    return "".join(names.get(token_id) or chr(token_id) for token_id in token_ids)


class CharacterTokenizer:
    """The model's tokenizer as the harness has it (tokens, decoded, its special tokens)."""

    all_special_ids = [EOS_ID]

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return tokens(text)

    def decode(self, token_ids) -> str:
        return decoded(token_ids)


class ContinuingServer:
    """verl's client of the replicas: each of ``texts`` one generation of the model, which a call whose prompt is the
    last call's context (its prompt and its tokens) continues, and any other call ends for the next; a call returns the
    next tokens of the generation, max_tokens at most, every token's log-prob and sampler head those of its position in
    the context, so that a generation's tokens carry the same whatever calls they come in. The requests' prompts and
    max_tokens are kept."""

    def __init__(self, texts: list[str]) -> None:
        self.generations, self.cursor, self.context, self.requests = [tokens(text) for text in texts], 0, None, []

    async def generate(self, request_id: str, prompt_ids: list[int], sampling_params: dict, **kwargs) -> TokenOutput:
        self.requests.append((list(prompt_ids), sampling_params["max_tokens"]))
        if self.context is not None and list(prompt_ids) != self.context:  # something came in between: a new one
            self.generations.pop(0)
            self.cursor = 0
        token_ids = self.generations[0][self.cursor : self.cursor + sampling_params["max_tokens"]]
        self.cursor += len(token_ids)
        self.context = list(prompt_ids) + token_ids
        positions = np.arange(len(prompt_ids), len(prompt_ids) + len(token_ids))
        heads = {
            "response_topk_ids": (positions[:, None] + np.arange(K)).astype(np.int32),
            "response_topk_log_probs": -(positions[:, None] + np.arange(K)).astype(np.float32) / 1e5,
        }
        versions = {"global_steps": 3, "min_global_steps": 3, "max_global_steps": 3}
        return TokenOutput(
            token_ids=token_ids, log_probs=(-positions / 1e5).tolist(), extra_fields={**versions, **heads}
        )


class ReachingTool:
    """An environment tool whose episode the model's first action moves and whose second ends it, done with its
    reward; capped (turn_think_cap, turn_answer_allowance) when given; its episodes' closes counted."""

    env_class = types.SimpleNamespace(
        task_name=lambda env_args: "reach",
        __name__="ReachingEnv",
        SCHEMA=LiberoEnv.SCHEMA,
        OUTCOMES=("reached", "done"),
    )
    tool_schema = types.SimpleNamespace(function=types.SimpleNamespace(name=ENV_CLASS))

    def __init__(self, cap: tuple[int, int] | None = None) -> None:
        self.config = {} if cap is None else {"turn_think_cap": cap[0], "turn_answer_allowance": cap[1]}
        self.closed, self.actions = 0, []

    async def open(self, episode: Episode) -> tuple[list[dict], dict]:
        return [{"type": "text", "text": "the first frames"}], {"instruction": "pick up the bowl", "state": {}}

    def system_prompt(self, result: dict) -> str:
        return f"Your task: {result['instruction']}"

    async def step(self, episode: Episode, action: dict) -> tuple[list[dict] | None, dict]:
        self.actions.append(action)
        done = action == GRASP
        result = {
            "actions": [[0.0] * 7],
            "rewards": [float(done)],
            "done": done,
            "outcome": "done" if done else "reached",
        }
        return (None if done else [{"type": "text", "text": "the next frames"}]), {**result, "state": {}, "executed": 1}

    async def close(self, episode: Episode) -> None:
        self.closed += 1


class StopHarness:
    """A PearAgentLoop of ReachingTool on ContinuingServer with verl's generating state (its merges, its parse of the
    json block, its assistant message), loop_stop as given: its constructor's state as the harness sets it."""

    def __init__(self, texts: list[str], loop_stop: bool, tool: ReachingTool | None = None) -> None:
        self.server = ContinuingServer(texts)
        self.loop = object.__new__(PearAgentLoop)
        self.loop.server_manager = self.server
        self.loop.tokenizer = CharacterTokenizer()
        self.loop.tool_parser = Qwen3_8ToolParser(self.loop.tokenizer)
        self.loop.continuous_token_builder = ContinuousTokenBuilder(self.loop.tokenizer)
        self.loop.tools = {ENV_CLASS: tool or ReachingTool()}
        self.loop.max_assistant_turns = self.loop.max_user_turns = None
        self.loop.max_parallel_calls = 1
        self.loop.response_length = BUDGET
        self.loop.think_end_id = THINK_END_ID
        self.loop.config = OmegaConf.create(
            {
                "run_dir": "/nowhere",
                "trajectory_dump": {"group_fraction": 0.0},
                "episode_frames": {"save": False},
                "loop_stop": loop_stop,
            }
        )

    def turn(self) -> tuple[AgentState, AgentData]:
        """One generating turn of a trajectory of the tool (run's state), after its prompt alone."""
        tool = self.loop.tools[ENV_CLASS]
        self.loop.tool, self.loop.response_budget = tool, self.loop.response_length
        self.loop.think_cap = tool.config.get("turn_think_cap")
        self.loop.answer_allowance = tool.config.get("turn_answer_allowance")
        close = PearAgentLoop.THINK_CLOSE.format(think_end="</think>")
        self.loop.think_close_ids = None if self.loop.think_cap is None else tokens(close)
        self.loop.loop_stop = bool(self.loop.config.loop_stop)
        self.loop.episode, self.loop.end_reason, self.loop.seen_state = Episode({}), None, {}
        self.loop.turns, self.loop.turn_coords, self.loop.loop_spans = [], [], []
        agent_data = AgentData([{"role": "user", "content": "the frames"}], [], None, None, None, {}, "session", {})
        agent_data.prompt_ids = tokens(PROMPT)
        agent_data.response_topk_ids = np.zeros((0, K), dtype=np.int32)
        agent_data.response_topk_log_probs = np.zeros((0, K), dtype=np.float32)

        async def generate() -> AgentState:
            self.loop.loop = asyncio.get_running_loop()  # verl's constructor takes the loop it runs on
            return await self.loop._handle_generating_state(agent_data, {"temperature": 1.0})

        return asyncio.run(generate()), agent_data

    def max_tokens(self) -> list[int]:
        return [max_tokens for _, max_tokens in self.server.requests]


def merged(state: AgentState, agent_data: AgentData, loop: PearAgentLoop) -> dict:
    """What a turn leaves for the episode and the trainer: the context, its masks, log-probs and sampler heads, the
    turn's tokens, message and parse, its turns' count, its record and its loops."""
    return {
        "state": state,
        "prompt_ids": agent_data.prompt_ids,
        "response_mask": agent_data.response_mask,
        "response_logprobs": agent_data.response_logprobs,
        "topk_ids": agent_data.response_topk_ids.tolist(),
        "topk_log_probs": agent_data.response_topk_log_probs.tolist(),
        "response_ids": agent_data.response_ids,
        "messages": agent_data.messages,
        "tool_calls": [call.arguments for call in agent_data.tool_calls],
        "assistant_turns": agent_data.assistant_turns,
        "turns": [{key: value for key, value in turn.items() if key != "token_ids"} for turn in loop.turns],
        "token_ids": [turn["token_ids"].tolist() for turn in loop.turns],
        "loop_spans": loop.loop_spans,
        "end_reason": loop.end_reason,
    }


@pytest.fixture(autouse=True)
def no_turn_log(monkeypatch):
    monkeypatch.setenv("PEAR_LOG_TURNS", "0")


def test_a_long_turn_is_calls_of_loop_check_tokens_merged_as_one_call_s_tokens_log_probs_heads_and_mask():
    text = thinking(2 * CALL + 500) + ANSWER
    stopped = StopHarness([text], loop_stop=True)
    reference = StopHarness([text], loop_stop=False)

    turn = merged(*stopped.turn(), stopped.loop)
    one_call = merged(*reference.turn(), reference.loop)

    # three calls, each the context the last one left: its prompt and its tokens
    assert stopped.max_tokens() == [CALL, CALL, CALL]
    assert [prompt for prompt, _ in stopped.server.requests] == [
        tokens(PROMPT) + tokens(text)[:generated] for generated in (0, CALL, 2 * CALL)
    ]
    # one call of the whole budget without the stop, which leaves the same to the token
    assert reference.max_tokens() == [BUDGET]
    assert turn == one_call
    # every generated token's own log-prob and head, in its position, and one assistant turn of one message
    positions = np.arange(len(tokens(PROMPT)), len(tokens(PROMPT)) + len(tokens(text)))
    assert turn["response_logprobs"] == (-positions / 1e5).tolist()
    assert turn["topk_ids"] == (positions[:, None] + np.arange(K)).tolist()
    assert turn["response_mask"] == [1] * len(tokens(text))
    assert (turn["state"], turn["tool_calls"], turn["assistant_turns"]) == (
        AgentState.PROCESSING_TOOLS,
        [json.dumps(REACH)],
        1,
    )
    assert [(message["role"], message["content"]) for message in turn["messages"][1:]] == [
        ("assistant", decoded(tokens(text)))
    ]
    assert turn["loop_spans"] == [] and turn["end_reason"] is None


@pytest.mark.parametrize("n", [100, CALL - len(tokens(ANSWER))], ids=["short", "ends by its eos at the call's max"])
def test_a_turn_of_loop_check_tokens_or_fewer_is_one_call_as_without_the_stop(n):
    text = thinking(n) + ANSWER
    stopped = StopHarness([text], loop_stop=True)
    reference = StopHarness([text], loop_stop=False)

    turn = merged(*stopped.turn(), stopped.loop)

    # one call: the turn ended short of the call's max_tokens, or at it by its EOS, which is the turn's last
    assert len(stopped.server.requests) == 1 and len(tokens(text)) <= CALL
    assert turn == merged(*reference.turn(), reference.loop)
    assert turn["state"] == AgentState.PROCESSING_TOOLS


def test_a_capped_turn_s_calls_merge_with_the_close_between_them_as_its_two_generations_do(monkeypatch):
    # calls of 64 tokens: the thinking cut at the cap (200) in four, the close injected, the answer in two
    monkeypatch.setattr(PearAgentLoop, "LOOP_CHECK_TOKENS", 64)
    cap, allowance = 200, 150
    answer = json.dumps(REACH) + "\n```" + "<eos>"  # inside the json block the close opens
    texts = [thinking(1000), answer]
    stopped = StopHarness(texts, loop_stop=True, tool=ReachingTool((cap, allowance)))
    reference = StopHarness(texts, loop_stop=False, tool=ReachingTool((cap, allowance)))

    turn = merged(*stopped.turn(), stopped.loop)
    two_calls = merged(*reference.turn(), reference.loop)

    assert stopped.max_tokens() == [64, 64, 64, 8, 64, 64]
    assert reference.max_tokens() == [cap, allowance]
    assert turn == two_calls
    close = tokens(PearAgentLoop.THINK_CLOSE.format(think_end="</think>"))
    assert turn["response_mask"] == [1] * cap + [0] * len(close) + [1] * len(tokens(answer))
    assert turn["turns"][0]["think_capped"] is True and turn["assistant_turns"] == 1
    assert turn["tool_calls"] == [json.dumps(REACH)]


def test_a_loop_found_after_a_call_ends_the_episode_at_once_as_a_failure_keeping_its_span():
    # 300 tokens of thinking, then " a" over and over (one token each here): a run from its second token
    text = thinking(300) + "a" * 5000 + ANSWER
    harness = StopHarness([text], loop_stop=True)

    state, agent_data = harness.turn()

    # the first call's 1024 tokens, the check after it finds the loop: no more calls, no action
    assert harness.max_tokens() == [CALL]
    assert (state, harness.loop.end_reason) == (AgentState.TERMINATED, EndReason.LOOP)
    assert agent_data.response_ids == tokens(text)[:CALL] and agent_data.response_mask == [1] * CALL
    assert len(agent_data.response_logprobs) == len(agent_data.response_topk_ids) == CALL
    assert harness.loop.loop_spans == [[301, CALL]]
    assert harness.loop.turns[-1]["loop_tokens"] == CALL - 301 and agent_data.assistant_turns == 1


def test_a_loop_of_a_turn_that_finished_ends_the_episode_before_its_action():
    # a run of 100 it left within its one call, then its answer: the action is not carried out
    text = thinking(200) + "a" * 101 + thinking(100, seed=1) + ANSWER
    harness = StopHarness([text], loop_stop=True)

    state, agent_data = harness.turn()

    assert len(harness.server.requests) == 1
    assert (state, harness.loop.end_reason) == (AgentState.TERMINATED, EndReason.LOOP)
    assert harness.loop.loop_spans == [[201, 301]]
    assert [call.arguments for call in agent_data.tool_calls] == [json.dumps(REACH)]  # parsed, never executed


def test_without_the_stop_a_loop_runs_on_in_one_call():
    text = thinking(300) + "a" * 5000 + ANSWER
    harness = StopHarness([text], loop_stop=False)

    state, _ = harness.turn()

    assert harness.max_tokens() == [BUDGET]
    assert harness.loop.loop_spans == [[301, 5300]]
    assert (state, harness.loop.end_reason) == (AgentState.PROCESSING_TOOLS, None)


class EpisodeHarness(StopHarness):
    """PearAgentLoop.run of ReachingTool's episode on verl's state machine: its prompt building and its merge of an
    observation stand in for verl's (the observation's tokens, mask 0); what it reports to the progress tracker is
    kept."""

    OBSERVATION = "the next frames"

    def __init__(self, monkeypatch, texts: list[str], loop_stop: bool) -> None:
        super().__init__(texts, loop_stop)
        self.reports = []
        monkeypatch.setattr(
            ProgressTracker, "report_trajectory", staticmethod(lambda run_dir, record: self.reports.append(record))
        )
        monkeypatch.setattr(ToolAgentLoop, "run", self.base_run)
        monkeypatch.setattr(ToolAgentLoop, "_handle_pending_state", self.build_prompt)
        self.loop._resume_generating = self.resume

    @staticmethod
    async def base_run(loop, sampling_params, **kwargs):
        """verl's state machine (ToolAgentLoop.run) over the loop's own states."""
        agent_data = AgentData([], [], None, None, None, {}, "session", {})
        agent_data.response_topk_ids = np.zeros((0, K), dtype=np.int32)
        agent_data.response_topk_log_probs = np.zeros((0, K), dtype=np.float32)
        state = AgentState.PENDING
        while state != AgentState.TERMINATED:
            if state == AgentState.PENDING:
                state = await loop._handle_pending_state(agent_data, sampling_params)
            elif state == AgentState.GENERATING:
                state = await loop._handle_generating_state(agent_data, sampling_params)
            else:
                state = await loop._handle_processing_tools_state(agent_data)

        return types.SimpleNamespace(reward_score=None, extra_fields=agent_data.extra_fields)

    @staticmethod
    async def build_prompt(loop, agent_data, sampling_params) -> AgentState:
        agent_data.prompt_ids = tokens(PROMPT)
        return AgentState.GENERATING

    async def resume(self, agent_data, message: dict) -> AgentState:
        observation = tokens(self.OBSERVATION)
        agent_data.messages.append(message)
        agent_data.prompt_ids = agent_data.prompt_ids + observation
        agent_data.response_mask = agent_data.response_mask + [0] * len(observation)
        agent_data.response_logprobs = agent_data.response_logprobs + [0.0] * len(observation)
        agent_data.response_topk_ids = np.concatenate([agent_data.response_topk_ids, np.zeros((len(observation), K))])
        agent_data.response_topk_log_probs = np.concatenate(
            [agent_data.response_topk_log_probs, np.zeros((len(observation), K))]
        )
        return AgentState.GENERATING

    def run(self, validation: bool = False):
        async def run():
            self.loop.loop = asyncio.get_running_loop()
            extra_info = {"tool_selection": [ENV_CLASS], "env": json.dumps({"task": "reach"})}
            return await self.loop.run(
                {}, extra_info=extra_info, uid="group", global_steps=3, session_id=0, validation=validation
            )

        return asyncio.run(run())


def test_an_episode_ends_at_its_first_loop_a_failure_closed_reported_and_its_span_kept_for_the_trainer(monkeypatch):
    # the first turn moves, the second loops
    first = thinking(100) + ANSWER
    looping = thinking(500, seed=2) + "a" * 5000
    harness = EpisodeHarness(monkeypatch, [first, looping], loop_stop=True)

    output = harness.run()

    tool = harness.loop.tools[ENV_CLASS]
    assert tool.actions == [REACH] and tool.closed == 1  # the looping turn's action never carried out
    first_n, observation_n = len(tokens(first)), len(tokens(EpisodeHarness.OBSERVATION))
    turn_start = first_n + observation_n
    # the looping turn's one call: its 1024 tokens end in 524 of " a", whose run the check after it finds
    assert harness.max_tokens() == [CALL, CALL]
    assert output.extra_fields["loop_spans"] == [[turn_start + 501, turn_start + CALL]]
    assert output.reward_score == 0.0
    assert output.extra_fields["reward_extra_info"] == {"success": 0.0, "done": 0.0}
    [report] = harness.reports
    assert (report["end_reason"], report["success"], report["loop_turns"], report["loop_tokens"]) == (
        "loop",
        False,
        1,
        CALL - 501,
    )
    assert output.extra_fields["turn_tokens"]["generated"] == [first_n, CALL]


def test_a_validation_episode_runs_its_loop_out(monkeypatch):
    first = thinking(100) + ANSWER
    looping = thinking(500, seed=2) + "a" * BUDGET
    harness = EpisodeHarness(monkeypatch, [first, looping], loop_stop=True)

    output = harness.run(validation=True)

    # one call of the rest of the budget, which the loop fills: a budget end
    assert len(harness.server.requests) == 2 and harness.loop.end_reason == EndReason.BUDGET
    assert output.extra_fields["loop_spans"][0][1] == BUDGET
    assert harness.reports == []  # a validation's episodes reach no training metric
