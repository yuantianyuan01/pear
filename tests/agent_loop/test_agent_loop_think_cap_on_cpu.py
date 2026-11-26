# The cap on a turn's thinking (a tool config's turn_think_cap and turn_answer_allowance): a turn that reaches it gets
# PearAgentLoop.THINK_CLOSE, untrained, which opens the json block, then its answer inside the block; verl's own
# generating state runs on a scripted server
import asyncio
import json
import os
import types

import numpy as np
import pytest
from omegaconf import OmegaConf

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.episode import EndReason, Episode
from pear.envs.libero.env import LiberoEnv
from pear.models.qwen3_5.tool_parser import Qwen3_8ToolParser
from pear.monitor.behavior import BehaviorWindow, EnvClassSpec
from pear.monitor.progress_tracker import ProgressTracker
from pear.utils.system_utils import host_pid
from repository import REPO
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder
from verl.workers.rollout.replica import TokenOutput

ENV_CLASS = "tests.ReachingEnv"  # the env class of the row's tool, which its row selects
THINK_END_ID = 0x110000  # the harness tokenizer's one token for </think>, past every character's code point
CAP, ALLOWANCE = 200, 150  # the tool's turn_think_cap and turn_answer_allowance: an answer (ANSWER) fits in either
BUDGET = 1_000  # the episode's response tokens
PROMPT = "the system prompt and the first frames"
LOG_PROB, K = -0.5, 3  # every generated token's log-prob, and the sampler's top-k heads
STILL_ARM = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
REACH = {"arm": {**STILL_ARM, "z": -15.9}, "gripper": {"width": 0.0}}  # the first turn's action
GRASP = {"arm": STILL_ARM, "gripper": {"width": -1.0}}  # the second's, which ends the episode
LONG_THINKING = "The bowl is left of the plate, so " * 10  # past the cap, never closed
# the same after a draft of an action, which a parse of the thinking alone would take for the answer
DRAFTING = "A first idea, ```json\n" + json.dumps(GRASP) + "\n```, but " + LONG_THINKING
ANSWER = "\n```json\n" + json.dumps(REACH) + "\n```"  # what follows a turn's thinking
CAPPED_ANSWER = json.dumps(REACH) + "\n```"  # what follows THINK_CLOSE, whose json block it goes on with and closes
THINK_CLOSE = PearAgentLoop.THINK_CLOSE.format(think_end="</think>")
MIXED_TOOL_CONFIG = REPO / "examples/models/qwen3_8_27b_pear/train/libero_galaxea_dojo_tool_config.yaml"


def tokens(text: str) -> list[int]:
    """The text as the harness's tokenizer has it: a token per character, </think> one token."""
    token_ids = []
    for index, part in enumerate(text.split("</think>")):
        token_ids += [THINK_END_ID] * (index > 0) + [ord(character) for character in part]

    return token_ids


def decoded(token_ids) -> str:
    """The harness tokenizer's text of the tokens."""
    return "".join("</think>" if token_id == THINK_END_ID else chr(token_id) for token_id in token_ids)


class CharacterTokenizer:
    """The model's tokenizer as the harness has it (tokens, decoded)."""

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False  # THINK_CLOSE goes into a turn as it is
        return tokens(text)

    def decode(self, token_ids) -> str:
        return decoded(token_ids)


class ScriptedServer:
    """verl's client of the replicas as a turn's generations reach it: each the next of ``texts`` as the harness
    tokenizer has it, cut at the request's max_tokens, every token of log-prob LOG_PROB and of sampler head 7s; the
    requests' prompts and max_tokens are kept."""

    def __init__(self, texts: list[str]) -> None:
        self.texts, self.requests = list(texts), []

    async def generate(self, request_id: str, prompt_ids: list[int], sampling_params: dict, **kwargs) -> TokenOutput:
        self.requests.append((list(prompt_ids), sampling_params["max_tokens"]))
        token_ids = tokens(self.texts.pop(0))[: sampling_params["max_tokens"]]
        versions = {"global_steps": 3, "min_global_steps": 3, "max_global_steps": 3}
        heads = {
            "response_topk_ids": np.full((len(token_ids), K), 7, dtype=np.int32),
            "response_topk_log_probs": np.full((len(token_ids), K), -1.0, dtype=np.float32),
        }
        return TokenOutput(
            token_ids=token_ids, log_probs=[LOG_PROB] * len(token_ids), extra_fields={**versions, **heads}
        )


class ReachingTool:
    """An environment tool whose episode the model's first action moves and whose second ends it, done with its
    reward; capped (turn_think_cap, turn_answer_allowance) unless ``capped`` is False."""

    env_class = types.SimpleNamespace(
        task_name=lambda env_args: "reach",
        __name__="ReachingEnv",
        SCHEMA=LiberoEnv.SCHEMA,
        OUTCOMES=("reached", "done"),
    )
    tool_schema = types.SimpleNamespace(function=types.SimpleNamespace(name=ENV_CLASS))

    def __init__(self, capped: bool = True) -> None:
        self.config = {"turn_think_cap": CAP, "turn_answer_allowance": ALLOWANCE} if capped else {}

    async def open(self, episode: Episode) -> tuple[list[dict], dict]:
        return [{"type": "text", "text": "the first frames"}], {"instruction": "pick up the bowl", "state": {}}

    def system_prompt(self, result: dict) -> str:
        return f"Your task: {result['instruction']}"

    async def step(self, episode: Episode, action: dict) -> tuple[list[dict] | None, dict]:
        done = action == GRASP
        result = {
            "actions": [[0.0] * 7],
            "rewards": [float(done)],
            "done": done,
            "outcome": "done" if done else "reached",
        }
        return (None if done else [{"type": "text", "text": "the next frames"}]), {**result, "state": {}, "executed": 1}

    async def close(self, episode: Episode) -> None:
        return


class CapHarness:
    """A PearAgentLoop of ReachingTool on ScriptedServer with verl's generating state (its merges, its parse of the
    json block, its assistant message), without verl's tokenizer or chat template: its constructor's state as the
    harness sets it."""

    def __init__(self, texts: list[str], tool: ReachingTool) -> None:
        self.server = ScriptedServer(texts)
        self.loop = object.__new__(PearAgentLoop)
        # what verl's constructor sets that a turn reads, the run's response length the episode's budget
        self.loop.server_manager = self.server
        self.loop.tokenizer = CharacterTokenizer()
        self.loop.tool_parser = Qwen3_8ToolParser(self.loop.tokenizer)
        self.loop.continuous_token_builder = ContinuousTokenBuilder(self.loop.tokenizer)
        self.loop.tools = {ENV_CLASS: tool}
        self.loop.max_assistant_turns = self.loop.max_user_turns = None
        self.loop.max_parallel_calls = 1
        self.loop.response_length = BUDGET
        self.loop.think_end_id = THINK_END_ID  # PearAgentLoop's constructor's
        self.loop.config = OmegaConf.create(
            {
                "run_dir": "/nowhere",
                "trajectory_dump": {"group_fraction": 0.0},
                "episode_frames": {"save": False},
                "loop_stop": False,
            }
        )

    def turn(self, used: int = 0) -> tuple[AgentState, AgentData]:
        """One generating turn of a trajectory of the tool (run's state), ``used`` response tokens of earlier turns
        before it."""
        tool = self.loop.tools[ENV_CLASS]
        self.loop.tool, self.loop.response_budget = tool, self.loop.response_length
        self.loop.think_cap = tool.config.get("turn_think_cap")
        self.loop.answer_allowance = tool.config.get("turn_answer_allowance")
        self.loop.think_close_ids = None if self.loop.think_cap is None else tokens(THINK_CLOSE)
        self.loop.loop_stop = False
        self.loop.episode, self.loop.end_reason, self.loop.seen_state = Episode({}), None, {}
        self.loop.turns, self.loop.turn_coords, self.loop.loop_spans = [], [], []
        agent_data = AgentData([{"role": "user", "content": "the frames"}], [], None, None, None, {}, "session", {})
        agent_data.prompt_ids = tokens(PROMPT) + [ord("e")] * used
        agent_data.response_mask, agent_data.response_logprobs = [1] * used, [LOG_PROB] * used
        agent_data.response_topk_ids = np.zeros((used, K), dtype=np.int32)
        agent_data.response_topk_log_probs = np.zeros((used, K), dtype=np.float32)

        async def generate() -> AgentState:
            self.loop.loop = asyncio.get_running_loop()  # verl's constructor takes the loop it runs on
            return await self.loop._handle_generating_state(agent_data, {"temperature": 1.0})

        return asyncio.run(generate()), agent_data


@pytest.fixture(autouse=True)
def no_turn_log(monkeypatch):
    monkeypatch.setenv("PEAR_LOG_TURNS", "0")  # the turn log of PEAR_LOG_DIR is under test in one test alone


def test_a_turn_cut_in_its_thinking_gets_the_close_untrained_then_its_answer_which_is_parsed():
    harness = CapHarness([DRAFTING, CAPPED_ANSWER], ReachingTool())

    state, agent_data = harness.turn()

    cut, close, answer = tokens(DRAFTING)[:CAP], tokens(THINK_CLOSE), tokens(CAPPED_ANSWER)
    assert len(cut) == CAP and THINK_END_ID not in cut
    # the thinking at the cap; the answer after the close, in the allowance
    assert harness.server.requests == [(tokens(PROMPT), CAP), (tokens(PROMPT) + cut + close, ALLOWANCE)]
    assert agent_data.prompt_ids == tokens(PROMPT) + cut + close + answer
    # the close is in the context but trained on in no way: mask 0, log-prob 0, the sampler's placeholder heads
    assert agent_data.response_mask == [1] * CAP + [0] * len(close) + [1] * len(answer)
    assert agent_data.response_logprobs == [LOG_PROB] * CAP + [0.0] * len(close) + [LOG_PROB] * len(answer)
    np.testing.assert_array_equal(agent_data.response_topk_ids[CAP : CAP + len(close)], [np.arange(K)] * len(close))
    np.testing.assert_allclose(agent_data.response_topk_log_probs[CAP : CAP + len(close)], -np.log(K))
    assert (agent_data.response_topk_ids[:CAP] == 7).all() and (
        agent_data.response_topk_ids[CAP + len(close) :] == 7
    ).all()
    # one assistant turn of one message, whose action is the json block the close opened, not the thinking's draft
    assert state == AgentState.PROCESSING_TOOLS
    assert [json.loads(call.arguments) for call in agent_data.tool_calls] == [REACH]
    assert agent_data.assistant_turns == 1
    text = decoded(cut) + THINK_CLOSE + CAPPED_ANSWER
    assert [(message["role"], message["content"]) for message in agent_data.messages[1:]] == [("assistant", text)]
    # the turn as the dump and the metrics have it: the close in its text, in none of its generated or thinking tokens
    [turn] = harness.loop.turns
    assert decoded(turn["token_ids"]) == text
    assert (turn["think_capped"], turn["gen_tokens"], turn["think_tokens"]) == (True, CAP + len(answer), CAP)


def test_a_capped_answer_of_only_the_object_and_the_closing_fence_parses_to_its_action():
    harness = CapHarness([LONG_THINKING, CAPPED_ANSWER], ReachingTool())

    state, agent_data = harness.turn()

    # the answer the parser reads, after the close's </think>, is one block: the close's opening fence, the model's
    # object and its closing fence
    assert decoded(agent_data.response_ids).rpartition("</think>")[2] == "\n\n```json\n" + json.dumps(REACH) + "\n```"
    assert (state, harness.loop.end_reason) == (AgentState.PROCESSING_TOOLS, None)
    assert [call.arguments for call in agent_data.tool_calls] == [json.dumps(REACH)]
    assert (harness.loop.turns[-1]["think_capped"], harness.loop.turns[-1]["parse_failure"]) == (True, None)


@pytest.mark.parametrize(
    "answer, action, parse_failure",
    [
        # with the action and the closing fence: the parse finds the block the repeat opens, an opening fence with no
        # object after it (the close's) being no block
        ("```json\n" + json.dumps(REACH) + "\n```", REACH, None),
        # without an action: no block, the parse failure of any answer without one, which ends the episode
        ("```json\nReach for the bowl.", None, "no ```json block found"),
    ],
)
def test_a_capped_answer_that_repeats_the_opening_fence_parses_as_any_answer_does(answer, action, parse_failure):
    harness = CapHarness([LONG_THINKING, answer], ReachingTool())

    state, agent_data = harness.turn()

    assert decoded(agent_data.response_ids).rpartition("</think>")[2] == "\n\n```json\n" + answer
    if action is None:
        assert (state, harness.loop.end_reason, agent_data.tool_calls) == (AgentState.TERMINATED, EndReason.PARSE, [])
    else:
        assert (state, harness.loop.end_reason) == (AgentState.PROCESSING_TOOLS, None)
        assert [json.loads(call.arguments) for call in agent_data.tool_calls] == [action]
    assert (harness.loop.turns[-1]["think_capped"], harness.loop.turns[-1]["parse_failure"]) == (True, parse_failure)


def test_a_turn_that_closes_its_thinking_within_the_cap_is_one_generation_as_without_a_cap():
    text = "The bowl is below.</think>" + ANSWER
    harness = CapHarness([text], ReachingTool())

    state, agent_data = harness.turn()

    assert harness.server.requests == [(tokens(PROMPT), CAP)]
    assert agent_data.prompt_ids == tokens(PROMPT) + tokens(text)
    assert agent_data.response_mask == [1] * len(tokens(text))
    assert (state, json.loads(agent_data.tool_calls[0].arguments)) == (AgentState.PROCESSING_TOOLS, REACH)
    [turn] = harness.loop.turns
    assert (turn["think_capped"], turn["gen_tokens"], turn["think_tokens"]) == (False, len(tokens(text)), 18)


def test_a_turn_of_a_tool_without_a_cap_thinks_as_long_as_the_budget_lets_it():
    harness = CapHarness([LONG_THINKING], ReachingTool(capped=False))

    state, agent_data = harness.turn(used=100)

    # the whole remaining budget, one generation, nothing injected: never closed, no json block, a parse failure
    assert harness.server.requests == [(tokens(PROMPT) + [ord("e")] * 100, BUDGET - 100)]
    assert agent_data.response_mask == [1] * (100 + len(LONG_THINKING))
    assert (state, harness.loop.end_reason) == (AgentState.TERMINATED, EndReason.PARSE)
    [turn] = harness.loop.turns
    assert (turn["think_capped"], turn["gen_tokens"], turn["think_tokens"]) == (False, *[len(LONG_THINKING)] * 2)


def test_a_turn_cut_in_its_answer_goes_on_in_the_allowance_with_nothing_injected():
    thinking = LONG_THINKING[: CAP - 50] + "</think>"  # closed 50 tokens before the cap, its answer longer
    harness = CapHarness([thinking + ANSWER, ANSWER[CAP - len(tokens(thinking)) :]], ReachingTool())

    state, agent_data = harness.turn()

    cut = tokens(thinking + ANSWER)[:CAP]
    assert harness.server.requests == [(tokens(PROMPT), CAP), (tokens(PROMPT) + cut, ALLOWANCE)]
    assert agent_data.prompt_ids == tokens(PROMPT) + tokens(thinking + ANSWER)
    assert agent_data.response_mask == [1] * len(tokens(thinking + ANSWER))
    # its action is its json block, which the cut began: the whole turn's parse, and its message
    assert (state, json.loads(agent_data.tool_calls[0].arguments)) == (AgentState.PROCESSING_TOOLS, REACH)
    assert [message["content"] for message in agent_data.messages[1:]] == [thinking + ANSWER]
    assert agent_data.assistant_turns == 1 and harness.loop.turns[-1]["think_capped"] is False


def test_the_answer_after_the_close_has_the_allowance_or_the_rest_of_the_budget_if_less():
    harness = CapHarness([LONG_THINKING, CAPPED_ANSWER], ReachingTool())
    close = tokens(THINK_CLOSE)
    used = BUDGET - CAP - len(close) - 10  # 10 tokens left after the close: fewer than the answer's

    state, agent_data = harness.turn(used)

    assert harness.server.requests[1][1] == 10
    assert len(agent_data.response_mask) == BUDGET  # the answer cut at the budget, which ends the episode
    assert (state, harness.loop.end_reason) == (AgentState.TERMINATED, EndReason.BUDGET)
    [turn] = harness.loop.turns
    assert (turn["think_capped"], turn["gen_tokens"], turn["think_tokens"]) == (True, CAP + 10, CAP)


def test_a_cut_without_room_for_the_close_and_an_answer_ends_the_episode_by_its_budget_keeping_no_close():
    harness = CapHarness([LONG_THINKING], ReachingTool())
    used = BUDGET - CAP - len(tokens(THINK_CLOSE))  # the close would fill the budget: no token of answer

    state, agent_data = harness.turn(used)

    assert len(harness.server.requests) == 1
    assert agent_data.response_mask == [1] * (used + CAP)
    assert (state, harness.loop.end_reason) == (AgentState.TERMINATED, EndReason.BUDGET)
    assert harness.loop.turns[-1]["think_capped"] is False


def test_a_cut_at_the_episode_s_budget_below_the_cap_ends_the_episode_with_no_close():
    harness = CapHarness([LONG_THINKING], ReachingTool())

    state, agent_data = harness.turn(used=BUDGET - CAP // 2)

    assert harness.server.requests == [(tokens(PROMPT) + [ord("e")] * (BUDGET - CAP // 2), CAP // 2)]
    assert (state, harness.loop.end_reason, harness.loop.turns[-1]["think_capped"]) == (
        AgentState.TERMINATED,
        EndReason.BUDGET,
        False,
    )


class EpisodeHarness(CapHarness):
    """PearAgentLoop.run of ReachingTool's two-action episode on verl's state machine: its prompt building and its
    merge of an observation stand in for verl's (the observation's tokens, mask 0), every episode dumped and its turns
    logged to PEAR_LOG_DIR."""

    OBSERVATION = "the next frames"

    def __init__(self, monkeypatch, run_dir, texts: list[str]) -> None:
        super().__init__(texts, ReachingTool())
        self.loop.config = OmegaConf.create(
            {
                "run_dir": str(run_dir),
                "trajectory_dump": {"group_fraction": 1.0},
                "episode_frames": {"save": False},
                "loop_stop": False,
            }
        )
        monkeypatch.delenv("PEAR_LOG_TURNS")
        monkeypatch.setenv("PEAR_LOG_DIR", str(run_dir))
        self.reports = []  # what the loop reported to the progress tracker of its launch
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
        return AgentState.GENERATING

    def run(self):
        async def run():
            self.loop.loop = asyncio.get_running_loop()
            extra_info = {"tool_selection": [ENV_CLASS], "env": json.dumps({"task": "reach"})}
            return await self.loop.run(
                {}, extra_info=extra_info, uid="group", global_steps=3, session_id=0, validation=False
            )

        return asyncio.run(run())


def test_an_episode_reports_its_capped_turns_and_counts_no_close_in_its_turns_tokens(monkeypatch, tmp_path):
    # the first turn's thinking reaches the cap, the second closes in time
    second = "Close the gripper.</think>\n```json\n" + json.dumps(GRASP) + "\n```"
    harness = EpisodeHarness(monkeypatch, tmp_path, [LONG_THINKING, CAPPED_ANSWER, second])

    output = harness.run()

    [record] = harness.reports
    assert (record["success"], record["end_reason"], record["capped_turns"]) == (True, "env", 1)
    # the step's metrics of the env class: one of its two turns capped, in its one episode
    window = BehaviorWindow([EnvClassSpec("ReachingEnv", True, ReachingTool.env_class.OUTCOMES)])
    window.add(record)
    assert {key: value for key, value in window.metrics().items() if "think_cap" in key} == {
        "rollout/think_cap/by_env/ReachingEnv/capped_episodes": 1,
        "rollout/think_cap/by_env/ReachingEnv/capped_turn_frac": 0.5,
    }
    assert output.extra_fields["turn_tokens"] == {
        "generated": [CAP + len(tokens(CAPPED_ANSWER)), len(tokens(second))],
        "thinking": [CAP, len("Close the gripper.")],
    }
    # the dump and the turn log mark the capped turn, whose text has the close
    with open(tmp_path / PearAgentLoop.DUMP_DIR_NAME / f"episodes-{host_pid()}.jsonl") as dump_file:
        [episode] = [json.loads(line) for line in dump_file]
    assert [(turn["think_capped"], turn["text"]) for turn in episode["turns"]] == [
        (True, LONG_THINKING[:CAP] + THINK_CLOSE + CAPPED_ANSWER),
        (False, second),
    ]
    with open(os.path.join(tmp_path, f"turns_{host_pid()}.jsonl")) as turn_log:
        assert [json.loads(line)["think_capped"] for line in turn_log] == [True, False]


def test_a_family_that_does_not_think_cannot_cap_its_turns_thinking(monkeypatch, tmp_path):
    harness = EpisodeHarness(monkeypatch, tmp_path, [])
    harness.loop.think_end_id = None

    with pytest.raises(ValueError, match="caps a turn's thinking .* has no THINK_END"):
        harness.run()


def test_the_mixed_run_caps_galaxea_dojo_s_turns_thinking_and_leaves_libero_s_uncapped():
    tools = OmegaConf.to_container(OmegaConf.load(MIXED_TOOL_CONFIG), resolve=False)["tools"]

    caps = {
        tool["config"]["env_class"].rpartition(".")[2]: (
            tool["config"].get("turn_think_cap"),
            tool["config"].get("turn_answer_allowance"),
        )
        for tool in tools
    }

    assert caps == {"StatefulLiberoEnv": (None, None), "GalaxeaDojoFrankaEnv": (6144, 1024)}
