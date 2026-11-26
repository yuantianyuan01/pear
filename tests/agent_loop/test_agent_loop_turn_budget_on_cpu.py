import asyncio
import types

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.episode import EndReason, Episode
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop

RESPONSE_LENGTH = 100_000  # the episode's token budget
USED = 40_000  # response tokens of the earlier turns
TURN_TOKENS = 32_769  # the tokens of one long turn, within the budget that remains
THINK_END_ID = 2  # the tokenizer's </think>, which no turn here generates


class FakeGeneration:
    """The base class's generation step: records the allowance it got and generates a set number of tokens."""

    def __init__(self, tokens: int | None) -> None:
        self.tokens = tokens  # None: all of the allowance
        self.max_tokens = None

    async def __call__(self, agent_data, sampling_params, ignore_termination=False) -> AgentState:
        self.max_tokens = sampling_params["max_tokens"]
        generated = self.max_tokens if self.tokens is None else self.tokens
        agent_data.response_ids = [1] * generated
        agent_data.response_mask = agent_data.response_mask + [1] * generated
        agent_data.extra_fields["max_global_steps"] = 0  # the replicas' weights, as verl's client stamps them
        return AgentState.TERMINATED


class TurnHarness:
    """One generating turn of a PearAgentLoop without tools or server: only the turn's budgeting runs."""

    def __init__(self, monkeypatch, tokens: int | None) -> None:
        monkeypatch.setenv("PEAR_LOG_TURNS", "0")  # the turn log of PEAR_LOG_DIR is not under test
        self.generation = FakeGeneration(tokens)
        monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", self.generation)

        self.loop = object.__new__(PearAgentLoop)
        self.loop.response_budget, self.loop.think_cap = RESPONSE_LENGTH, None  # no cap on a turn's thinking
        self.loop.loop_stop = False
        self.loop.end_reason = None
        self.loop.episode, self.loop.seen_state, self.loop.turns, self.loop.turn_coords = Episode({}), None, [], []
        self.loop.loop_spans = []
        self.loop.think_end_id = THINK_END_ID
        self.loop.tokenizer = types.SimpleNamespace(decode=lambda token_ids: "x" * len(token_ids))
        self.loop.tool_parser = types.SimpleNamespace(THINK_END="</think>")
        self.agent_data = types.SimpleNamespace(
            messages=[], response_mask=[1] * USED, response_ids=[], tool_calls=["the action"], extra_fields={}
        )

    def run(self) -> AgentState:
        async def run() -> AgentState:
            self.loop.loop = asyncio.get_running_loop()  # verl's constructor takes the loop it runs on
            return await self.loop._handle_generating_state(self.agent_data, {"temperature": 1.0})

        return asyncio.run(run())


def test_a_turn_may_use_the_whole_remaining_budget(monkeypatch):
    harness = TurnHarness(monkeypatch, tokens=TURN_TOKENS)

    state = harness.run()

    assert harness.generation.max_tokens == RESPONSE_LENGTH - USED
    assert state == AgentState.PROCESSING_TOOLS
    assert harness.loop.end_reason is None


def test_a_turn_that_spends_the_budget_ends_the_episode_by_budget(monkeypatch):
    harness = TurnHarness(monkeypatch, tokens=None)

    state = harness.run()

    assert state == AgentState.TERMINATED
    assert harness.loop.end_reason is EndReason.BUDGET
    # cut before it closed its thinking: all of the turn is thinking
    [turn] = harness.loop.turns
    assert turn["think_tokens"] == turn["gen_tokens"] == RESPONSE_LENGTH - USED
