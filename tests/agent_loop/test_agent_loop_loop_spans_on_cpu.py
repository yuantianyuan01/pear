# A looping turn's spans (PearAgentLoop._handle_generating_state): each loop's (pear.agent_loop.repetition) from its
# onset to its last repeat, in the response's positions, which the repetition penalty takes
import asyncio
import types

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.episode import Episode
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop

USED_MASK = [1] * 300 + [0] * 200 + [1] * 100  # the response before the turn: generated turns and an observation
PINCH, CLOSED = 7, 8  # two words' tokens


def text(n: int, first: int = 1000) -> list[int]:
    """n tokens of ordinary text."""
    return list(range(first, first + n))


class FakeGeneration:
    """The base class's generation step: the turn's tokens and their mask (1 generated, 0 injected) as given."""

    def __init__(self, token_ids: list[int], mask: list[int]) -> None:
        self.token_ids, self.mask = token_ids, mask

    async def __call__(self, agent_data, sampling_params, ignore_termination=False) -> AgentState:
        agent_data.response_ids = list(self.token_ids)
        agent_data.response_mask = agent_data.response_mask + self.mask
        agent_data.extra_fields["max_global_steps"] = 0
        return AgentState.TERMINATED


def turn(monkeypatch, token_ids: list[int], mask: list[int] | None = None) -> PearAgentLoop:
    """One generating turn of a PearAgentLoop after USED_MASK's tokens, its tokens and mask as given (all generated
    unless ``mask``); the loop's state after it."""
    monkeypatch.setenv("PEAR_LOG_TURNS", "0")
    monkeypatch.setattr(
        ToolAgentLoop, "_handle_generating_state", FakeGeneration(token_ids, mask or [1] * len(token_ids))
    )
    loop = object.__new__(PearAgentLoop)
    loop.response_budget, loop.think_cap, loop.loop_stop = 100_000, None, False
    loop.end_reason, loop.episode, loop.seen_state = None, Episode({}), None
    loop.turns, loop.turn_coords, loop.loop_spans = [], [], []
    loop.think_end_id = None
    loop.tokenizer = types.SimpleNamespace(decode=lambda token_ids: "x" * len(token_ids))
    loop.tool_parser = types.SimpleNamespace(THINK_END=None)
    agent_data = types.SimpleNamespace(
        messages=[], response_mask=list(USED_MASK), response_ids=[], tool_calls=["the action"], extra_fields={}
    )

    async def generate() -> None:
        loop.loop = asyncio.get_running_loop()
        await loop._handle_generating_state(agent_data, {"temperature": 1.0})

    asyncio.run(generate())
    return loop


def test_a_loop_s_span_runs_from_its_onset_to_its_last_repeat_in_the_response(monkeypatch):
    # thinking, a loop it leaves, then its recovery and its answer: none of them of the span
    tokens = text(400) + [PINCH] * 1500 + text(100, first=5000)

    loop = turn(monkeypatch, tokens)

    used = len(USED_MASK)
    assert loop.loop_spans == [[used + 401, used + 1900]]
    assert loop.turns[-1]["loop_tokens"] == 1499


def test_a_capped_turn_s_loop_ends_before_the_close_and_the_answer(monkeypatch):
    # a loop to the cap, THINK_CLOSE's 26 tokens injected (mask 0), the answer
    tokens = text(600) + [PINCH] * 1200 + text(26, first=4000) + text(100, first=5000)
    mask = [1] * 1800 + [0] * 26 + [1] * 100

    loop = turn(monkeypatch, tokens, mask)

    used = len(USED_MASK)
    assert loop.loop_spans == [[used + 601, used + 1800]]
    assert loop.turns[-1]["loop_tokens"] == 1199


def test_each_loop_of_a_turn_is_a_span_of_its_own(monkeypatch):
    tokens = text(300) + [PINCH] * 1200 + text(800, first=3000) + [CLOSED] * 1500 + text(100, first=9000)

    loop = turn(monkeypatch, tokens)

    used = len(USED_MASK)
    assert loop.loop_spans == [[used + 301, used + 1500], [used + 2301, used + 3800]]
    assert loop.turns[-1]["loop_tokens"] == 1199 + 1499


def test_a_turn_without_a_loop_has_no_span(monkeypatch):
    loop = turn(monkeypatch, text(3000))

    assert (loop.loop_spans, loop.turns[-1]["loop_tokens"]) == ([], 0)
