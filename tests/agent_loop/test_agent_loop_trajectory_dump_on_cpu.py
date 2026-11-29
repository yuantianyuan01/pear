import asyncio
import datetime
import json
import os
import random
import subprocess
import sys
import types
import uuid

import pytest
from omegaconf import OmegaConf

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.episode import Episode
from pear.agent_loop.protocol import InvalidAction
from pear.agent_loop.tool_parser import NoToolCall
from pear.envs.libero.env import LiberoEnv
from pear.monitor.behavior import move
from pear.monitor.progress_tracker import ProgressTracker
from pear.utils.system_utils import host_pid
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop

ENV_CLASS = "tests.ReachingEnv"  # the env class of the row's tool, which its row selects
ENV_ARGS = {"suite": "libero_goal", "task_id": 3, "trial_id": 45}
GROUP_UID = "the row's prompt group"
STEP = 7  # the trainer's step at the group's dispatch
POLICY_VERSIONS = (6, 7)  # the replicas' weights at the first and the second turn: a weight sync came in between
STATES = [{"arm": {"z": 25.9}}, {"arm": {"z": 10.0}}]  # the robot's state at the open and after the first action
STILL_ARM = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
REACH = {"arm": {**STILL_ARM, "z": -15.9}, "gripper": {"width": 0.0}}  # the first turn's action
GRASP = {"arm": STILL_ARM, "gripper": {"width": -1.0}}  # the second's
REACH_ACTIONS = [[0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0]] * 2  # the native actions the first action executed
GRASP_ACTIONS = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]
TEXTS = [
    "The bowl is below.</think>\n```json\n" + json.dumps(REACH) + "\n```",
    "Close the gripper.</think>\n```json\n" + json.dumps(GRASP) + "\n```",
]
THINK_END_ID = 0x110000  # the tokenizer's one token for </think>, past every character's code point
FRACTION = 0.1  # of the groups dumped
UID_N = 20_000  # uids drawn to measure the dumped share
SHARE_TOLERANCE = 0.012  # about five standard deviations of the share of UID_N draws at FRACTION


def tokens(text: str) -> list[int]:
    """The text as the harness's tokenizer has it: a token per character, </think> one token."""
    thinking, think_end, answer = text.partition("</think>")

    return [*map(ord, thinking), *([THINK_END_ID] if think_end else []), *map(ord, answer)]


def decoded(token_ids) -> str:
    """The harness tokenizer's text of the tokens."""
    return "".join("</think>" if token_id == THINK_END_ID else chr(token_id) for token_id in token_ids)


class ReachingTool:
    """An environment tool whose episode the model's first action moves and whose second ends it: done, with the
    reward when ``succeeds``; an ``invalid`` second action is no action of its schema."""

    env_class = types.SimpleNamespace(
        task_name=lambda env_args: f"task {env_args['task_id']}",
        __name__="ReachingEnv",
        SCHEMA=LiberoEnv.SCHEMA,
        OUTCOMES=("reached", "done"),
    )
    config = {}  # the tool config's entries: no response_budget
    tool_schema = None  # what the answer parser is given, unread by ScriptedParser

    def __init__(self, succeeds: bool = True, invalid: bool = False) -> None:
        self.succeeds, self.invalid = succeeds, invalid

    async def open(self, episode: Episode) -> tuple[list[dict], dict]:
        return [{"type": "text", "text": "the first frames"}], {"instruction": "pick up the bowl", "state": STATES[0]}

    def system_prompt(self, result: dict) -> str:
        return f"Your task: {result['instruction']}"

    async def step(self, episode: Episode, action: dict) -> tuple[list[dict] | None, dict]:
        if action == GRASP and self.invalid:
            raise InvalidAction("'gripper' must give exactly its quantities width")
        if action == REACH:
            result = {"actions": REACH_ACTIONS, "rewards": [0.0, 0.0], "done": False, "outcome": "reached"}
            return [{"type": "text", "text": "the next frames"}], {**result, "state": STATES[1], "executed": 2}
        result = {"actions": GRASP_ACTIONS, "rewards": [float(self.succeeds)], "done": True, "outcome": "done"}
        return None, {**result, "state": None, "executed": 1}

    async def close(self, episode: Episode) -> None:
        return


class ScriptedParser:
    """The answer parser of a turn without a json block."""

    THINK_END = "</think>"

    async def parse(self, response_ids: list[int], tools: list) -> None:
        text = decoded(response_ids)
        raise NoToolCall("no json block", text, text)


class DumpHarness:
    """PearAgentLoop.run on verl's state machine without tokenizer or server: the base class's prompt building and
    generation stand in for verl's (each generated turn the next of ``texts``, one token per character but </think>, its
    tool call the turn's json block), and the tokenizer decodes the tokens back."""

    def __init__(self, monkeypatch, run_dir, fraction: float, tool: ReachingTool, texts: list[str]) -> None:
        monkeypatch.setenv("PEAR_LOG_TURNS", "0")  # the turn log of PEAR_LOG_DIR is not under test
        self.reports = []  # what the loop reported to the progress tracker of its launch, its run directory's

        def report(report_run_dir: str, record: dict) -> None:
            assert report_run_dir == str(run_dir)
            self.reports.append(record)

        monkeypatch.setattr(ProgressTracker, "report_trajectory", staticmethod(report))
        self.faults = []  # the faults the loop reported to the tracker of its launch

        def report_fault(fault_run_dir: str, message: str) -> None:
            assert fault_run_dir == str(run_dir)
            self.faults.append(message)

        monkeypatch.setattr(ProgressTracker, "report_fault", staticmethod(report_fault))
        monkeypatch.setattr(ToolAgentLoop, "run", self.base_run)
        monkeypatch.setattr(ToolAgentLoop, "_handle_pending_state", self.build_prompt)
        monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", self.generate)
        self.texts = list(texts)

        self.loop = object.__new__(PearAgentLoop)
        self.loop.config = OmegaConf.create(
            {
                "run_dir": str(run_dir),
                "trajectory_dump": {"group_fraction": fraction},
                "episode_frames": {"save": False},
                "loop_stop": False,
            }
        )
        self.loop.tools = {ENV_CLASS: tool}
        self.loop.response_length = 100_000
        self.loop.tokenizer = types.SimpleNamespace(decode=decoded)
        self.loop.think_end_id = THINK_END_ID
        self.loop.tool_parser = ScriptedParser()
        self.loop._resume_generating = self.resume

    @staticmethod
    async def base_run(loop, sampling_params, **kwargs):
        """verl's state machine (ToolAgentLoop.run) over the loop's own states."""
        agent_data = types.SimpleNamespace(
            messages=[], metrics={}, extra_fields={}, response_mask=[], response_ids=[], tool_calls=[]
        )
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
        agent_data.prompt_ids = []
        return AgentState.GENERATING

    async def generate(self, agent_data, sampling_params, ignore_termination=False) -> AgentState:
        """A turn: the next text, generated on the next policy version; verl keeps the first turn's extra fields and the
        latest version."""
        text = self.texts.pop(0)
        version = POLICY_VERSIONS[1 if agent_data.extra_fields else 0]
        if not agent_data.extra_fields:
            agent_data.extra_fields.update(min_global_steps=version, max_global_steps=version)
        agent_data.extra_fields["max_global_steps"] = version
        agent_data.response_ids = tokens(text)
        agent_data.response_mask = agent_data.response_mask + [1] * len(agent_data.response_ids)
        block = text.partition("```json\n")[2].partition("\n```")[0]
        agent_data.tool_calls = [types.SimpleNamespace(arguments=block)] if block else []
        return AgentState.PROCESSING_TOOLS

    @staticmethod
    async def resume(agent_data, message: dict) -> AgentState:
        return AgentState.GENERATING

    def run(self, validation: bool = False) -> list[dict]:
        """The episode of the row, then the dumped episodes of the run directory."""

        async def run():
            self.loop.loop = asyncio.get_running_loop()  # verl's constructor takes the loop it runs on
            extra_info = {"tool_selection": [ENV_CLASS], "env": json.dumps(ENV_ARGS)}
            row = {"uid": GROUP_UID, "global_steps": STEP, "session_id": 5, "validation": validation}
            return await self.loop.run({}, extra_info=extra_info, **row)

        self.output = asyncio.run(run())
        dump_dir = os.path.join(self.loop.config.run_dir, PearAgentLoop.DUMP_DIR_NAME)
        if not os.path.exists(dump_dir):
            return []

        assert os.listdir(dump_dir) == [f"episodes-{host_pid()}.jsonl"]  # this process's file, by its host and pid
        with open(os.path.join(dump_dir, f"episodes-{host_pid()}.jsonl")) as dump_file:
            return [json.loads(line) for line in dump_file]


def test_a_group_is_dumped_or_not_by_its_uid_alone_in_every_process():
    draws = random.Random(0)
    uids = [uuid.UUID(int=draws.getrandbits(128), version=4).hex for _ in range(200)]
    decisions = [PearAgentLoop.dumps_group(uid, False, 0.5) for uid in uids]
    program = (
        "import json, sys; from pear.agent_loop.agent_loop import PearAgentLoop; "
        "print(json.dumps([PearAgentLoop.dumps_group(uid, False, 0.5) for uid in json.loads(sys.argv[1])]))"
    )

    # another process with another hash seed: the n trajectories of a group run in several agent-loop processes
    other_process = subprocess.run(
        [sys.executable, "-c", program, json.dumps(uids)],
        env={**os.environ, "PYTHONHASHSEED": "123"},
        capture_output=True,
        text=True,
        check=True,
    )

    assert json.loads(other_process.stdout) == decisions
    assert decisions == [PearAgentLoop.dumps_group(uid, False, 0.5) for uid in uids]
    assert 0 < sum(decisions) < len(uids)


def test_the_share_of_the_groups_dumped_is_the_fraction():
    draws = random.Random(1)
    uids = [uuid.UUID(int=draws.getrandbits(128), version=4).hex for _ in range(UID_N)]

    share = sum(PearAgentLoop.dumps_group(uid, False, FRACTION) for uid in uids) / UID_N

    assert share == pytest.approx(FRACTION, abs=SHARE_TOLERANCE)
    assert not any(PearAgentLoop.dumps_group(uid, False, 0.0) for uid in uids[:1000])
    assert all(PearAgentLoop.dumps_group(uid, False, 1.0) for uid in uids[:1000])


def test_every_validation_episode_is_dumped_while_the_dump_is_on():
    uid = next(
        uid for uid in (uuid.uuid4().hex for _ in range(1000)) if not PearAgentLoop.dumps_group(uid, False, 0.01)
    )

    assert PearAgentLoop.dumps_group(uid, True, 0.01)
    assert not PearAgentLoop.dumps_group(uid, True, 0.0)


def test_a_dumped_episode_is_one_line_with_every_turn_s_text_action_state_outcome_and_native_actions(
    monkeypatch, tmp_path
):
    harness = DumpHarness(monkeypatch, tmp_path, 1.0, ReachingTool(succeeds=True), TEXTS)

    [episode] = harness.run()

    turns = episode.pop("turns")
    episode_uid = episode.pop("episode_uid")
    assert len(episode_uid) == 32  # the Episode's own uid, which the call log and the turn log name it by
    # the episode's end with its time zone, the same as its EPISODE_END record's
    ended_at = episode.pop("ended_at")
    assert datetime.datetime.fromisoformat(ended_at).tzinfo is not None
    assert [report["ended_at"] for report in harness.reports] == [ended_at]
    assert [report["episode_uid"] for report in harness.reports] == [episode_uid]
    assert episode == {
        "validation": False,
        "step": STEP,
        "min_policy_version": POLICY_VERSIONS[0],
        "max_policy_version": POLICY_VERSIONS[1],
        "uid": GROUP_UID,
        "session_id": 5,
        "env": ENV_ARGS,
        "success": True,
        "done": True,
        "end_reason": "env",
        "num_turns": 2,
        "executed_steps": 3,
    }
    assert turns == [
        {
            "turn": 0,
            "policy_version": POLICY_VERSIONS[0],
            "obs_steps": 0,
            "state": STATES[0],
            "gen_tokens": len(tokens(TEXTS[0])),
            "think_tokens": len("The bowl is below."),
            "think_capped": False,
            "loop_tokens": 0,
            "top_word_density": 250.0,  # the thinking's 4 words, none repeated
            "top_token_density": 1000.0 * 3 / 18,  # 3 spaces in 18 characters
            "action": REACH,
            "parse_failure": None,
            "outcome": "reached",
            "executed": 2,
            "native_actions": REACH_ACTIONS,
            "text": TEXTS[0],
        },
        {
            "turn": 1,
            "policy_version": POLICY_VERSIONS[1],
            "obs_steps": 2,
            "state": STATES[1],
            "gen_tokens": len(tokens(TEXTS[1])),
            "think_tokens": len("Close the gripper."),
            "think_capped": False,
            "loop_tokens": 0,
            "top_word_density": 1000 / 3,
            "top_token_density": 1000.0 * 3 / 18,  # 3 'e's / 3 'r's in 18 characters
            "action": GRASP,
            "parse_failure": None,
            "outcome": "done",
            "executed": 1,
            "native_actions": GRASP_ACTIONS,
            "text": TEXTS[1],
        },
    ]
    # a replay executes the turns' native actions in order from the episode's open
    assert [action for turn in turns for action in turn["native_actions"]] == REACH_ACTIONS + GRASP_ACTIONS
    assert [report["validation"] for report in harness.reports] == [False]
    # the behavior metrics' top-word densities, the turns' (pear.monitor.behavior.top_word_density)
    assert [report["top_word_densities"] for report in harness.reports] == [[250.0, 1000 / 3]]


@pytest.mark.parametrize(
    ("tool", "texts", "parse_failure"),
    [
        (ReachingTool(invalid=True), TEXTS, "'gripper' must give exactly its quantities width"),
        (ReachingTool(), [TEXTS[0], "No action this time."], "no json block"),
    ],
    ids=["invalid action", "no json block"],
)
def test_a_turn_without_a_usable_action_is_dumped_with_the_reason(monkeypatch, tmp_path, tool, texts, parse_failure):
    harness = DumpHarness(monkeypatch, tmp_path, 1.0, tool, texts)

    [episode] = harness.run()

    last_turn = episode["turns"][-1]
    assert (episode["end_reason"], episode["success"], episode["num_turns"]) == ("parse", False, 2)
    assert last_turn["parse_failure"] == parse_failure
    assert (last_turn["outcome"], last_turn["executed"], last_turn["native_actions"]) == (None, 0, [])
    assert last_turn["action"] == (GRASP if texts == TEXTS else None)


def test_a_validation_episode_is_dumped_as_one_and_not_counted_as_training_progress(monkeypatch, tmp_path):
    harness = DumpHarness(monkeypatch, tmp_path, 0.01, ReachingTool(), TEXTS)

    [episode] = harness.run(validation=True)

    assert episode["validation"] is True
    assert harness.reports == []  # the progress tracker counts the training's episodes alone


@pytest.mark.parametrize("validation", [False, True])
def test_without_the_dump_nothing_is_written(monkeypatch, tmp_path, validation):
    harness = DumpHarness(monkeypatch, tmp_path, 0.0, ReachingTool(), TEXTS)

    assert harness.run(validation=validation) == []
    assert list(tmp_path.iterdir()) == []


def test_a_trajectory_carries_the_generated_and_the_thinking_tokens_of_each_turn(monkeypatch, tmp_path):
    # the second turn never closes its thinking and has no json block: the episode ends by a parse failure
    texts = [TEXTS[0], "The bowl may be further left, let me look again"]
    harness = DumpHarness(monkeypatch, tmp_path, 0.0, ReachingTool(), texts)

    harness.run()

    [record] = harness.reports
    assert record["end_reason"] == "parse"
    # a turn's thinking is what comes before its </think>, all of a turn without one
    assert harness.output.extra_fields["turn_tokens"] == {
        "generated": [len(tokens(TEXTS[0])), len(texts[1])],
        "thinking": [len("The bowl is below."), len(texts[1])],
    }


def test_a_training_episode_reports_the_coordinates_in_its_turns_thinking_and_the_actions_carried_out(
    monkeypatch, tmp_path
):
    # the first turn's thinking places two things, its answer one more; the second turn's json block is no action
    texts = [
        "The bowl at (120, 45), the plate at ( 300,99 ).</think>Go to (10, 20):\n```json\n"
        + json.dumps(REACH)
        + "\n```"
    ]
    harness = DumpHarness(monkeypatch, tmp_path, 0.0, ReachingTool(invalid=True), texts + TEXTS[1:])

    harness.run()

    [record] = harness.reports
    assert record["turn_coords"] == [2, 0]
    assert record["moves"] == [move(REACH, 2, "reached")]  # the action that was none carried out nothing
    assert record["env_class"] == "ReachingEnv"  # its tool's env class, by which the metrics split a run's families


class TwoArmTool(ReachingTool):
    """The tool of a family whose actions are none of one arm's."""

    env_class = types.SimpleNamespace(
        task_name=ReachingTool.env_class.task_name,
        __name__="TwoArmEnv",
        SCHEMA={"left_arm": ("x",), "right_arm": ("x",), "clock": ("time",)},
        OUTCOMES=("reached",),  # its "done" no move metric reads: no outcome of a two-arm family is checked
    )


def test_a_family_of_another_schema_than_one_arm_s_reports_no_action_for_the_move_metrics(monkeypatch, tmp_path):
    harness = DumpHarness(monkeypatch, tmp_path, 0.0, TwoArmTool(), TEXTS)

    harness.run()

    [record] = harness.reports
    assert (record["env_class"], record["turn_coords"], record["moves"]) == ("TwoArmEnv", [0, 0], [])


class OffScriptTool(ReachingTool):
    """The tool of a one-arm family whose env ends an action by an outcome its controller does not name."""

    async def step(self, episode: Episode, action: dict) -> tuple[list[dict] | None, dict]:
        content, result = await super().step(episode, action)
        return content, {**result, "outcome": "teleported"}


def test_an_action_of_a_one_arm_family_ended_by_an_outcome_it_does_not_name_fails_its_episode(monkeypatch, tmp_path):
    harness = DumpHarness(monkeypatch, tmp_path, 0.0, OffScriptTool(), TEXTS)

    with pytest.raises(
        ValueError, match=r"ReachingEnv ended by 'teleported', none of its OUTCOMES \('reached', 'done'\)"
    ):
        harness.run()
    assert harness.reports == []  # at its first action: no record of it reaches the metrics
    # the run's end, which the trainer raises at its next sample or wait for a batch
    assert harness.faults == [
        "an action of ReachingEnv ended by 'teleported', none of its OUTCOMES ('reached', 'done')"
    ]


class Vocabulary:
    """A tokenizer's conversions between its tokens and their ids: a token not among them converts to
    ``unknown_id`` (the unknown token's id, or None for a tokenizer without one)."""

    UNKNOWN = "<unk>"

    def __init__(self, unknown_id: int | None) -> None:
        self.ids = {"</think>": THINK_END_ID, self.UNKNOWN: 0}
        self.unknown_id = unknown_id

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self.ids[token] if token in self.ids else self.unknown_id

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return {value: token for token, value in self.ids.items()}[token_id]


def built_loop(monkeypatch, tokenizer, think_end: str | None) -> PearAgentLoop:
    """A PearAgentLoop built on ``tokenizer`` and a family's parser whose THINK_END is ``think_end``."""

    def base_init(loop, *args, **kwargs):
        # what verl's constructor sets that PearAgentLoop's reads: the model's tokenizer and the family's parser
        loop.tokenizer = tokenizer
        loop.tool_parser = types.SimpleNamespace(THINK_END=think_end)

    monkeypatch.setattr(ToolAgentLoop, "__init__", base_init)

    return PearAgentLoop()


def test_a_loop_ends_a_turn_s_thinking_at_the_token_of_its_parser_s_think_end(monkeypatch):
    assert built_loop(monkeypatch, Vocabulary(unknown_id=0), "</think>").think_end_id == THINK_END_ID


@pytest.mark.parametrize("unknown_id", [0, None], ids=["the unknown token's id", "none"])
def test_a_loop_refuses_a_think_end_that_is_no_token_of_the_vocabulary(monkeypatch, unknown_id):
    with pytest.raises(ValueError, match="is no token of the tokenizer's vocabulary"):
        built_loop(monkeypatch, Vocabulary(unknown_id), "</reasoning>")


def test_a_family_without_think_end_does_not_think(monkeypatch, tmp_path):
    # no token to look up: its tokenizer is not asked
    assert built_loop(monkeypatch, types.SimpleNamespace(), None).think_end_id is None
    harness = DumpHarness(monkeypatch, tmp_path, 0.0, ReachingTool(), TEXTS)
    harness.loop.think_end_id = None

    harness.run()

    assert harness.output.extra_fields["turn_tokens"] == {
        "generated": [len(tokens(text)) for text in TEXTS],
        "thinking": [0, 0],
    }


def test_a_session_played_again_after_a_resume_is_dumped_again_both_ends_in_order(monkeypatch, tmp_path):
    # a resumed run plays again the sessions that ended after its checkpoint: the same group's uid and session id
    harness = DumpHarness(monkeypatch, tmp_path, 1.0, ReachingTool(), TEXTS * 2)

    harness.run()
    first, again = harness.run()

    assert (first["uid"], first["session_id"]) == (again["uid"], again["session_id"])
    assert first["episode_uid"] != again["episode_uid"]
    assert datetime.datetime.fromisoformat(first["ended_at"]) < datetime.datetime.fromisoformat(again["ended_at"])


def test_a_looping_turn_s_span_reaches_the_trainer_the_tracker_the_dump_and_the_turn_log(monkeypatch, tmp_path):
    # the second turn repeats " pinch" before its action: a loop of period 6 (a token per character), from the second
    # " pinch" to the last, its answer none of it
    looping = "Close the gripper" + " pinch" * 400 + ".</think>\n```json\n" + json.dumps(GRASP) + "\n```"
    harness = DumpHarness(monkeypatch, tmp_path, 1.0, ReachingTool(succeeds=True), [TEXTS[0], looping])
    monkeypatch.delenv("PEAR_LOG_TURNS")
    monkeypatch.setenv("PEAR_LOG_DIR", str(tmp_path))

    [episode] = harness.run()

    first_n, onset, end = (
        len(tokens(TEXTS[0])),
        len("Close the gripper pinch"),
        len("Close the gripper" + " pinch" * 400),
    )
    loop_tokens = end - onset
    assert harness.output.extra_fields["loop_spans"] == [[first_n + onset, first_n + end]]
    [report] = harness.reports
    assert (report["success"], report["loop_turns"], report["loop_tokens"]) == (True, 1, loop_tokens)
    assert [turn["loop_tokens"] for turn in episode["turns"]] == [0, loop_tokens]
    with open(tmp_path / f"turns_{host_pid()}.jsonl") as turn_log:
        assert [json.loads(line)["loop"] for line in turn_log] == [False, True]
