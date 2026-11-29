import array
import collections
import importlib
import inspect
import math
import random
import re
from typing import Any

import numpy as np
import pytest

from pear.envs.libero.env import LiberoEnv
from pear.envs.robodojo.env import RoboDojoEnv
from pear.monitor.behavior import (
    BehaviorWindow,
    EnvClassSpec,
    is_one_arm,
    move,
    top_token_density,
    top_word_density,
    turn_coords,
)
from pear.monitor.rollout_window import RolloutWindows, window_stats

ROLLOUT_N = 2  # the episodes of a prompt group
FAMILIES = (
    "libero",
    "libero_plus",
    "libero_pro",
    "robolab",
    "robodojo",
    "galaxea_dojo",
    "robouniverse",
)  # the packages of pear/envs with env classes
STILL = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}  # an arm change of nothing
ARM = ("x", "y", "z", "roll", "pitch", "yaw")


class FrankaEnv:
    """A one-arm family whose action has a clock's wait beside the arm and the gripper, and controller outcomes of
    its own."""

    SCHEMA = {"arm": ARM, "gripper": ("width",), "clock": ("time",)}
    OUTCOMES = ("reached", "stopped", "done")


class ArxEnv:
    """A two-arm family with a clock."""

    SCHEMA = {
        "left_arm": ARM,
        "right_arm": ARM,
        "left_gripper": ("width",),
        "right_gripper": ("width",),
        "clock": ("time",),
    }
    OUTCOMES = ("reached", "stopped", "done")


ENV_CLASSES = [EnvClassSpec.of(LiberoEnv)]  # a LIBERO run's tool config's
MIXED = [EnvClassSpec.of(LiberoEnv), EnvClassSpec.of(FrankaEnv), EnvClassSpec.of(ArxEnv)]  # a run of three families
# what a window of a LIBERO run has without a turn or an action: its env class's counts
LIBERO_COUNTS = {
    "rollout/grounding/by_env/LiberoEnv/turns": 0,
    "rollout/move/by_env/LiberoEnv/actions": 0,
    "rollout/think_cap/by_env/LiberoEnv/capped_episodes": 0,
    "rollout/repetition/by_env/LiberoEnv/loop_episodes": 0,
    "rollout/repetition/by_env/LiberoEnv/loop_turns": 0,
    "rollout/repetition/by_env/LiberoEnv/loop_tokens": 0,
}
NO_LOOPS = {f"rollout/repetition/{key}": 0 for key in ("loop_episodes", "loop_turns", "loop_tokens")}  # of one env


def aggregates(behavior: dict) -> dict:
    """The metrics over every env class (rollout/grounding/*, rollout/move/*), without each env class's own."""
    return {key: value for key, value in behavior.items() if "/by_env/" not in key}


def of_env(behavior: dict, name: str) -> dict:
    """The metrics of the env class ``name`` under the keys over every class, its counts turns and actions."""
    return {key.replace(f"by_env/{name}/", ""): value for key, value in behavior.items() if f"/by_env/{name}/" in key}


def action(gripper: float = 0.0, **arm: float) -> dict:
    """A one-arm family's action: the arm's changes given, the others 0, and the gripper's."""
    return {"arm": {**STILL, **arm}, "gripper": {"width": gripper}}


def ended(
    uid: str,
    success: bool,
    texts: list[str],
    calls: list[tuple[dict, int, str | None]],
    env_class: str = "LiberoEnv",
    capped_turns: int = 0,
    loop_turns: int = 0,
    loop_tokens: int = 0,
) -> dict:
    """An episode's record as PearAgentLoop.run reports it: its EPISODE_END record of ``env_class`` with what the
    behavior metrics read of its turns' ``texts`` and of the ``calls`` (action, executed, outcome) the environment
    carried out, ``capped_turns`` of its turns closed at the cap of their thinking, ``loop_turns`` looping with
    ``loop_tokens`` in their loops; the environment ended it, a failure too (its steps ran out)."""
    return {
        "env_class": env_class,
        "uid": uid,
        "success": success,
        "end_reason": "env",
        "task": "task_1",
        "frames": "saved",
        "num_chunks": len(calls),
        "turn_coords": [turn_coords(text, "</think>") for text in texts],
        "moves": [move(*call) for call in calls],
        "capped_turns": capped_turns,
        "loop_turns": loop_turns,
        "loop_tokens": loop_tokens,
        "top_word_densities": [
            density for density in (top_word_density(text, "</think>") for text in texts) if density is not None
        ],
    }


def test_a_turn_s_pixel_coordinates_are_those_of_its_thinking():
    # two or three digits each, spaces allowed; the answer's and other numbers' pairs are none
    text = "The bowl at (123, 45) and ( 12 ,345 ), not (1, 2) nor (1234, 56) nor (12, 34, 56).</think>Go to (100, 100)."
    assert turn_coords(text, "</think>") == 2
    # the thinking ends at the last </think>; a turn that never closed it is all thinking
    assert turn_coords("(10, 10)</think>(20, 20)</think>(30, 30)", "</think>") == 2
    assert turn_coords("Still looking: (10, 10) then (200, 300)", "</think>") == 2


def test_top_token_density_catches_non_word_symbol_collapses():
    # "~+~+..." has zero \w+ words (top_word_density is None), but top_token_density catches 500/1000 immediately
    think_end_id = 999
    ids = np.array([10, 11] * 20 + [think_end_id, 50, 51, 52], dtype=np.int32)
    generated = np.ones(len(ids), dtype=bool)
    assert top_word_density("~+" * 20 + "</think>ok", "</think>") is None
    assert top_token_density(ids, generated, think_end_id) == pytest.approx(500.0)
    assert top_token_density(ids, generated, None) is None
    # a family that does not think has no thinking to count in
    assert turn_coords("(10, 10)", None) == 0


def test_a_turn_s_top_word_density_is_its_thinking_s_most_frequent_word_per_1000_words():
    # " pinch" 3 of the thinking's 8 words, its case aside; the answer's words count for nothing
    text = "Pinch the bowl, pinch it: pinch closed now</think>pinch pinch pinch"
    assert top_word_density(text, "</think>") == 1000 * 3 / 8
    assert top_word_density("a b a a</think>b b b", "</think>") == 750.0
    # a turn that never closed its thinking is all thinking
    assert top_word_density("the bowl the plate", "</think>") == 500.0
    # no word of thinking, or a family that does not think: none
    assert top_word_density("</think>the answer", "</think>") is None
    assert top_word_density("the bowl", None) is None


def test_a_move_reads_the_arm_s_translation_turn_and_gripper():
    assert move(action(x=3.0, y=-4.0, z=12.0), 9, "reached") == {
        "translation_cm": 13.0,
        "rotate": False,
        "gripper": False,
        "noop": False,
        "executed": 9,
        "outcome": "reached",
    }
    turning = move(action(gripper=-1.0, yaw=0.5), 4, "stopped")
    assert (turning["translation_cm"], turning["rotate"], turning["gripper"], turning["noop"]) == (
        0.0,
        True,
        True,
        False,
    )
    # a change past every arm's reach, which the protocol lets through (a finite number) and the controller clips
    assert move(action(x=1e200, y=-1e200, z=1e200), 30, "stopped")["translation_cm"] == pytest.approx(
        math.sqrt(3) * 1e200
    )
    # no change at all: the arm's and the gripper's; one the episode's spent steps left to no controller
    assert move(action(), 0, None) == {
        "translation_cm": 0.0,
        "rotate": False,
        "gripper": False,
        "noop": True,
        "executed": 0,
        "outcome": None,
    }


def test_a_window_s_grounding_and_movement_split_by_success():
    # a success of two turns (the first grounded) and two actions; a failure of three turns (the last grounded) and
    # two actions, the second after its steps were spent
    window = [
        ended(
            "won",
            True,
            ["(10, 20) (30, 40)</think>{}", "</think>{}"],
            [(action(x=3.0, y=4.0), 10, "reached"), (action(gripper=1.0, z=0.5), 2, "done")],
        ),
        ended(
            "lost",
            False,
            ["</think>{}", "</think>{}", "(111, 222)</think>{}"],
            [(action(z=-12.0, roll=0.1), 20, "stopped"), (action(), 0, None)],
        ),
    ]

    behavior = window_stats(window, 0, ROLLOUT_N, {}, ENV_CLASSES)["behavior"]

    assert aggregates(behavior) == {
        "rollout/grounding/coord_turn_frac": pytest.approx(2 / 5),
        "rollout/grounding/coords_per_turn": pytest.approx(3 / 5),
        "rollout/grounding/coord_turn_frac/first_turn": pytest.approx(1 / 2),
        "rollout/grounding/coord_turn_frac/later_turns": pytest.approx(1 / 3),
        "rollout/grounding/success/coord_turn_frac": pytest.approx(1 / 2),
        "rollout/grounding/failure/coord_turn_frac": pytest.approx(1 / 3),
        # the translations 5, 0.5, 12, 0
        "rollout/move/translation_cm/mean": pytest.approx(17.5 / 4),
        "rollout/move/translation_cm/median": pytest.approx(2.75),
        "rollout/move/translation_cm/p90": pytest.approx(5.0 + 0.7 * 7.0),
        "rollout/move/translation_cm/share_lt1": 0.5,
        "rollout/move/translation_cm/share_1to2": 0.0,
        "rollout/move/translation_cm/share_2to5": 0.0,
        "rollout/move/translation_cm/share_5to10": 0.25,
        "rollout/move/translation_cm/share_ge10": 0.25,
        "rollout/move/rotate_frac": 0.25,
        "rollout/move/gripper_frac": 0.25,
        "rollout/move/noop_frac": 0.25,
        "rollout/move/native_steps/mean": 8.0,
        # over every action, every outcome of the controller's: the one no controller ran has no outcome of its own
        "rollout/move/outcome/reached": 0.25,
        "rollout/move/outcome/done": 0.25,
        "rollout/move/outcome/stopped": 0.25,
        "rollout/move/outcome/budget": 0.0,
        "rollout/move/outcome/timeout": 0.0,
        "rollout/move/success/translation_cm/mean": pytest.approx(2.75),
        "rollout/move/failure/translation_cm/mean": pytest.approx(6.0),
    }
    # a run of one env class: its own are the same, with its counts; no turn closed at a cap of its thinking
    assert of_env(behavior, "LiberoEnv") == {
        **aggregates(behavior),
        "rollout/grounding/turns": 5,
        "rollout/move/actions": 4,
        "rollout/think_cap/capped_episodes": 0,
        "rollout/think_cap/capped_turn_frac": 0.0,
        **NO_LOOPS,
        # the two turns with a word of thinking: 4 words of 1 each (250 per 1000), 2 of 1 each (500)
        "rollout/repetition/top_word_density/mean": 375.0,
        "rollout/repetition/top_word_density/p90": pytest.approx(250.0 + 0.9 * 250.0),
    }


def test_a_window_leaves_out_the_keys_it_has_no_turn_or_action_for():
    assert window_stats([], 0, ROLLOUT_N, {}, ENV_CLASSES)["behavior"] == LIBERO_COUNTS
    # episodes of one turn each, no action carried out, every one a success
    behavior = window_stats([ended("parsed", True, ["(10, 10)</think>"], [])], 0, ROLLOUT_N, {}, ENV_CLASSES)

    assert aggregates(behavior["behavior"]) == {
        "rollout/grounding/coord_turn_frac": 1.0,
        "rollout/grounding/coords_per_turn": 1.0,
        "rollout/grounding/coord_turn_frac/first_turn": 1.0,
        "rollout/grounding/success/coord_turn_frac": 1.0,
    }
    assert of_env(behavior["behavior"], "LiberoEnv")["rollout/move/actions"] == 0


def franka(seconds: float = 0.0, gripper: float = 0.0, **arm: float) -> dict:
    """FrankaEnv's action: the arm's changes given, the others 0, the gripper's and a wait of ``seconds``."""
    return {"arm": {**STILL, **arm}, "gripper": {"width": gripper}, "clock": {"time": seconds}}


def test_a_family_is_of_one_arm_by_an_arm_part_and_no_left_or_right_one():
    assert is_one_arm(LiberoEnv.SCHEMA) and is_one_arm(FrankaEnv.SCHEMA)  # a clock beside the arm too
    assert not is_one_arm(RoboDojoEnv.SCHEMA) and not is_one_arm(ArxEnv.SCHEMA)
    assert not is_one_arm({"gripper": ("width",)})
    assert [spec.one_arm for spec in MIXED] == [True, True, False]


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ({"arm": ARM, "clock": ("time",)}, "without the part 'gripper', whose width the move metrics read"),
        (
            {"arm": ARM[:5], "gripper": ("width",)},
            "'arm' of x, y, z, roll, pitch, not of the x, y, z, roll, pitch, yaw",
        ),
        ({"arm": (*ARM, "elbow"), "gripper": ("width",)}, "'arm' of x, y, z, roll, pitch, yaw, elbow, not of the"),
        ({"arm": ARM, "gripper": ("width", "force")}, "'gripper' of width, force, not of the width"),
    ],
    ids=["no gripper", "no yaw", "an elbow", "a gripper's force"],
)
def test_a_one_arm_class_without_exactly_the_arm_and_gripper_a_move_reads_is_refused_by_its_name(schema, message):
    env_class = type("NewArmEnv", (), {"SCHEMA": schema, "OUTCOMES": ("reached",)})

    with pytest.raises(ValueError, match=re.escape("NewArmEnv's SCHEMA is of one arm ") + ".*" + re.escape(message)):
        EnvClassSpec.of(env_class)


def test_a_one_arm_class_may_have_other_parts_and_a_two_arm_one_is_not_read_as_one():
    assert EnvClassSpec.of(FrankaEnv) == EnvClassSpec("FrankaEnv", True, ("reached", "stopped", "done"))
    assert EnvClassSpec.of(ArxEnv).one_arm is False


def test_an_action_that_only_waits_changes_nothing():
    assert move(franka(seconds=3.0), 25, "reached") == {
        "translation_cm": 0.0,
        "rotate": False,
        "gripper": False,
        "noop": True,
        "executed": 25,
        "outcome": "reached",
    }
    # a wait beside a change of the arm: the change alone counts
    waiting_move = move(franka(seconds=3.0, x=2.0), 9, "reached")
    assert (waiting_move["translation_cm"], waiting_move["noop"]) == (2.0, False)


def test_a_mixed_run_s_window_has_each_family_s_metrics_and_those_of_its_one_arm_families_together():
    # LIBERO: a success of two turns (the first grounded) and two actions; Franka: a failure of one grounded turn, a
    # wait and a short move; Arx (two arms): a success of three turns (the second grounded), no move metrics. Franka's
    # turn and one of Arx's were closed at the cap of their thinking
    window = [
        ended(
            "libero",
            True,
            ["(10, 20) (30, 40)</think>{}", "</think>{}"],
            [(action(x=3.0, y=4.0), 10, "reached"), (action(z=12.0), 20, "budget")],
        ),
        ended(
            "franka",
            False,
            ["(10, 10)</think>{}"],
            [(franka(seconds=2.0), 0, "reached"), (franka(x=1.0), 4, "stopped")],
            env_class="FrankaEnv",
            capped_turns=1,
            loop_turns=1,
            loop_tokens=1500,
        ),
        ended("arx", True, ["</think>{}", "(55, 66)</think>{}", "</think>{}"], [], env_class="ArxEnv", capped_turns=1),
    ]

    behavior = window_stats(window, 0, ROLLOUT_N, {}, MIXED)["behavior"]

    expected = {
        # every family's six turns
        "rollout/grounding/coord_turn_frac": 3 / 6,
        "rollout/grounding/coords_per_turn": 4 / 6,
        "rollout/grounding/coord_turn_frac/first_turn": 2 / 3,
        "rollout/grounding/coord_turn_frac/later_turns": 1 / 3,
        "rollout/grounding/success/coord_turn_frac": 2 / 5,
        "rollout/grounding/failure/coord_turn_frac": 1.0,
        # the one-arm families' four actions: 5, 12, 0, 1 cm
        "rollout/move/translation_cm/mean": 4.5,
        "rollout/move/translation_cm/median": 3.0,
        "rollout/move/translation_cm/p90": 5.0 + 0.7 * 7.0,
        "rollout/move/translation_cm/share_lt1": 0.25,
        "rollout/move/translation_cm/share_1to2": 0.25,
        "rollout/move/translation_cm/share_2to5": 0.0,
        "rollout/move/translation_cm/share_5to10": 0.25,
        "rollout/move/translation_cm/share_ge10": 0.25,
        "rollout/move/rotate_frac": 0.0,
        "rollout/move/gripper_frac": 0.0,
        "rollout/move/noop_frac": 0.25,
        "rollout/move/native_steps/mean": 8.5,
        # over all four actions, each outcome of either family's controller
        "rollout/move/outcome/reached": 0.5,
        "rollout/move/outcome/stopped": 0.25,
        "rollout/move/outcome/done": 0.0,
        "rollout/move/outcome/budget": 0.25,
        "rollout/move/outcome/timeout": 0.0,
        "rollout/move/success/translation_cm/mean": 8.5,
        "rollout/move/failure/translation_cm/mean": 0.5,
        # each family's own, over its own turns and actions
        "rollout/grounding/by_env/LiberoEnv/turns": 2,
        "rollout/grounding/by_env/LiberoEnv/coord_turn_frac": 0.5,
        "rollout/grounding/by_env/LiberoEnv/coords_per_turn": 1.0,
        "rollout/grounding/by_env/LiberoEnv/coord_turn_frac/first_turn": 1.0,
        "rollout/grounding/by_env/LiberoEnv/coord_turn_frac/later_turns": 0.0,
        "rollout/grounding/by_env/LiberoEnv/success/coord_turn_frac": 0.5,
        "rollout/grounding/by_env/FrankaEnv/turns": 1,
        "rollout/grounding/by_env/FrankaEnv/coord_turn_frac": 1.0,
        "rollout/grounding/by_env/FrankaEnv/coords_per_turn": 1.0,
        "rollout/grounding/by_env/FrankaEnv/coord_turn_frac/first_turn": 1.0,
        "rollout/grounding/by_env/FrankaEnv/failure/coord_turn_frac": 1.0,
        "rollout/grounding/by_env/ArxEnv/turns": 3,
        "rollout/grounding/by_env/ArxEnv/coord_turn_frac": 1 / 3,
        "rollout/grounding/by_env/ArxEnv/coords_per_turn": 1 / 3,
        "rollout/grounding/by_env/ArxEnv/coord_turn_frac/first_turn": 0.0,
        "rollout/grounding/by_env/ArxEnv/coord_turn_frac/later_turns": 0.5,
        "rollout/grounding/by_env/ArxEnv/success/coord_turn_frac": 1 / 3,
        "rollout/move/by_env/LiberoEnv/actions": 2,
        "rollout/move/by_env/LiberoEnv/translation_cm/mean": 8.5,
        "rollout/move/by_env/LiberoEnv/translation_cm/median": 8.5,
        "rollout/move/by_env/LiberoEnv/translation_cm/p90": 5.0 + 0.9 * 7.0,
        "rollout/move/by_env/LiberoEnv/translation_cm/share_lt1": 0.0,
        "rollout/move/by_env/LiberoEnv/translation_cm/share_1to2": 0.0,
        "rollout/move/by_env/LiberoEnv/translation_cm/share_2to5": 0.0,
        "rollout/move/by_env/LiberoEnv/translation_cm/share_5to10": 0.5,
        "rollout/move/by_env/LiberoEnv/translation_cm/share_ge10": 0.5,
        "rollout/move/by_env/LiberoEnv/rotate_frac": 0.0,
        "rollout/move/by_env/LiberoEnv/gripper_frac": 0.0,
        "rollout/move/by_env/LiberoEnv/noop_frac": 0.0,
        "rollout/move/by_env/LiberoEnv/native_steps/mean": 15.0,
        "rollout/move/by_env/LiberoEnv/outcome/reached": 0.5,
        "rollout/move/by_env/LiberoEnv/outcome/stopped": 0.0,
        "rollout/move/by_env/LiberoEnv/outcome/done": 0.0,
        "rollout/move/by_env/LiberoEnv/outcome/budget": 0.5,
        "rollout/move/by_env/LiberoEnv/outcome/timeout": 0.0,
        "rollout/move/by_env/LiberoEnv/success/translation_cm/mean": 8.5,
        "rollout/move/by_env/FrankaEnv/actions": 2,
        "rollout/move/by_env/FrankaEnv/translation_cm/mean": 0.5,
        "rollout/move/by_env/FrankaEnv/translation_cm/median": 0.5,
        "rollout/move/by_env/FrankaEnv/translation_cm/p90": 0.9,
        "rollout/move/by_env/FrankaEnv/translation_cm/share_lt1": 0.5,
        "rollout/move/by_env/FrankaEnv/translation_cm/share_1to2": 0.5,
        "rollout/move/by_env/FrankaEnv/translation_cm/share_2to5": 0.0,
        "rollout/move/by_env/FrankaEnv/translation_cm/share_5to10": 0.0,
        "rollout/move/by_env/FrankaEnv/translation_cm/share_ge10": 0.0,
        "rollout/move/by_env/FrankaEnv/rotate_frac": 0.0,
        "rollout/move/by_env/FrankaEnv/gripper_frac": 0.0,
        "rollout/move/by_env/FrankaEnv/noop_frac": 0.5,  # the wait
        "rollout/move/by_env/FrankaEnv/native_steps/mean": 2.0,
        # its own controller's outcomes alone
        "rollout/move/by_env/FrankaEnv/outcome/reached": 0.5,
        "rollout/move/by_env/FrankaEnv/outcome/stopped": 0.5,
        "rollout/move/by_env/FrankaEnv/outcome/done": 0.0,
        "rollout/move/by_env/FrankaEnv/failure/translation_cm/mean": 0.5,
        # each family's turns closed at the cap of their thinking, and its episodes with one
        "rollout/think_cap/by_env/LiberoEnv/capped_episodes": 0,
        "rollout/think_cap/by_env/LiberoEnv/capped_turn_frac": 0.0,
        "rollout/think_cap/by_env/FrankaEnv/capped_episodes": 1,
        "rollout/think_cap/by_env/FrankaEnv/capped_turn_frac": 1.0,
        "rollout/think_cap/by_env/ArxEnv/capped_episodes": 1,
        "rollout/think_cap/by_env/ArxEnv/capped_turn_frac": 1 / 3,
        # each family's loops: Franka's one turn loops
        "rollout/repetition/by_env/LiberoEnv/loop_episodes": 0,
        "rollout/repetition/by_env/LiberoEnv/loop_turns": 0,
        "rollout/repetition/by_env/LiberoEnv/loop_tokens": 0,
        "rollout/repetition/by_env/FrankaEnv/loop_episodes": 1,
        "rollout/repetition/by_env/FrankaEnv/loop_turns": 1,
        "rollout/repetition/by_env/FrankaEnv/loop_tokens": 1500,
        "rollout/repetition/by_env/ArxEnv/loop_episodes": 0,
        "rollout/repetition/by_env/ArxEnv/loop_turns": 0,
        "rollout/repetition/by_env/ArxEnv/loop_tokens": 0,
        # each family's top-word densities, of its turns with a word of thinking: "10 20 30 40", "10 10", "55 66"
        "rollout/repetition/by_env/LiberoEnv/top_word_density/mean": 250.0,
        "rollout/repetition/by_env/LiberoEnv/top_word_density/p90": 250.0,
        "rollout/repetition/by_env/FrankaEnv/top_word_density/mean": 1000.0,
        "rollout/repetition/by_env/FrankaEnv/top_word_density/p90": 1000.0,
        "rollout/repetition/by_env/ArxEnv/top_word_density/mean": 500.0,
        "rollout/repetition/by_env/ArxEnv/top_word_density/p90": 500.0,
    }
    assert behavior == pytest.approx(expected)
    assert set(behavior) == set(expected)


def test_a_window_has_the_counts_of_every_env_class_of_the_tool_config_and_no_ratio_without_its_turns_or_actions():
    counts = {
        "rollout/grounding/by_env/LiberoEnv/turns": 0,
        "rollout/grounding/by_env/FrankaEnv/turns": 0,
        "rollout/grounding/by_env/ArxEnv/turns": 0,
        "rollout/move/by_env/LiberoEnv/actions": 0,
        "rollout/move/by_env/FrankaEnv/actions": 0,
        "rollout/think_cap/by_env/LiberoEnv/capped_episodes": 0,
        "rollout/think_cap/by_env/FrankaEnv/capped_episodes": 0,
        "rollout/think_cap/by_env/ArxEnv/capped_episodes": 0,
        **{
            f"rollout/repetition/by_env/{name}/{key}": 0
            for name in ("LiberoEnv", "FrankaEnv", "ArxEnv")
            for key in ("loop_episodes", "loop_turns", "loop_tokens")
        },
    }
    assert window_stats([], 0, ROLLOUT_N, {}, MIXED)["behavior"] == counts

    # only LIBERO's episodes ended in the window: the other families' counts at 0 and none of their ratios
    libero_only = [ended("libero", True, ["</think>"], [(action(x=1.0), 3, "reached")])]
    behavior = window_stats(libero_only, 0, ROLLOUT_N, {}, MIXED)["behavior"]

    assert of_env(behavior, "FrankaEnv") == {
        "rollout/grounding/turns": 0,
        "rollout/move/actions": 0,
        "rollout/think_cap/capped_episodes": 0,
        **NO_LOOPS,
    }
    assert of_env(behavior, "ArxEnv") == {
        "rollout/grounding/turns": 0,
        "rollout/think_cap/capped_episodes": 0,
        **NO_LOOPS,
    }
    assert (
        behavior["rollout/grounding/by_env/LiberoEnv/turns"],
        behavior["rollout/move/by_env/LiberoEnv/actions"],
    ) == (
        1,
        1,
    )
    # the keys over every family name the outcomes of both one-arm families', those none ended by at 0
    assert {key: value for key, value in behavior.items() if key.startswith("rollout/move/outcome/")} == {
        "rollout/move/outcome/reached": 1.0,
        "rollout/move/outcome/stopped": 0.0,
        "rollout/move/outcome/done": 0.0,
        "rollout/move/outcome/budget": 0.0,
        "rollout/move/outcome/timeout": 0.0,
    }
    # the same keys in a window where every family ended an episode alike
    alike = libero_only + [
        ended("franka", True, ["</think>"], [(franka(x=1.0), 3, "reached")], env_class="FrankaEnv"),
        ended("arx", True, ["</think>"], [], env_class="ArxEnv"),
    ]
    every_family = window_stats(alike, 0, ROLLOUT_N, {}, MIXED)["behavior"]
    assert set(aggregates(every_family)) == set(aggregates(behavior))
    assert set(of_env(every_family, "FrankaEnv")) == set(of_env(behavior, "LiberoEnv")) - {
        f"rollout/move/outcome/{outcome}" for outcome in ("budget", "timeout")
    }


def test_a_window_refuses_an_unknown_env_class_two_arm_moves_an_unnamed_outcome_and_capped_turns_past_its_turns():
    windows = RolloutWindows(ROLLOUT_N, MIXED)
    windows.add(ended("libero", True, ["(10, 10)</think>"], [(action(x=1.0), 3, "reached")]))
    before = windows.stats()

    with pytest.raises(ValueError, match="RoboLabEnv, which is none of the run's env classes"):
        windows.add(ended("robolab", True, [], [], env_class="RoboLabEnv"))
    with pytest.raises(ValueError, match="ArxEnv has move records"):
        windows.add(ended("arx", True, [], [(action(), 1, "reached")], env_class="ArxEnv"))
    # LIBERO's budget is no outcome of Franka's controller
    with pytest.raises(ValueError, match=r"FrankaEnv ended by \['budget'\], none of its OUTCOMES"):
        windows.add(
            ended("franka", False, ["</think>"], [(franka(x=1.0), 3, "reached"), (franka(), 0, "budget")], "FrankaEnv")
        )
    # more turns closed at the cap of their thinking than turns
    with pytest.raises(ValueError, match="FrankaEnv has 2 capped turns of 1"):
        windows.add(ended("franka", False, ["</think>"], [], "FrankaEnv", capped_turns=2))
    # more looping turns than turns, and looping turns without their loops' tokens
    with pytest.raises(ValueError, match="FrankaEnv has 2 looping turns of 1 with 900 loop tokens"):
        windows.add(ended("franka", False, ["</think>"], [], "FrankaEnv", loop_turns=2, loop_tokens=900))
    with pytest.raises(ValueError, match="FrankaEnv has 1 looping turns of 1 with 0 loop tokens"):
        windows.add(ended("franka", False, ["</think>"], [], "FrankaEnv", loop_turns=1))

    assert windows.stats() == before  # each refused as a whole
    # two env classes of one name would mix their by_env keys
    with pytest.raises(ValueError, match="share names"):
        BehaviorWindow([EnvClassSpec.of(LiberoEnv), EnvClassSpec("LiberoEnv", True, ("reached",))])


@pytest.mark.parametrize("family", FAMILIES)
def test_every_env_class_names_the_outcomes_of_its_controller(family):
    module = importlib.import_module(f"pear.envs.{family}.env")
    env_classes = [
        cls
        for cls in vars(module).values()
        if inspect.isclass(cls) and cls.__module__ == module.__name__ and hasattr(cls, "SCHEMA")
    ]

    assert env_classes
    for env_class in env_classes:
        assert isinstance(env_class.OUTCOMES, tuple) and env_class.OUTCOMES
        assert all(isinstance(outcome, str) for outcome in env_class.OUTCOMES)
        assert EnvClassSpec.of(env_class).outcomes == env_class.OUTCOMES


def test_a_window_counts_the_episodes_that_ended_in_it_alone():
    earlier = [ended("a", True, ["(10, 10)</think>"] * 3, [(action(x=20.0), 5, "reached")])]
    window = [ended("a", False, ["</think>"], [(action(x=1.5), 7, "stopped")])]

    behavior = window_stats(earlier + window, 1, ROLLOUT_N, {}, ENV_CLASSES)["behavior"]

    assert behavior == window_stats(window, 0, ROLLOUT_N, {}, ENV_CLASSES)["behavior"]
    assert (behavior["rollout/grounding/coord_turn_frac"], behavior["rollout/move/translation_cm/mean"]) == (0.0, 1.5)
    assert "rollout/move/success/translation_cm/mean" not in behavior
    # the launch's windows one after another: a closed window's episodes count in no later one
    windows = RolloutWindows(ROLLOUT_N, ENV_CLASSES)
    windows.add(earlier[0])
    windows.close()
    windows.add(window[0])
    assert windows.stats()["behavior"] == behavior
    windows.close()
    assert windows.stats()["behavior"] == LIBERO_COUNTS


def test_the_windows_keep_no_turn_or_action_of_an_episode():
    # long episodes: what an open window holds of each is the fields of its stats, and sums
    windows = RolloutWindows(ROLLOUT_N, ENV_CLASSES)
    for index in range(20):
        windows.add(ended(f"{index}", index % 2 == 0, ["(10, 10)</think>"] * 1000, []))

    assert all(set(record) == set(RolloutWindows.RECORD_KEYS) for record in windows.window)
    # by (env class, class, first turn or later)
    assert len(windows.behavior.turn_n) == len(windows.behavior.coord_turn_n) == 4
    assert windows.stats()["behavior"]["rollout/grounding/coord_turn_frac"] == 1.0
    windows.close()
    assert not windows.behavior.turn_n and windows.stats()["behavior"] == LIBERO_COUNTS


# The offline analysis (behavior_trend.py's rows, report.py's g_stats and m_stats), as it reads a run's sim logs: its
# definitions, written again from the logs' texts and actions, its percentages as fractions
PIXEL = re.compile(r"\(\s*\d{2,3}\s*,\s*\d{2,3}\s*\)")
BINS = [(0, 1), (1, 2), (2, 5), (5, 10), (10, np.inf)]
BIN_NAMES = ["lt1", "1to2", "2to5", "5to10", "ge10"]
REPORT_OUTCOMES = ["reached", "stopped", "done", "budget", "timeout"]  # report.py's columns, 0 when none ended so


def offline_metrics(episodes: list[tuple[bool, list[str], list[tuple[dict, int, str | None]]]]) -> dict[str, float]:
    # (turn, coordinates, class), (translation, rotates, grips, no change, steps, outcome, class)
    turns, actions = [], []
    for success, texts, calls in episodes:
        cls = "S" if success else "F"
        for turn, text in enumerate(texts):
            head, sep, _ = text.rpartition("</think>")
            think = head if sep else text
            turns.append((turn, len(PIXEL.findall(think)), cls))
        for a, executed, outcome in calls:
            arm = a["arm"]
            noop = all(v == 0 for v in arm.values()) and a["gripper"]["width"] == 0
            actions.append(
                (
                    math.sqrt(arm["x"] ** 2 + arm["y"] ** 2 + arm["z"] ** 2),
                    any(arm[k] != 0 for k in ("roll", "pitch", "yaw")),
                    a["gripper"]["width"] != 0,
                    noop,
                    executed,
                    outcome,
                    cls,
                )
            )

    metrics = {}
    if turns:
        has = np.array([r[1] > 0 for r in turns])
        first = np.array([r[0] == 0 for r in turns])
        metrics["rollout/grounding/coord_turn_frac"] = has.mean()
        metrics["rollout/grounding/coords_per_turn"] = np.mean([r[1] for r in turns])
        if first.any():
            metrics["rollout/grounding/coord_turn_frac/first_turn"] = has[first].mean()
        if (~first).any():
            metrics["rollout/grounding/coord_turn_frac/later_turns"] = has[~first].mean()
        for cls, name in (("S", "success"), ("F", "failure")):
            rows = [r[1] > 0 for r in turns if r[2] == cls]
            if rows:
                metrics[f"rollout/grounding/{name}/coord_turn_frac"] = np.mean(rows)
    if actions:
        mag = np.array([r[0] for r in actions])
        metrics["rollout/move/translation_cm/mean"] = mag.mean()
        metrics["rollout/move/translation_cm/median"] = np.median(mag)
        metrics["rollout/move/translation_cm/p90"] = np.percentile(mag, 90)
        for name, (lo, hi) in zip(BIN_NAMES, BINS, strict=True):
            metrics[f"rollout/move/translation_cm/share_{name}"] = np.mean((mag >= lo) & (mag < hi))
        metrics["rollout/move/rotate_frac"] = np.mean([r[1] for r in actions])
        metrics["rollout/move/gripper_frac"] = np.mean([r[2] for r in actions])
        metrics["rollout/move/noop_frac"] = np.mean([r[3] for r in actions])
        metrics["rollout/move/native_steps/mean"] = np.mean([r[4] for r in actions])
        for outcome in set(REPORT_OUTCOMES) | ({r[5] for r in actions} - {None}):
            metrics[f"rollout/move/outcome/{outcome}"] = np.mean([r[5] == outcome for r in actions])
        for cls, name in (("S", "success"), ("F", "failure")):
            rows = [r[0] for r in actions if r[6] == cls]
            if rows:
                metrics[f"rollout/move/{name}/translation_cm/mean"] = np.mean(rows)

    return metrics


def random_text(draws: random.Random) -> str:
    """A turn's text: its thinking and answer of pixel coordinates and of pairs that are none, its </think> or not."""
    pieces = ["(12, 345)", "( 99 ,100 )", "(1, 2)", "(1234, 56)", "(12,34,56)", "the bowl", "(707,8)", "\n"]
    thinking = " ".join(draws.choice(pieces) for _ in range(draws.randint(0, 6)))
    answer = " ".join(draws.choice(pieces) for _ in range(draws.randint(0, 3)))

    return draws.choice([f"{thinking}</think>{answer}", thinking, f"{thinking}</think>(10, 10)</think>{answer}"])


def random_call(draws: random.Random) -> tuple[dict, int, str | None]:
    values = [0, 0.0, 0.0, -0.4, 1.0, 1.5, -2.0, 3.3, 7.0, -12.5]
    arm = {name: draws.choice(values) for name in STILL}
    return (
        {"arm": arm, "gripper": {"width": draws.choice([0.0, 0.0, -1.0, 1.0])}},
        draws.randint(0, 30),
        draws.choice(["reached", "stopped", "done", "budget", "timeout", None]),
    )


@pytest.mark.parametrize("seed", range(10))
def test_a_window_s_metrics_are_the_offline_analysis_s_over_its_episodes(seed):
    draws = random.Random(seed)
    episodes = [
        (
            draws.random() < 0.3,
            [random_text(draws) for _ in range(draws.randint(1, 6))],
            [random_call(draws) for _ in range(draws.randint(0, 6))],
        )
        for _ in range(draws.randint(1, 40))
    ]
    records = [ended(f"group {index // ROLLOUT_N}", *episode) for index, episode in enumerate(episodes)]
    window_start = draws.randint(0, len(records) - 1)

    behavior = aggregates(window_stats(records, window_start, ROLLOUT_N, {}, ENV_CLASSES)["behavior"])

    expected = offline_metrics(episodes[window_start:])
    assert behavior == pytest.approx(expected)
    assert set(behavior) == set(expected)


def test_a_window_sums_its_episodes_in_any_order():
    draws = random.Random(7)
    episodes = [
        ended(f"{index}", draws.random() < 0.5, [random_text(draws) for _ in range(3)], [random_call(draws)])
        for index in range(30)
    ]
    shuffled = BehaviorWindow(ENV_CLASSES)
    in_order = BehaviorWindow(ENV_CLASSES)
    for record in episodes:
        in_order.add(record)
    for record in draws.sample(episodes, len(episodes)):
        shuffled.add(record)

    assert shuffled.metrics() == pytest.approx(in_order.metrics())


class MergedBehaviorWindow:
    """The window of the merged round of one env class per run (pear/monitor/behavior.py's BehaviorWindow before env
    classes), verbatim but for its name and this docstring: what a LIBERO run logged, which its keys over every env
    class go on to log."""

    CLASSES = ("success", "failure")
    # the shares of the actions' translations, by their bins in cm: [low, high)
    TRANSLATION_BINS_CM = {
        "lt1": (0.0, 1.0),
        "1to2": (1.0, 2.0),
        "2to5": (2.0, 5.0),
        "5to10": (5.0, 10.0),
        "ge10": (10.0, math.inf),
    }

    def __init__(self) -> None:
        # the turns and those with a pixel coordinate in their thinking, by (class, the episode's first turn or not)
        self.turn_n: collections.Counter[tuple[str, bool]] = collections.Counter()
        self.coord_turn_n: collections.Counter[tuple[str, bool]] = collections.Counter()
        self.coord_n = 0  # the pixel coordinates of every turn
        self.translations = {cls: array.array("d") for cls in self.CLASSES}  # the actions' translations (cm), by class
        self.move_n: collections.Counter[str] = collections.Counter()  # the actions that rotate, grip, change nothing
        self.executed_n = 0  # the native steps the actions executed
        self.outcome_n: collections.Counter[str | None] = collections.Counter()  # the actions by their outcome
        self.outcomes: set[str] = set()  # the outcomes the window's families name, each a metric even at 0

    def add(self, record: dict[str, Any]) -> None:
        """An episode that ended in the window."""
        cls = "success" if record["success"] else "failure"
        for index, coords in enumerate(record["turn_coords"]):
            self.turn_n[cls, index == 0] += 1
            self.coord_turn_n[cls, index == 0] += coords > 0
            self.coord_n += coords
        for action in record["moves"]:
            self.translations[cls].append(action["translation_cm"])
            self.move_n.update(name for name in ("rotate", "gripper", "noop") if action[name])
            self.executed_n += action["executed"]
            self.outcome_n[action["outcome"]] += 1
        self.outcomes.update(record["outcomes"])

    def metrics(self) -> dict[str, float]:
        """The window's rollout/grounding/* and rollout/move/* metrics under their logged keys; a key whose turns or
        actions the window has none of is left out."""
        metrics = {}

        turn_n = sum(self.turn_n.values())
        if turn_n:
            metrics["rollout/grounding/coord_turn_frac"] = sum(self.coord_turn_n.values()) / turn_n
            metrics["rollout/grounding/coords_per_turn"] = self.coord_n / turn_n
        for first, name in ((True, "first_turn"), (False, "later_turns")):
            position_n = sum(self.turn_n[cls, first] for cls in self.CLASSES)
            if position_n:
                metrics[f"rollout/grounding/coord_turn_frac/{name}"] = (
                    sum(self.coord_turn_n[cls, first] for cls in self.CLASSES) / position_n
                )
        for cls in self.CLASSES:
            class_n = self.turn_n[cls, True] + self.turn_n[cls, False]
            if class_n:
                metrics[f"rollout/grounding/{cls}/coord_turn_frac"] = (
                    self.coord_turn_n[cls, True] + self.coord_turn_n[cls, False]
                ) / class_n

        translations = np.concatenate([np.array(self.translations[cls], dtype=np.float64) for cls in self.CLASSES])
        if translations.size:
            metrics["rollout/move/translation_cm/mean"] = float(translations.mean())
            metrics["rollout/move/translation_cm/median"] = float(np.median(translations))
            metrics["rollout/move/translation_cm/p90"] = float(np.percentile(translations, 90))
            for name, (low, high) in self.TRANSLATION_BINS_CM.items():
                metrics[f"rollout/move/translation_cm/share_{name}"] = float(
                    np.mean((translations >= low) & (translations < high))
                )
            for name in ("rotate", "gripper", "noop"):
                metrics[f"rollout/move/{name}_frac"] = self.move_n[name] / translations.size
            metrics["rollout/move/native_steps/mean"] = self.executed_n / translations.size
            # over every action, each outcome its families name (0 for one none of the window's ended by): those no
            # controller ran (outcome None) have no key of their own
            for outcome in self.outcomes | {outcome for outcome in self.outcome_n if outcome is not None}:
                metrics[f"rollout/move/outcome/{outcome}"] = self.outcome_n[outcome] / translations.size
        for cls in self.CLASSES:
            if self.translations[cls]:
                metrics[f"rollout/move/{cls}/translation_cm/mean"] = float(np.mean(self.translations[cls]))

        return metrics


@pytest.mark.parametrize("seed", range(5))
def test_a_libero_run_logs_the_keys_over_every_env_class_as_the_window_of_one_env_class_did(seed):
    draws = random.Random(seed)
    records = [
        ended(
            f"{index}",
            draws.random() < 0.4,
            [random_text(draws) for _ in range(draws.randint(0, 5))],
            [random_call(draws) for _ in range(draws.randint(0, 5))],
        )
        for index in range(draws.randint(0, 60))
    ]
    merged, window = MergedBehaviorWindow(), BehaviorWindow(ENV_CLASSES)
    for record in records:
        merged.add({**record, "outcomes": list(LiberoEnv.OUTCOMES)})  # what its records carried
        window.add(record)

    assert aggregates(window.metrics()) == merged.metrics()  # the same values, to the bit
