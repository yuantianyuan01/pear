import ast
import importlib
import inspect
import math
import random
import re

import numpy as np
import pytest

from pear.envs.libero.env import LiberoEnv
from pear.monitor.behavior import BehaviorWindow, move, turn_coords
from pear.monitor.rollout_window import RolloutWindows, window_stats

ROLLOUT_N = 2  # the episodes of a prompt group
FAMILIES = ("libero", "libero_plus", "libero_pro", "robolab", "robodojo")  # the packages of pear/envs with a controller
STILL = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}  # an arm change of nothing


def action(gripper: float = 0.0, **arm: float) -> dict:
    """A one-arm family's action: the arm's changes given, the others 0, and the gripper's."""
    return {"arm": {**STILL, **arm}, "gripper": {"width": gripper}}


def ended(
    uid: str,
    success: bool,
    texts: list[str],
    calls: list[tuple[dict, int, str | None]],
    outcomes: tuple[str, ...] = LiberoEnv.OUTCOMES,
) -> dict:
    """An episode's record as PearAgentLoop.run reports it: its EPISODE_END record with what the behavior metrics read
    of its turns' ``texts`` and of the ``calls`` (action, executed, outcome) the environment carried out, and the
    outcomes its family's controller names (LIBERO's); the environment ended it, a failure too (its steps ran out)."""
    return {
        "uid": uid,
        "success": success,
        "end_reason": "env",
        "task": "task_1",
        "num_chunks": len(calls),
        "turn_coords": [turn_coords(text, "</think>") for text in texts],
        "moves": [move(*call) for call in calls],
        "outcomes": list(outcomes),
    }


def test_a_turn_s_pixel_coordinates_are_those_of_its_thinking():
    # two or three digits each, spaces allowed; the answer's and other numbers' pairs are none
    text = "The bowl at (123, 45) and ( 12 ,345 ), not (1, 2) nor (1234, 56) nor (12, 34, 56).</think>Go to (100, 100)."
    assert turn_coords(text, "</think>") == 2
    # the thinking ends at the last </think>; a turn that never closed it is all thinking
    assert turn_coords("(10, 10)</think>(20, 20)</think>(30, 30)", "</think>") == 2
    assert turn_coords("Still looking: (10, 10) then (200, 300)", "</think>") == 2
    # a family that does not think has no thinking to count in
    assert turn_coords("(10, 10)", None) == 0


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

    behavior = window_stats(window, 0, ROLLOUT_N, {})["behavior"]

    assert behavior == {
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


def test_a_window_leaves_out_the_keys_it_has_no_turn_or_action_for():
    assert window_stats([], 0, ROLLOUT_N, {})["behavior"] == {}
    # episodes of one turn each, no action carried out, every one a success
    behavior = window_stats([ended("parsed", True, ["(10, 10)</think>"], [])], 0, ROLLOUT_N, {})["behavior"]

    assert behavior == {
        "rollout/grounding/coord_turn_frac": 1.0,
        "rollout/grounding/coords_per_turn": 1.0,
        "rollout/grounding/coord_turn_frac/first_turn": 1.0,
        "rollout/grounding/success/coord_turn_frac": 1.0,
    }


def test_a_window_names_every_outcome_of_its_families_controllers_at_0_without_an_action_that_ended_so():
    reaching = ended("reaching", True, [], [(action(x=1.0), 3, "reached")])
    # a family of another schema reports no action and names no outcome
    two_arms = ended("two arms", False, ["</think>"], [], outcomes=())

    outcomes = window_stats([reaching, two_arms], 0, ROLLOUT_N, {})["behavior"]

    assert {key: value for key, value in outcomes.items() if key.startswith("rollout/move/outcome/")} == {
        "rollout/move/outcome/reached": 1.0,
        "rollout/move/outcome/stopped": 0.0,
        "rollout/move/outcome/done": 0.0,
        "rollout/move/outcome/budget": 0.0,
        "rollout/move/outcome/timeout": 0.0,
    }
    # the outcomes of every family whose episodes ended in the window, RoboLab's diverged with LIBERO's
    diverged = ended("diverged", False, [], [(action(z=2.0), 1, "diverged")], outcomes=("reached", "diverged"))
    both = window_stats([reaching, diverged], 0, ROLLOUT_N, {})["behavior"]
    assert (both["rollout/move/outcome/diverged"], both["rollout/move/outcome/timeout"]) == (0.5, 0.0)


def returned_outcomes(controller: type) -> set[str]:
    """The text constants a controller's code returns as an action's outcome: a return's value, the last of a returned
    tuple, either branch of a conditional one."""
    outcomes = set()
    for node in ast.walk(ast.parse(inspect.getsource(inspect.getmodule(controller)))):
        if isinstance(node, ast.Return) and node.value is not None:
            value = node.value.elts[-1] if isinstance(node.value, ast.Tuple) else node.value
            branches = [value.body, value.orelse] if isinstance(value, ast.IfExp) else [value]
            outcomes |= {branch.value for branch in branches if isinstance(branch, ast.Constant)}

    return {outcome for outcome in outcomes if isinstance(outcome, str)}


@pytest.mark.parametrize("family", FAMILIES)
def test_a_family_names_the_outcomes_its_controller_returns(family):
    controller = importlib.import_module(f"pear.envs.{family}.controller").MotionController
    env_module = importlib.import_module(f"pear.envs.{family}.env")
    env_classes = [
        cls for cls in vars(env_module).values() if inspect.isclass(cls) and cls.__module__ == env_module.__name__
    ]

    assert set(controller.OUTCOMES) == returned_outcomes(controller)
    assert env_classes and all(cls.OUTCOMES is controller.OUTCOMES for cls in env_classes if hasattr(cls, "SCHEMA"))


def test_a_window_counts_the_episodes_that_ended_in_it_alone():
    earlier = [ended("a", True, ["(10, 10)</think>"] * 3, [(action(x=20.0), 5, "reached")])]
    window = [ended("a", False, ["</think>"], [(action(x=1.5), 7, "stopped")])]

    behavior = window_stats(earlier + window, 1, ROLLOUT_N, {})["behavior"]

    assert behavior == window_stats(window, 0, ROLLOUT_N, {})["behavior"]
    assert (behavior["rollout/grounding/coord_turn_frac"], behavior["rollout/move/translation_cm/mean"]) == (0.0, 1.5)
    assert "rollout/move/success/translation_cm/mean" not in behavior
    # the launch's windows one after another: a closed window's episodes count in no later one
    windows = RolloutWindows(ROLLOUT_N)
    windows.add(earlier[0])
    windows.close()
    windows.add(window[0])
    assert windows.stats()["behavior"] == behavior
    windows.close()
    assert windows.stats()["behavior"] == {}


def test_the_windows_keep_no_turn_or_action_of_an_episode():
    # long episodes: what an open window holds of each is the fields of its stats, and sums
    windows = RolloutWindows(ROLLOUT_N)
    for index in range(20):
        windows.add(ended(f"{index}", index % 2 == 0, ["(10, 10)</think>"] * 1000, []))

    assert all(set(record) == set(RolloutWindows.RECORD_KEYS) for record in windows.window)
    assert len(windows.behavior.turn_n) == len(windows.behavior.coord_turn_n) == 4  # (class, first turn or later)
    assert windows.stats()["behavior"]["rollout/grounding/coord_turn_frac"] == 1.0
    windows.close()
    assert not windows.behavior.turn_n and windows.stats()["behavior"] == {}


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

    behavior = window_stats(records, window_start, ROLLOUT_N, {})["behavior"]

    expected = offline_metrics(episodes[window_start:])
    assert behavior == pytest.approx(expected)
    assert set(behavior) == set(expected)


def test_a_window_sums_its_episodes_in_any_order():
    draws = random.Random(7)
    episodes = [
        ended(f"{index}", draws.random() < 0.5, [random_text(draws) for _ in range(3)], [random_call(draws)])
        for index in range(30)
    ]
    shuffled = BehaviorWindow()
    in_order = BehaviorWindow()
    for record in episodes:
        in_order.add(record)
    for record in draws.sample(episodes, len(episodes)):
        shuffled.add(record)

    assert shuffled.metrics() == pytest.approx(in_order.metrics())
