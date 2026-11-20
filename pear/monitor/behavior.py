from __future__ import annotations

import array
import collections
import math
import re
from typing import Any

import numpy as np

# What the rollout/grounding/* and rollout/move/* metrics read of an episode, and their sums over a window of episodes
# (BehaviorWindow, which RolloutWindows keeps). The agent loop records an episode's as it ends (PearAgentLoop.run): the
# pixel coordinates in each assistant turn's thinking (turn_coords) and each action the environment carried out (move).
# A backfill from a run's sim logs builds the same: turn_coords(line["text"], "</think>") of each turns_*.jsonl line of
# the episode in turn order, move(line["action"], line["executed"], line["outcome"]) of each actions_*.jsonl line of it
# with an action (the opening call has none), and the family's env class's OUTCOMES.
#
# A window counts whole episodes: every turn and action of an episode in the window where the episode ends, whatever
# the policy version that generated it (the trainer's rollout/* windows, the episodes that ended since the step before).
# The metrics so lag an analysis per policy version (a turn's own version) by up to an episode's length, and the
# failure columns lag most: an episode that fails by running out of its steps or tokens is the longest.

# a pixel coordinate as the model writes one in its thinking, "(123, 45)": two or three digits each
PIXEL_COORDS = re.compile(r"\(\s*\d{2,3}\s*,\s*\d{2,3}\s*\)")
# the action schema of a family of one arm, whose quantities the move metrics read; a family of another schema (two
# arms, say) has no move metrics
ONE_ARM_SCHEMA = {"arm": ("x", "y", "z", "roll", "pitch", "yaw"), "gripper": ("width",)}


def turn_coords(text: str, think_end: str | None) -> int:
    """The pixel coordinates in the thinking of a turn's ``text``: what comes before its last ``think_end``, all of it
    in a turn that never closed its thinking; none in a family that does not think (no think_end)."""
    if think_end is None:
        return 0

    thinking, closed, _ = text.rpartition(think_end)

    return len(PIXEL_COORDS.findall(thinking if closed else text))


def move(action: dict[str, dict[str, float]], executed: int, outcome: str | None) -> dict[str, Any]:
    """An action of a one-arm family that the environment carried out, as the move metrics read it: the arm's
    translation in cm (the length of its x, y, z change, by math.hypot: a huge change, which the protocol lets through
    and the controller clips, raises no overflow), whether it turns the tool (a roll, pitch or yaw change),
    whether it moves the gripper (a width change), whether it changes nothing, the native steps it executed and how the
    controller says it ended (None: the episode's native steps were spent before it, no controller ran)."""
    arm = action["arm"]

    return {
        "translation_cm": math.hypot(arm["x"], arm["y"], arm["z"]),
        "rotate": any(arm[name] != 0 for name in ("roll", "pitch", "yaw")),
        "gripper": action["gripper"]["width"] != 0,
        "noop": all(value == 0 for quantities in action.values() for value in quantities.values()),
        "executed": executed,
        "outcome": outcome,
    }


class BehaviorWindow:
    """The grounding and the movement of a window's episodes, summed as each ends from its record's ``success``,
    ``turn_coords``, ``moves`` and ``outcomes`` (every outcome its family's controller names: its env class's OUTCOMES,
    none for a family without move metrics): counts, and the translations of the actions (for their median and p90),
    whatever the episodes' length; an episode's class is "success" (the environment's) or "failure" (every other
    end)."""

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
