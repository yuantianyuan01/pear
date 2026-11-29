from __future__ import annotations

import array
import collections
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# What the rollout/grounding/*, rollout/move/*, rollout/think_cap/* and rollout/repetition/* metrics read of an episode,
# and their sums over a window of episodes (BehaviorWindow, which RolloutWindows keeps). The agent loop records an
# episode's as it ends (PearAgentLoop.run): its env class's name (env_class), the pixel coordinates in each assistant
# turn's thinking (turn_coords), each action the environment carried out, in a family of one arm (move), its turns whose
# thinking reached its tool's cap and was closed for it (capped_turns: PearAgentLoop.THINK_CLOSE), its turns that
# loop with the generated tokens of their loops, each from its onset to its end (loop_turns, loop_tokens:
# pear.agent_loop.repetition), and the top-word density of each turn with a word of thinking (top_word_densities:
# top_word_density, the lexical drift that comes before a loop). A backfill from a run's sim logs builds the same:
# turn_coords(line["text"], "</think>") and top_word_density(line["text"], "</think>") of each turns_*.jsonl line of
# the episode in turn order, move(line["action"], line["executed"], line["outcome"]) of each actions_*.jsonl line of it
# with an action (the opening call has none), the sums of the episode's turns_*.jsonl lines' think_capped and loop (its
# loop_tokens from loop_spans of a line's text re-encoded), and the EnvClassSpec of each env class of the run's tool
# config.
#
# The keys, over a window's episodes (BehaviorWindow.metrics):
#   rollout/grounding/*                every env class's turns: coord_turn_frac (the share of the turns with a pixel
#                                      coordinate in their thinking), coord_turn_frac/first_turn, .../later_turns,
#                                      coords_per_turn, success/coord_turn_frac, failure/coord_turn_frac
#   rollout/move/*                     every one-arm env class's actions: translation_cm/{mean,median,p90},
#                                      translation_cm/share_{lt1,1to2,2to5,5to10,ge10}, {rotate,gripper,noop}_frac,
#                                      native_steps/mean, success/translation_cm/mean, failure/translation_cm/mean, and
#                                      outcome/<outcome>: the share of all of them by each outcome of the union of their
#                                      env classes' OUTCOMES (0 for one none of them ended by); in a run of several
#                                      families each a mix that moves with the families' shares of the actions alone
#                                      (below): a family's behavior is its by_env keys'
#   rollout/grounding/by_env/<class>/  the same of each env class of the run's tool config, over its own turns, with
#                                      turns: their number
#   rollout/move/by_env/<class>/       the same of each one-arm env class of the run's tool config, over its own actions,
#                                      outcome/<outcome> by its own OUTCOMES, with actions: their number
#   rollout/think_cap/by_env/<class>/  each env class of the run's tool config: capped_turn_frac (the share of its turns
#                                      whose thinking was closed at its tool's cap) and capped_episodes (its episodes
#                                      with one such turn or more), both at 0 for an env class whose tool has no cap
#   rollout/repetition/by_env/<class>/ each env class of the run's tool config: loop_episodes (its episodes with a
#                                      looping turn or more), loop_turns and loop_tokens (the generated tokens of the
#                                      loops, each from its onset to its end: pear.agent_loop.repetition; under
#                                      loop_stop an episode's loop is its last turn's, cut 64 to ~1100 tokens after its
#                                      onset), top_word_density/{mean,p90} (over its turns with a word of thinking)
# The env classes come from the run's tool config, whatever ended in the window: a class's counts (turns, actions,
# capped_episodes, loop_*) are always there, at 0 when none of its turns or actions are in the window, and a ratio is
# left out without its turns or actions (the first or the later turns, the successes' or the failures'), never at a
# stand-in value. An action no controller ran (outcome None: the episode's native steps were spent before it) counts in
# every move ratio but has no outcome key.
#
# In a run of several families the keys over every env class are mixes of the families' turns and actions, weighted by
# each family's share of them in the window, and so move when that share moves while no family's behavior does: a family
# whose controller can never end an action by an outcome (budget, say) dilutes that outcome's share; a family whose
# actions are waits of its clock adds 0 cm noops to the translations and noop_frac; a family that does not think adds
# turns without coordinates. A family's behavior is read from its by_env keys. In a run of one family the keys over
# every env class are its own, the same as before the by_env keys.
#
# A window counts whole episodes: every turn and action of an episode in the window where the episode ends, whatever
# the policy version that generated it (the trainer's rollout/* windows, the episodes that ended since the step before).
# The metrics so lag an analysis per policy version (a turn's own version) by up to an episode's length, and the
# failure columns lag most: an episode that fails by running out of its steps or tokens is the longest.

# a pixel coordinate as the model writes one in its thinking, "(123, 45)": two or three digits each
PIXEL_COORDS = re.compile(r"\(\s*\d{2,3}\s*,\s*\d{2,3}\s*\)")
WORD = re.compile(r"\w+")  # a word of a turn's thinking, for its top-word density
TWO_ARM_PARTS = ("left_arm", "right_arm")  # the arms of a two-arm family's action, whose actions have no move metrics
# the parts of a one-arm family's action that move reads, and their quantities: those of its arm and its gripper
ONE_ARM_PARTS = {"arm": ("x", "y", "z", "roll", "pitch", "yaw"), "gripper": ("width",)}


def is_one_arm(schema: dict[str, tuple[str, ...]]) -> bool:
    """Whether a family's action ``schema`` is of one arm, whose actions the move metrics read: an "arm" part and no
    left or right arm. Its arm and gripper must then be ONE_ARM_PARTS's (EnvClassSpec.of checks them); other parts, such
    as a clock's wait, may be there too."""
    return "arm" in schema and not any(part in schema for part in TWO_ARM_PARTS)


def turn_coords(text: str, think_end: str | None) -> int:
    """The pixel coordinates in the thinking of a turn's ``text``: what comes before its last ``think_end``, all of it
    in a turn that never closed its thinking; none in a family that does not think (no think_end)."""
    if think_end is None:
        return 0

    thinking, closed, _ = text.rpartition(think_end)

    return len(PIXEL_COORDS.findall(thinking if closed else text))


def top_word_density(text: str, think_end: str | None) -> float | None:
    """The count of the most frequent word (WORD, lowercase) per 1000 words of the thinking of a turn's ``text`` (as
    turn_coords reads it); None for a turn without a word of thinking, as in a family that does not think."""
    if think_end is None:
        return None

    thinking, closed, _ = text.rpartition(think_end)
    words = collections.Counter(WORD.findall((thinking if closed else text).lower()))
    if not words:
        return None

    return 1000 * max(words.values()) / words.total()


def top_token_density(token_ids: np.ndarray, generated: np.ndarray, think_end_id: int | None) -> float | None:
    """The count of the most frequent generated token ID per 1000 thinking tokens (catches symbol collapses such as
    ``~+~+`` that WORD's ``\\w+`` misses); None without thinking tokens or in a family that does not think."""
    if think_end_id is None:
        return None

    think_ends = np.flatnonzero(token_ids == think_end_id)
    thinking = token_ids[: think_ends[-1]][generated[: think_ends[-1]]] if think_ends.size else token_ids[generated]
    if not thinking.size:
        return None

    _, counts = np.unique(thinking, return_counts=True)
    return float(1000.0 * counts.max() / thinking.size)


def move(action: dict[str, dict[str, float]], executed: int, outcome: str | None) -> dict[str, Any]:
    """An action of a one-arm family that the environment carried out, as the move metrics read it: the arm's
    translation in cm (the length of its x, y, z change, by math.hypot: a huge change, which the protocol lets through
    and the controller clips, raises no overflow), whether it turns the tool (a roll, pitch or yaw change),
    whether it moves the gripper (a width change), whether it changes neither the arm nor the gripper (its other parts,
    a clock's wait say, aside: an action that only waits changes nothing), the native steps it executed and how the
    controller says it ended (None: the episode's native steps were spent before it, no controller ran)."""
    arm, width = action["arm"], action["gripper"]["width"]

    return {
        "translation_cm": math.hypot(arm["x"], arm["y"], arm["z"]),
        "rotate": any(arm[name] != 0 for name in ("roll", "pitch", "yaw")),
        "gripper": width != 0,
        "noop": all(value == 0 for value in arm.values()) and width == 0,
        "executed": executed,
        "outcome": outcome,
    }


@dataclass(frozen=True)
class EnvClassSpec:
    """What the behavior metrics know of one env class of a run's tool config: its name (its episodes' env_class, its
    by_env keys'), whether its actions are of one arm (is_one_arm) and the outcomes its controller names (OUTCOMES)."""

    name: str
    one_arm: bool
    outcomes: tuple[str, ...]

    @classmethod
    def of(cls, env_class: type) -> EnvClassSpec:
        """The spec of ``env_class``; raises, naming the class and the part, for a one-arm class whose SCHEMA's arm or
        gripper is not ONE_ARM_PARTS's: here, as the launch begins, not in every episode's end, where move would fail."""
        schema, one_arm = env_class.SCHEMA, is_one_arm(env_class.SCHEMA)
        for part, quantities in ONE_ARM_PARTS.items() if one_arm else ():
            if part not in schema:
                raise ValueError(
                    f"{env_class.__name__}'s SCHEMA is of one arm (an arm part, no left or right one) without the "
                    f"part {part!r}, whose {', '.join(quantities)} the move metrics read"
                )
            if set(schema[part]) != set(quantities):
                raise ValueError(
                    f"{env_class.__name__}'s SCHEMA is of one arm with the part {part!r} of {', '.join(schema[part])}, "
                    f"not of the {', '.join(quantities)} the move metrics read"
                )

        return cls(env_class.__name__, one_arm, tuple(env_class.OUTCOMES))


class BehaviorWindow:
    """The grounding, the movement, the capped thinking and the loops of a window's episodes of a run's
    ``env_classes``, summed per env class as each ends from its record's ``env_class``, ``success``, ``turn_coords``,
    ``moves``, ``capped_turns``, ``loop_turns``, ``loop_tokens`` and ``top_word_densities``: counts, and the
    translations of the actions (for their median and p90) and the turns' top-word densities, whatever the episodes'
    length; an episode's class is "success" (the environment's) or
    "failure" (every other end). An episode of no env class of the run, actions of a two-arm one, an outcome its env
    class does not name, or more capped or looping turns than turns raise, the window as it was."""

    CLASSES = ("success", "failure")
    # the shares of the actions' translations, by their bins in cm: [low, high)
    TRANSLATION_BINS_CM = {
        "lt1": (0.0, 1.0),
        "1to2": (1.0, 2.0),
        "2to5": (2.0, 5.0),
        "5to10": (5.0, 10.0),
        "ge10": (10.0, math.inf),
    }

    def __init__(self, env_classes: Sequence[EnvClassSpec]) -> None:
        self.env_classes = {spec.name: spec for spec in env_classes}
        if len(self.env_classes) != len(env_classes):  # their by_env keys would mix them
            raise ValueError(f"the run's env classes share names: {sorted(spec.name for spec in env_classes)}")

        # by env class: the turns and those with a pixel coordinate in their thinking, by (env class, class, the
        # episode's first turn or not), and the pixel coordinates of its turns
        self.turn_n: collections.Counter[tuple[str, str, bool]] = collections.Counter()
        self.coord_turn_n: collections.Counter[tuple[str, str, bool]] = collections.Counter()
        self.coord_n: collections.Counter[str] = collections.Counter()
        # by one-arm env class: the actions' translations (cm) by class, the actions that rotate, grip, change nothing
        # (by (env class, which)), the native steps they executed and the actions by (env class, outcome)
        self.translations = {
            (name, cls): array.array("d")
            for name, spec in self.env_classes.items()
            if spec.one_arm
            for cls in self.CLASSES
        }
        self.move_n: collections.Counter[tuple[str, str]] = collections.Counter()
        self.executed_n: collections.Counter[str] = collections.Counter()
        self.outcome_n: collections.Counter[tuple[str, str | None]] = collections.Counter()
        # by env class: the turns whose thinking was closed at the cap, and the episodes with one such turn or more
        self.capped_turn_n: collections.Counter[str] = collections.Counter()
        self.capped_episode_n: collections.Counter[str] = collections.Counter()
        # by env class: the looping turns, the episodes with one or more, the tokens of their loops and the turns'
        # top-word densities
        self.loop_turn_n: collections.Counter[str] = collections.Counter()
        self.loop_episode_n: collections.Counter[str] = collections.Counter()
        self.loop_token_n: collections.Counter[str] = collections.Counter()
        self.top_word_densities = {name: array.array("d") for name in self.env_classes}
        self.top_token_densities = {name: array.array("d") for name in self.env_classes}

    def add(self, record: dict[str, Any]) -> None:
        """An episode that ended in the window."""
        name = record["env_class"]
        if name not in self.env_classes:
            raise ValueError(f"an episode of {name}, which is none of the run's env classes {sorted(self.env_classes)}")
        spec, moves = self.env_classes[name], record["moves"]
        if moves and not spec.one_arm:
            raise ValueError(f"an episode of {name} has move records: its actions are not of one arm")
        unnamed = {action["outcome"] for action in moves} - {None, *spec.outcomes}
        if unnamed:
            raise ValueError(f"an action of {name} ended by {sorted(unnamed)}, none of its OUTCOMES {spec.outcomes}")
        capped_turns, loop_turns = record["capped_turns"], record["loop_turns"]
        if not 0 <= capped_turns <= len(record["turn_coords"]):
            raise ValueError(f"an episode of {name} has {capped_turns} capped turns of {len(record['turn_coords'])}")
        if not 0 <= loop_turns <= len(record["turn_coords"]) or (loop_turns > 0) != (record["loop_tokens"] > 0):
            raise ValueError(
                f"an episode of {name} has {loop_turns} looping turns of {len(record['turn_coords'])} with "
                f"{record['loop_tokens']} loop tokens"
            )

        cls = "success" if record["success"] else "failure"
        for index, coords in enumerate(record["turn_coords"]):
            self.turn_n[name, cls, index == 0] += 1
            self.coord_turn_n[name, cls, index == 0] += coords > 0
            self.coord_n[name] += coords
        for action in moves:
            self.translations[name, cls].append(action["translation_cm"])
            self.move_n.update((name, which) for which in ("rotate", "gripper", "noop") if action[which])
            self.executed_n[name] += action["executed"]
            self.outcome_n[name, action["outcome"]] += 1
        self.capped_turn_n[name] += capped_turns
        self.capped_episode_n[name] += capped_turns > 0
        self.loop_turn_n[name] += loop_turns
        self.loop_episode_n[name] += loop_turns > 0
        self.loop_token_n[name] += record["loop_tokens"]
        self.top_word_densities[name].extend(record["top_word_densities"])
        if "top_token_densities" in record:
            self.top_token_densities[name].extend(record["top_token_densities"])

    def metrics(self) -> dict[str, float]:
        """The window's rollout/grounding/*, rollout/move/*, rollout/think_cap/* and rollout/repetition/* metrics under
        their logged keys: those over every env class (one-arm ones for the moves), then each env class's (by_env)."""
        names = list(self.env_classes)
        one_arm_names = [name for name in names if self.env_classes[name].one_arm]
        # in a run of several one-arm env classes, the outcomes of each over all of their actions
        outcomes = {outcome for name in one_arm_names for outcome in self.env_classes[name].outcomes}

        metrics = {
            **self._grounding("rollout/grounding/", names),
            **self._move("rollout/move/", one_arm_names, outcomes),
        }
        for name in names:
            prefix = f"rollout/grounding/by_env/{name}/"
            turn_n = sum(self.turn_n[name, cls, first] for cls in self.CLASSES for first in (True, False))
            metrics[f"{prefix}turns"] = turn_n
            metrics.update(self._grounding(prefix, [name]))
            prefix = f"rollout/think_cap/by_env/{name}/"
            metrics[f"{prefix}capped_episodes"] = self.capped_episode_n[name]
            if turn_n:
                metrics[f"{prefix}capped_turn_frac"] = self.capped_turn_n[name] / turn_n
            prefix = f"rollout/repetition/by_env/{name}/"
            metrics[f"{prefix}loop_episodes"] = self.loop_episode_n[name]
            metrics[f"{prefix}loop_turns"] = self.loop_turn_n[name]
            metrics[f"{prefix}loop_tokens"] = self.loop_token_n[name]
            if self.top_word_densities[name]:
                metrics[f"{prefix}top_word_density/mean"] = float(np.mean(self.top_word_densities[name]))
                metrics[f"{prefix}top_word_density/p90"] = float(np.percentile(self.top_word_densities[name], 90))
            if self.top_token_densities[name]:
                metrics[f"{prefix}top_token_density/mean"] = float(np.mean(self.top_token_densities[name]))
                metrics[f"{prefix}top_token_density/p90"] = float(np.percentile(self.top_token_densities[name], 90))
        for name in one_arm_names:
            prefix = f"rollout/move/by_env/{name}/"
            metrics[f"{prefix}actions"] = sum(len(self.translations[name, cls]) for cls in self.CLASSES)
            metrics.update(self._move(prefix, [name], set(self.env_classes[name].outcomes)))

        return metrics

    def _grounding(self, prefix: str, names: list[str]) -> dict[str, float]:
        """The grounding ratios of the turns of the env classes ``names``, each left out without its turns."""
        metrics = {}
        keys = [(name, cls, first) for name in names for cls in self.CLASSES for first in (True, False)]

        turn_n = sum(self.turn_n[key] for key in keys)
        if turn_n:
            metrics[f"{prefix}coord_turn_frac"] = sum(self.coord_turn_n[key] for key in keys) / turn_n
            metrics[f"{prefix}coords_per_turn"] = sum(self.coord_n[name] for name in names) / turn_n
        for first, position in ((True, "first_turn"), (False, "later_turns")):
            position_keys = [key for key in keys if key[2] == first]
            position_n = sum(self.turn_n[key] for key in position_keys)
            if position_n:
                metrics[f"{prefix}coord_turn_frac/{position}"] = (
                    sum(self.coord_turn_n[key] for key in position_keys) / position_n
                )
        for cls in self.CLASSES:
            class_keys = [key for key in keys if key[1] == cls]
            class_n = sum(self.turn_n[key] for key in class_keys)
            if class_n:
                metrics[f"{prefix}{cls}/coord_turn_frac"] = sum(self.coord_turn_n[key] for key in class_keys) / class_n

        return metrics

    def _move(self, prefix: str, names: list[str], outcomes: set[str]) -> dict[str, float]:
        """The move ratios of the actions of the one-arm env classes ``names``, with the share of each of ``outcomes``,
        all left out without an action; the successes' and the failures' mean translations each without its own."""
        metrics = {}

        by_class = {
            cls: np.array([value for name in names for value in self.translations[name, cls]], dtype=np.float64)
            for cls in self.CLASSES
        }
        translations = np.concatenate([by_class[cls] for cls in self.CLASSES])
        if translations.size:
            metrics[f"{prefix}translation_cm/mean"] = float(translations.mean())
            metrics[f"{prefix}translation_cm/median"] = float(np.median(translations))
            metrics[f"{prefix}translation_cm/p90"] = float(np.percentile(translations, 90))
            for bin_name, (low, high) in self.TRANSLATION_BINS_CM.items():
                metrics[f"{prefix}translation_cm/share_{bin_name}"] = float(
                    np.mean((translations >= low) & (translations < high))
                )
            for which in ("rotate", "gripper", "noop"):
                metrics[f"{prefix}{which}_frac"] = sum(self.move_n[name, which] for name in names) / translations.size
            metrics[f"{prefix}native_steps/mean"] = sum(self.executed_n[name] for name in names) / translations.size
            for outcome in outcomes:
                metrics[f"{prefix}outcome/{outcome}"] = (
                    sum(self.outcome_n[name, outcome] for name in names) / translations.size
                )
        for cls in self.CLASSES:
            if by_class[cls].size:
                metrics[f"{prefix}{cls}/translation_cm/mean"] = float(np.mean(by_class[cls]))

        return metrics
