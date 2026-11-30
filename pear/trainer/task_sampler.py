import argparse
import ast
import json
import re

import numpy as np


class TaskSampler:
    """Draws the training rows in place of the dataloader's uniform pass over them (task_sampling). Each family (a
    row's tool) keeps its share of the draws, its share of the rows, so the families' mix stays the episode files'
    (run_mix.sh). A family of ``adapted_families`` (task_sampling.env_classes) draws its tasks by weight: with
    probability ``epsilon`` a task uniformly among its tasks, otherwise by the posterior probability that a group of
    the task is mixed (successes and failures both), the one kind of group the DAPO filter keeps; a task's rows (its
    seeds) alike. Every other family draws its rows uniformly.

    A task's posterior on its pass rate is Beta(s + m μ, f + m (1 - μ)): s and f the successes and failures of its
    judged groups, each step discounted by ``decay`` (a task not drawn for a while drifts back to its prior, the policy
    having moved on); m ``prior_strength``, in episodes; μ its data source's pass rate, the counts of the source's tasks
    pooled with m episodes at its family's pooled rate (under a Beta(1, 1) prior): a task with few episodes of its own
    leans on its data source's, a data source with few on its family's. The probability that a group of n is mixed is
    1 - E[p^n] - E[(1 - p)^n], both moments the Beta's in closed form."""

    def __init__(
        self,
        row_tasks: list[str],
        row_sources: list[str],
        row_families: list[str],
        *,
        adapted_families: list[str],
        group_size: int,
        decay: float,
        prior_strength: float,
        epsilon: float,
        seed: int,
        pool_families: bool = False,
        task_weight_power: float = 0.0,
        warm_windows: list[dict] | None = None,
    ) -> None:
        if not 0.0 < decay <= 1.0:
            raise ValueError(f"task_sampling.decay={decay}: in (0, 1], 1 never forgets")
        if prior_strength <= 0.0:
            raise ValueError(f"task_sampling.prior_strength={prior_strength}: a positive number of episodes")
        if not 0.0 < epsilon <= 1.0:
            raise ValueError(f"task_sampling.epsilon={epsilon}: in (0, 1], every task keeps a chance to be drawn")
        if not 0.0 <= task_weight_power <= 1.0:
            raise ValueError(f"task_sampling.task_weight_power={task_weight_power}: in [0, 1]")
        if not len(row_tasks) == len(row_sources) == len(row_families):
            raise ValueError("every row needs its task, its data source and its family")
        unknown_families = sorted(set(adapted_families) - set(row_families))
        if not adapted_families or unknown_families:
            raise ValueError(
                f"task_sampling.env_classes={list(adapted_families)}: one or more env classes of the rows' tools "
                f"({sorted(set(row_families))}); {unknown_families} has no row"
            )
        if pool_families and set(adapted_families) != set(row_families):
            unadapted = sorted(set(row_families) - set(adapted_families))
            raise ValueError(
                f"task_sampling.pool_families=true requires every family of the rows in env_classes; missing {unadapted}"
            )

        self.group_size = group_size
        self.decay_factor = decay
        self.prior_strength = prior_strength
        self.epsilon = epsilon
        self.pool_families = pool_families
        self.task_weight_power = task_weight_power
        self.rng = np.random.default_rng(seed)
        self.row_tasks = row_tasks  # a row's task by its index, the tag of the groups dispatched from it

        self.families = sorted(set(row_families))
        family_index = {family: index for index, family in enumerate(self.families)}
        self.row_family_ids = np.array([family_index[family] for family in row_families])
        self.family_row_n = np.bincount(self.row_family_ids, minlength=len(self.families))
        self.adapted_family_ids = sorted(family_index[family] for family in set(adapted_families))
        adapted = np.isin(self.row_family_ids, self.adapted_family_ids)

        # the tasks of the adapted families, each of one data source and one family: its rows'
        sources_by_task: dict[str, set[tuple[str, str]]] = {}
        for task, source, family, is_adapted in zip(row_tasks, row_sources, row_families, adapted, strict=True):
            if is_adapted:
                sources_by_task.setdefault(task, set()).add((family, source))
        mixed_tasks = [task for task, sources in sources_by_task.items() if len(sources) > 1]
        if mixed_tasks:
            raise ValueError(f"a task's rows have one data source and one family: {mixed_tasks[:5]} have several")
        self.tasks = sorted(sources_by_task)
        self.task_index = {task: index for index, task in enumerate(self.tasks)}
        task_sources = [next(iter(sources_by_task[task])) for task in self.tasks]
        source_index = {source: index for index, source in enumerate(sorted(set(task_sources)))}
        self.task_source_ids = np.array([source_index[source] for source in task_sources])
        self.task_family_ids = np.array([family_index[family] for family, _ in task_sources])
        self.source_family_ids = np.array([family_index[family] for family, _ in sorted(source_index)])
        # a row's task among the adapted families' (-1: a row of a family drawn uniformly)
        self.row_task_ids = np.array(
            [self.task_index[task] if is_adapted else -1 for task, is_adapted in zip(row_tasks, adapted, strict=True)]
        )
        self.task_row_n = np.bincount(self.row_task_ids[adapted], minlength=len(self.tasks))

        self.counts = np.zeros((len(self.tasks), 2))  # a task's discounted successes and failures
        self._row_probabilities: np.ndarray | None = None  # those of the counts, until they change

        # rows grouped by task index and by family index (for rotating warm working-set windows)
        self._rows_by_task: list[np.ndarray] = [
            np.flatnonzero(self.row_task_ids == task_id) for task_id in range(len(self.tasks))
        ]
        self._rows_by_family: list[np.ndarray] = [
            np.flatnonzero(self.row_family_ids == family_id) for family_id in range(len(self.families))
        ]
        self._warm_window_configs: dict[int, dict] = {}
        self._warm_windows: dict[int, dict] = {}
        for spec in warm_windows or ():
            env_class = spec["env_class"]
            if env_class not in family_index:
                raise ValueError(f"task_sampling.warm_windows: unknown env_class {env_class!r} (have {self.families})")
            family_id = family_index[env_class]
            if family_id in self._warm_window_configs:
                raise ValueError(f"task_sampling.warm_windows: duplicate env_class {env_class!r}")
            size = int(spec["size"])
            uses = int(spec["uses"])
            max_consec_fails = int(spec["max_consec_fails"]) if "max_consec_fails" in spec else 0
            retire_on_all_pass = bool(spec["retire_on_all_pass"]) if "retire_on_all_pass" in spec else True
            if size < 1 or uses < 1 or max_consec_fails < 0:
                raise ValueError(
                    f"task_sampling.warm_windows[{env_class}]: size={size} (>=1), uses={uses} (>=1), "
                    f"max_consec_fails={max_consec_fails} (>=0)"
                )
            self._warm_window_configs[family_id] = {
                "size": min(size, len(self._rows_by_family[family_id])),
                "uses": uses,
                "max_consec_fails": max_consec_fails,
                "retire_on_all_pass": retire_on_all_pass,
            }
            self._warm_windows[family_id] = {"slots": [], "cursor": 0, "rotations": 0}

    def _sample_fresh_row(self, family_id: int, exclude_rows: set[int]) -> int:
        """Draws one fresh row of ``family_id`` from its current adaptive task distribution, avoiding ``exclude_rows``
        when possible."""
        probs = self.row_probabilities()
        family_rows = self._rows_by_family[family_id]
        if family_id in self.adapted_family_ids:
            tasks = np.flatnonzero(self.task_family_ids == family_id)
            shares = self.task_shares()[tasks]
            task_id = int(self.rng.choice(tasks, p=shares / shares.sum()))
            candidates = self._rows_by_task[task_id]
            available = [int(r) for r in candidates if int(r) not in exclude_rows]
            pool = available if available else [int(r) for r in candidates]
            return int(pool[int(self.rng.integers(len(pool)))])
        family_probs = probs[family_rows]
        return int(self.rng.choice(family_rows, p=family_probs / family_probs.sum()))

    def _fill_warm_window(self, family_id: int) -> None:
        cfg = self._warm_window_configs[family_id]
        window = self._warm_windows[family_id]
        slots = window["slots"]
        active = {slot["row"] for slot in slots}
        while len(slots) < cfg["size"]:
            row = self._sample_fresh_row(family_id, active)
            active.add(row)
            slots.append({"row": row, "uses_left": cfg["uses"], "consec_fails": 0})

    def _replace_window_slot(self, family_id: int, slot_idx: int) -> None:
        cfg = self._warm_window_configs[family_id]
        window = self._warm_windows[family_id]
        slots = window["slots"]
        active = {slot["row"] for slot in slots}
        row = self._sample_fresh_row(family_id, active)
        slots[slot_idx] = {"row": row, "uses_left": cfg["uses"], "consec_fails": 0}
        window["rotations"] += 1

    def record_group(self, task: str, values: list[float], row_index: int | None = None) -> None:
        """Counts the successes and failures of a judged group of ``task``: the DAPO metric of its sessions, 0 or 1.
        When ``row_index`` belongs to a warm-windowed family, also handles early retirement on all-pass or repeated
        all-fail groups."""
        # a task of a family drawn uniformly, or one of the pool of the checkpoint a group was restored from that these
        # rows do not have: nothing to weigh
        if task not in self.task_index:
            return
        outcomes = np.asarray(values, dtype=float)
        if len(outcomes) != self.group_size or not np.isin(outcomes, (0.0, 1.0)).all():
            raise ValueError(f"a group of {task} judged by {values}: {self.group_size} outcomes of 0 or 1 expected")

        successes = outcomes.sum()
        self.counts[self.task_index[task]] += (successes, self.group_size - successes)
        self._row_probabilities = None

        if row_index is None or not (0 <= row_index < len(self.row_family_ids)):
            return
        family_id = int(self.row_family_ids[row_index])
        if family_id not in self._warm_windows:
            return
        cfg = self._warm_window_configs[family_id]
        slots = self._warm_windows[family_id]["slots"]
        for slot_idx, slot in enumerate(slots):
            if slot["row"] != row_index:
                continue
            if cfg["retire_on_all_pass"] and successes == self.group_size:
                self._replace_window_slot(family_id, slot_idx)
            elif successes == 0.0:
                slot["consec_fails"] += 1
                if cfg["max_consec_fails"] > 0 and slot["consec_fails"] >= cfg["max_consec_fails"]:
                    self._replace_window_slot(family_id, slot_idx)
            else:
                slot["consec_fails"] = 0
            break

    def record_failure(self, row_index: int) -> None:
        """Counts a rollout-failed group (e.g. broken sim case / unusable camera) toward early warm-window retirement
        without altering task success-rate counts."""
        if not (0 <= row_index < len(self.row_family_ids)):
            return
        family_id = int(self.row_family_ids[row_index])
        if family_id not in self._warm_windows:
            return
        cfg = self._warm_window_configs[family_id]
        if cfg["max_consec_fails"] <= 0:
            return
        for slot_idx, slot in enumerate(self._warm_windows[family_id]["slots"]):
            if slot["row"] != row_index:
                continue
            slot["consec_fails"] += 1
            if slot["consec_fails"] >= cfg["max_consec_fails"]:
                self._replace_window_slot(family_id, slot_idx)
            break

    def decay(self) -> None:
        """Ages the counted outcomes by a step of the policy."""
        self.counts *= self.decay_factor
        self._row_probabilities = None

    def task_posteriors(self) -> tuple[np.ndarray, np.ndarray]:
        """Each task's posterior probability that a group is mixed and its posterior mean pass rate."""
        successes, failures = self.counts.T
        family_successes = np.bincount(self.task_family_ids, weights=successes, minlength=len(self.families))
        family_episodes = np.bincount(self.task_family_ids, weights=successes + failures, minlength=len(self.families))
        family_mean = (family_successes + 1.0) / (family_episodes + 2.0)
        source_successes = np.bincount(self.task_source_ids, weights=successes)
        source_episodes = np.bincount(self.task_source_ids, weights=successes + failures)
        source_mean = (source_successes + self.prior_strength * family_mean[self.source_family_ids]) / (
            source_episodes + self.prior_strength
        )
        prior_mean = source_mean[self.task_source_ids]
        alpha = successes + self.prior_strength * prior_mean
        beta = failures + self.prior_strength * (1.0 - prior_mean)

        # E[p^n] and E[(1 - p)^n] of Beta(alpha, beta): prod_i (alpha + i) / (alpha + beta + i), i < n
        offsets = np.arange(self.group_size)[:, None]
        all_pass = np.prod((alpha + offsets) / (alpha + beta + offsets), axis=0)
        all_fail = np.prod((beta + offsets) / (alpha + beta + offsets), axis=0)

        return 1.0 - all_pass - all_fail, alpha / (alpha + beta)

    def task_shares(self) -> np.ndarray:
        """Each task's share of its family's draws (or of all draws when ``pool_families`` is true): ``epsilon`` by its
        base weight (``task_row_n ** task_weight_power``), the rest by ``base_weight * mixed``."""
        mixed, _ = self.task_posteriors()
        base = self.task_row_n.astype(float) ** self.task_weight_power
        weighted_mixed = base * mixed
        if self.pool_families:
            return self.epsilon * base / base.sum() + (1.0 - self.epsilon) * weighted_mixed / weighted_mixed.sum()

        family_base = np.bincount(self.task_family_ids, weights=base, minlength=len(self.families))
        family_mixed = np.bincount(self.task_family_ids, weights=weighted_mixed, minlength=len(self.families))
        return (
            self.epsilon * base / family_base[self.task_family_ids]
            + (1.0 - self.epsilon) * weighted_mixed / family_mixed[self.task_family_ids]
        )

    def row_probabilities(self) -> np.ndarray:
        """The probability of drawing each row: its family's share of the rows (or unified across families when
        ``pool_families`` is true), split among an adapted family's tasks by their shares and evenly among a task's
        rows."""
        if self._row_probabilities is None:
            if self.pool_families:
                self._row_probabilities = self.task_shares()[self.row_task_ids] / self.task_row_n[self.row_task_ids]
            else:
                row_n = len(self.row_family_ids)
                probabilities = 1.0 / row_n * np.ones(row_n)  # a family's share of the rows, evenly among them
                adapted = self.row_task_ids >= 0
                task_ids = self.row_task_ids[adapted]
                family_masses = self.family_row_n[self.task_family_ids[task_ids]] / row_n
                probabilities[adapted] = family_masses * self.task_shares()[task_ids] / self.task_row_n[task_ids]
                self._row_probabilities = probabilities

        return self._row_probabilities

    def commit_window_row(self, row_index: int) -> None:
        """Commits one actually-dispatched draw of ``row_index`` for its family's warm window: advances the round-robin
        cursor, decrements ``uses_left``, and rotates the slot to a fresh row once its uses are spent."""
        family_id = int(self.row_family_ids[row_index])
        if family_id not in self._warm_windows:
            return
        window = self._warm_windows[family_id]
        slots = window["slots"]
        for slot_idx, slot in enumerate(slots):
            if slot["row"] == row_index:
                window["cursor"] = (slot_idx + 1) % len(slots)
                slot["uses_left"] -= 1
                if slot["uses_left"] <= 0:
                    self._replace_window_slot(family_id, slot_idx)
                return

    def draw(self, row_n: int, *, auto_commit: bool = True) -> list[int]:
        """The indices of ``row_n`` rows drawn with replacement by their probabilities (or round-robin from the family's
        rotating warm window for families configured in ``warm_windows``). When ``auto_commit`` is False, warm-window
        draws do not advance the cursor or decrement ``uses_left`` until ``commit_window_row`` is called (so rows
        skipped by a tool's session cap never burn or rotate the warm window)."""
        probs = self.row_probabilities()
        if not self._warm_windows:
            return [int(row) for row in self.rng.choice(len(self.row_family_ids), size=row_n, p=probs)]

        family_probs = np.bincount(self.row_family_ids, weights=probs, minlength=len(self.families))
        family_probs = family_probs / family_probs.sum()
        drawn_families = self.rng.choice(len(self.families), size=row_n, p=family_probs)
        rows: list[int] = []
        for family_id in drawn_families:
            fid = int(family_id)
            if fid not in self._warm_windows:
                family_rows = self._rows_by_family[fid]
                fprobs = probs[family_rows]
                rows.append(int(self.rng.choice(family_rows, p=fprobs / fprobs.sum())))
                continue
            self._fill_warm_window(fid)
            window = self._warm_windows[fid]
            slots = window["slots"]
            slot_idx = window["cursor"] % len(slots)
            row = slots[slot_idx]["row"]
            rows.append(row)
            if auto_commit:
                self.commit_window_row(row)
        return rows

    def metrics(self) -> dict[str, float]:
        """Of each adapted family (by its env class's name), under its tasks' shares and under the uniform draw of its
        rows: the posterior share of its groups the DAPO filter keeps (expected_kept, expected_kept_uniform); the number
        of tasks its draws spread over, the exponential of their entropy (effective_tasks); its counted episodes,
        discounted (episodes); and when ``pool_families`` is true, its dynamic share of all draws (family_share)."""
        mixed, _ = self.task_posteriors()
        shares = self.task_shares()
        metrics = {}
        for family_id in self.adapted_family_ids:
            tasks = self.task_family_ids == family_id
            prefix = f"task_sampling/{self.families[family_id].rsplit('.', 1)[-1]}"
            family_share = float(shares[tasks].sum())
            within = shares[tasks] / family_share
            metrics[f"{prefix}/expected_kept"] = float(within @ mixed[tasks])
            row_shares = self.task_row_n[tasks] / self.task_row_n[tasks].sum()
            metrics[f"{prefix}/expected_kept_uniform"] = float(row_shares @ mixed[tasks])
            metrics[f"{prefix}/effective_tasks"] = float(np.exp(-(within * np.log(within)).sum()))
            metrics[f"{prefix}/episodes"] = float(self.counts[tasks].sum())
            if self.pool_families:
                metrics[f"{prefix}/family_share"] = family_share
            if family_id in self._warm_windows:
                window = self._warm_windows[family_id]
                metrics[f"{prefix}/window_size"] = float(len(window["slots"]))
                metrics[f"{prefix}/window_rotations"] = float(window["rotations"])

        return metrics

    def state_dict(self) -> dict:
        """The counts and the generator's state, with each task's posterior and share of its family's draws to read."""
        mixed, mean = self.task_posteriors()
        shares = self.task_shares()
        tasks = {
            task: {
                "successes": float(self.counts[index, 0]),
                "failures": float(self.counts[index, 1]),
                "pass_rate": float(mean[index]),
                "mixed": float(mixed[index]),
                "share": float(shares[index]),
            }
            for index, task in enumerate(self.tasks)
        }
        state = {"tasks": tasks, "rng": self.rng.bit_generator.state}
        if self._warm_windows:
            state["warm_windows"] = {
                self.families[fid]: {
                    "slots": [dict(slot) for slot in window["slots"]],
                    "cursor": int(window["cursor"]),
                    "rotations": int(window["rotations"]),
                }
                for fid, window in self._warm_windows.items()
            }
        return state

    def load_state_dict(self, state: dict) -> list[str]:
        """Restores the counts and the generator's state; returns the tasks of the state these rows do not have, whose
        counts are dropped (a task of these rows the state does not have starts at its prior)."""
        self.counts[:] = 0.0
        dropped = []
        for task, entry in state["tasks"].items():
            if task in self.task_index:
                self.counts[self.task_index[task]] = (entry["successes"], entry["failures"])
            else:
                dropped.append(task)
        self.rng.bit_generator.state = state["rng"]
        self._row_probabilities = None

        saved_windows = state.get("warm_windows", {})
        for fid, window in self._warm_windows.items():
            saved = saved_windows.get(self.families[fid])
            if not saved:
                window["slots"], window["cursor"], window["rotations"] = [], 0, 0
                continue
            cfg = self._warm_window_configs[fid]
            valid_slots = [
                {
                    "row": int(slot["row"]),
                    "uses_left": int(slot["uses_left"]),
                    "consec_fails": int(slot["consec_fails"]),
                }
                for slot in saved["slots"]
                if 0 <= int(slot["row"]) < len(self.row_family_ids)
                and int(self.row_family_ids[int(slot["row"])]) == fid
                and int(slot["uses_left"]) > 0
            ][: cfg["size"]]
            window["slots"] = valid_slots
            window["cursor"] = int(saved["cursor"]) % len(valid_slots) if valid_slots else 0
            window["rotations"] = int(saved["rotations"])

        return dropped


EPISODE_END_PATTERN = re.compile(r"EPISODE_END (\{.*\})")  # the agent loop's record of an episode's end


def warm_start_state(log_paths: list[str], env_classes: list[str], decay: float, seed: int) -> dict:
    """A task sampler's state (TaskSampler.load_state_dict) from the EPISODE_END lines of a run's logs: the training
    episodes of the env classes (by name, as the records name them), each once (by episode_uid), counted as a success or
    a failure of its task and discounted by ``decay`` per step from its dispatch step to the latest one; the generator
    of ``seed``."""
    records = {}
    for log_path in log_paths:
        with open(log_path, errors="replace") as log:
            for line in log:
                match = EPISODE_END_PATTERN.search(line)
                if match is not None:
                    record = ast.literal_eval(match.group(1))
                    if not record["validation"] and record["env_class"] in env_classes:
                        records[record["episode_uid"]] = record
    if not records:
        raise ValueError(f"no training episode of {env_classes} in {log_paths}")

    last_step = max(record["step"] for record in records.values())
    counts: dict[str, list[float]] = {}
    for record in records.values():
        weight = decay ** (last_step - record["step"])
        task_counts = counts.setdefault(record["task"], [0.0, 0.0])
        task_counts[0 if record["success"] else 1] += weight
    tasks = {task: {"successes": s, "failures": f} for task, (s, f) in sorted(counts.items())}

    return {
        "tasks": tasks,
        "rng": np.random.default_rng(seed).bit_generator.state,
        # what the counts are of, which a load leaves aside
        "warm_start": {"logs": log_paths, "episodes": len(records), "last_step": last_step, "decay": decay},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Writes a task sampler's warm start (task_sampling.warm_start) from the EPISODE_END lines of logs."
    )
    parser.add_argument("logs", nargs="+", help="logs with the run's EPISODE_END lines (train.log, pod logs)")
    parser.add_argument("--env-class", action="append", required=True, help="an adapted env class's name, as logged")
    parser.add_argument("--decay", type=float, required=True, help="the run's task_sampling.decay")
    parser.add_argument("--seed", type=int, default=0, help="the seed of the generator the state carries")
    parser.add_argument("--output", required=True, help="the JSON file to write")
    arguments = parser.parse_args()

    state = warm_start_state(arguments.logs, arguments.env_class, arguments.decay, arguments.seed)
    with open(arguments.output, "w") as f:
        json.dump(state, f, indent=1)
    print(json.dumps(state["warm_start"]))
