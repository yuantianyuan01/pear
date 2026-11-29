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

    def record_group(self, task: str, values: list[float]) -> None:
        """Counts the successes and failures of a judged group of ``task``: the DAPO metric of its sessions, 0 or 1."""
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

    def draw(self, row_n: int) -> list[int]:
        """The indices of ``row_n`` rows drawn with replacement by their probabilities."""
        return [int(row) for row in self.rng.choice(len(self.row_family_ids), size=row_n, p=self.row_probabilities())]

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

        return {"tasks": tasks, "rng": self.rng.bit_generator.state}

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
