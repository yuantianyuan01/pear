"""The report of the mix's separate evaluations (examples/eval/README.md): each run directory an evaluation of
eval_galaxea_dojo.sh on the mix's held-out starts, LIBERO's and galaxea_dojo's, under the mix's tool config, every
episode dumped (trajectory_dump.group_fraction=1.0). For each run: the success rates with Wilson 95% intervals,
LIBERO's by suite and galaxea_dojo's by family and by start; the episodes that ended by their response budget and by an
answer without an action; galaxea_dojo's turns whose thinking the tool's cap closed; apart from all of them, the starts
its env refused (refused records). For each run after the first: its paired difference from the first, start by
start, on the starts both played, with a stratified permutation test.
  python examples/eval/analyze_mix_eval.py <first run dir> <run dir> ... [--out <dir>]
"""

import argparse
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

Z95 = 1.959963984540054  # the standard normal's 97.5% quantile
DRAWS = 50_000  # the permutation test's draws
DRAW_CHUNK = 10_000
SEED = 0
LIBERO, GALAXEA = "LIBERO", "galaxea_dojo"
# what an env's arguments hold besides the variant of its task (its mode, subtask, profile ...)
GALAXEA_FIXED_KEYS = ("task", "reset_point", "seed", "enable_wrist_camera")


def wilson(k: int, n: int) -> tuple[float, float]:
    """The Wilson 95% interval of k successes in n."""
    p = k / n
    denominator = 1 + Z95**2 / n
    center = (p + Z95**2 / (2 * n)) / denominator
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n**2)) / denominator
    return center - half, center + half


def t_quantile(df: int) -> float:
    """Student's t 97.5% quantile for df degrees of freedom (Cornish-Fisher, within 1e-3 from df 10)."""
    z = Z95
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def start_of(env: dict) -> tuple[str, str, str, str]:
    """(family, group, start key, start label) of an episode's env arguments: LIBERO's group is its suite,
    galaxea_dojo's the family of its task (Manipulate, Appliance, Connector, Assembly)."""
    key = json.dumps(env, sort_keys=True)
    if "suite" in env:
        return LIBERO, env["suite"], key, f"{env['suite']} task {env['task_id']} trial {env['trial_id']}"
    variant = " ".join(f"{name}={value}" for name, value in sorted(env.items()) if name not in GALAXEA_FIXED_KEYS)
    label = f"{env['task']} {env['reset_point']} {variant} seed {env['seed']}".replace("  ", " ")
    return GALAXEA, env["task"].split("-")[0], key, label


def expected_starts(run: Path) -> Counter:
    """The episodes each start was to play, by its key: rollout.n per listing of its episode file in data.train_files
    (a file listed k times plays its starts k times), from the config of the run's latest launch; the files' products
    expanded as pear/agent_loop/dataset.py expands them ("a-b,c" ranges included)."""
    config_path = sorted((run / "hydra").glob("*/.hydra/config.yaml"))[-1]
    config = yaml.safe_load(config_path.read_text())
    expected = Counter()
    for episode_file in config["data"]["train_files"]:
        env = json.loads(Path(episode_file).read_text())["env"]
        for product in env if isinstance(env, list) else [env]:
            values = [
                [n for part in v.split(",") for n in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)]
                if isinstance(v, str)
                else list(v)
                for v in product.values()
            ]
            for combination in itertools.product(*values):
                expected[json.dumps(dict(zip(product, combination)), sort_keys=True)] += config["actor_rollout_ref"][
                    "rollout"
                ]["n"]
    return expected


def load_run(run: Path) -> tuple[list[dict], Counter]:
    """The run's episodes: its records (val_dumps/eval_<step>.jsonl) with how each ended and its turns, from its
    trajectory dump (an episode without one has end None); and apart from them its refused records (a session whose
    start its env refused, pear/eval/embodied.py), counted by start key."""
    [records_path] = sorted((run / "val_dumps").glob("eval_*.jsonl"))
    dumps = {}
    for path in sorted((run / "trajectories").glob("episodes-*.jsonl")):
        for line in path.open():
            dump = json.loads(line)
            dumps[dump["episode_uid"]] = {
                "end": dump["end_reason"],
                "turns": len(dump["turns"]),
                "capped_turns": sum(turn["think_capped"] for turn in dump["turns"]),
                "gen_tokens": sum(turn["gen_tokens"] for turn in dump["turns"]),
            }

    episodes, refused = [], Counter()
    for line in records_path.open():
        record = json.loads(line)
        if "refused" in record:
            refused[json.dumps(record["env"], sort_keys=True)] += 1
            continue
        episode = record["extra_fields"]["episode"]
        family, group, key, label = start_of(episode["env"])
        episodes.append(
            {
                "family": family,
                "group": group,
                "start": key,
                "label": label,
                "success": bool(episode["success"]),
                **dumps.get(episode["uid"], {"end": None}),
            }
        )
    return episodes, refused


def rate(k: int, n: int) -> dict:
    low, high = wilson(k, n)
    return {"successes": k, "episodes": n, "rate": k / n, "low": low, "high": high}


def ends(episodes: list[dict]) -> dict:
    """How the dumped episodes ended, their turns and the turns the thinking cap closed."""
    dumped = [e for e in episodes if e["end"] is not None]
    counts = Counter(e["end"] for e in dumped)
    turns = sum(e["turns"] for e in dumped)
    return {
        "episodes": len(episodes),
        "dumped": len(dumped),
        "end": {reason: counts[reason] / len(dumped) for reason in ("env", "budget", "parse")},
        "turns_per_episode": turns / len(dumped),
        "gen_tokens_per_episode": sum(e["gen_tokens"] for e in dumped) / len(dumped),
        "capped_turn_share": sum(e["capped_turns"] for e in dumped) / turns,
        "episodes_capped_share": sum(e["capped_turns"] > 0 for e in dumped) / len(dumped),
    }


def by_start(episodes: list[dict]) -> dict[str, dict]:
    starts = defaultdict(lambda: {"k": 0, "n": 0})
    for e in episodes:
        start = starts[e["start"]]
        start.update(label=e["label"], family=e["family"], group=e["group"])
        start["k"] += e["success"]
        start["n"] += 1
    return dict(starts)


def paired(first: dict[str, dict], other: dict[str, dict], keys: list[str], rng: np.random.Generator) -> dict:
    """other - first on the starts ``keys``: the mean of the per-start differences of the success rates with a paired-t
    95% interval, and the two-sided p of a stratified permutation test (under H0 a start's episodes of the two runs
    are exchangeable: the other run's successes at it are hypergeometric given the start's total)."""
    k_a = np.array([first[key]["k"] for key in keys])
    n_a = np.array([first[key]["n"] for key in keys])
    k_b = np.array([other[key]["k"] for key in keys])
    n_b = np.array([other[key]["n"] for key in keys])
    differences = k_b / n_b - k_a / n_a
    observed = differences.mean()
    half = t_quantile(len(keys) - 1) * differences.std(ddof=1) / math.sqrt(len(keys))

    successes = k_a + k_b
    extreme = 0
    for _ in range(DRAWS // DRAW_CHUNK):
        drawn = rng.hypergeometric(successes, n_a + n_b - successes, n_b, size=(DRAW_CHUNK, len(keys)))
        statistic = (drawn / n_b - (successes - drawn) / n_a).mean(axis=1)
        extreme += int(np.sum(np.abs(statistic) >= abs(observed) - 1e-12))
    return {
        "starts": len(keys),
        "difference": observed,
        "low": observed - half,
        "high": observed + half,
        "p": (extreme + 1) / (DRAWS + 1),
        "better": int(np.sum(differences > 0)),
        "worse": int(np.sum(differences < 0)),
        "tied": int(np.sum(differences == 0)),
    }


def percent(value: float) -> str:
    return f"{100 * value:.1f}"


def cell(r: dict) -> str:
    return f"{r['successes']}/{r['episodes']} = {percent(r['rate'])}% [{percent(r['low'])}, {percent(r['high'])}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories, the first the reference of the pairs")
    parser.add_argument("--out", type=Path, help="where report.md and report.json go (none: stdout alone)")
    args = parser.parse_args()

    names = [run.name for run in args.runs]
    if len(set(names)) != len(names):
        raise SystemExit(f"two runs share a directory name, which names them in the report: {names}")
    loaded = {run.name: load_run(run) for run in args.runs}
    runs = {name: episodes for name, (episodes, _) in loaded.items()}
    refused = {name: refused_starts for name, (_, refused_starts) in loaded.items()}
    groups = {}  # (family, group): the families' rows first, then their groups
    for family in (LIBERO, GALAXEA):
        groups[(family, "all")] = lambda e, family=family: e["family"] == family
        present = sorted({e["group"] for episodes in runs.values() for e in episodes if e["family"] == family})
        for group in present:
            groups[(family, group)] = lambda e, family=family, group=group: (
                e["family"] == family and e["group"] == group
            )

    report = {"runs": {name: str(run) for name, run in zip(names, args.runs)}, "success": {}, "ends": {}, "paired": {}}
    lines = ["# Mix evaluation", "", "Runs: " + ", ".join(f"{name} = `{run}`" for name, run in zip(names, args.runs))]

    lines += ["", "## Success (Wilson 95%)", "", "| family | group | " + " | ".join(names) + " |"]
    lines += ["| --- | --- |" + " --- |" * len(names)]
    for (family, group), member in groups.items():
        members = {name: [e for e in episodes if member(e)] for name, episodes in runs.items()}
        rates = {name: rate(sum(e["success"] for e in members[name]), len(members[name])) for name in names}
        report["success"][f"{family}/{group}"] = rates
        lines.append(f"| {family} | {group} | " + " | ".join(cell(rates[name]) for name in names) + " |")

    lines += ["", "## Ends, turns and the thinking cap", ""]
    lines += [
        "| family | run | episodes (dumped) | env end | budget end | parse end | turns/ep | gen tok/ep | capped turns | episodes with a capped turn |"
    ]
    lines += ["| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for family in (LIBERO, GALAXEA):
        for name, episodes in runs.items():
            e = ends([e for e in episodes if e["family"] == family])
            report["ends"][f"{family}/{name}"] = e
            lines.append(
                f"| {family} | {name} | {e['episodes']} ({e['dumped']}) | {percent(e['end']['env'])}% | "
                f"{percent(e['end']['budget'])}% | {percent(e['end']['parse'])}% | {e['turns_per_episode']:.1f} | "
                f"{e['gen_tokens_per_episode'] / 1000:.1f}k | {percent(e['capped_turn_share'])}% | "
                f"{percent(e['episodes_capped_share'])}% |"
            )

    starts = {name: by_start(episodes) for name, episodes in runs.items()}
    first = names[0]
    rng = np.random.default_rng(SEED)
    for name in names[1:]:
        lines += ["", f"## Paired difference {name} - {first}, start by start", ""]
        lines += [
            "| family | group | starts | difference (pp) [paired-t 95%] | permutation p | better / worse / tied |"
        ]
        lines += ["| --- | --- | --- | --- | --- | --- |"]
        for (family, group), member in groups.items():
            keys = sorted(
                key
                for key, start in starts[first].items()
                if key in starts[name] and member({"family": start["family"], "group": start["group"]})
            )
            result = paired(starts[first], starts[name], keys, rng)
            report["paired"][f"{name}-{first}/{family}/{group}"] = result
            lines.append(
                f"| {family} | {group} | {result['starts']} | {100 * result['difference']:+.1f} "
                f"[{100 * result['low']:+.1f}, {100 * result['high']:+.1f}] | {result['p']:.2g} | "
                f"{result['better']} / {result['worse']} / {result['tied']} |"
            )

    # the starts whose env refused them (refused records: outside every rate above), and those a run played fewer
    # times than its episode files and rollout.n gave beyond its refused sessions (a run that ended early, or one of an
    # evaluation before refused records, which left a refused start unrecorded)
    lines += ["", "## Refused starts and starts played short", ""]
    every_start = {key: start for name in names for key, start in starts[name].items()}
    for name, run in zip(names, args.runs):
        expected = expected_starts(run)
        refused_labels = [f"{start_of(json.loads(key))[3]} ({n})" for key, n in sorted(refused[name].items())]
        short = []
        for key, n in sorted(expected.items()):
            played = starts[name][key]["n"] if key in starts[name] else 0
            if played + refused[name][key] < n:
                short.append(f"{start_of(json.loads(key))[3]} ({played} of {n})")
        report.setdefault("refused", {})[name] = dict(refused[name])
        report.setdefault("short", {})[name] = short
        lines.append(
            f"- {name}: {sum(expected.values())} episodes expected, {len(runs[name])} recorded, "
            f"{sum(refused[name].values())} sessions refused"
            + (f" ({'; '.join(refused_labels)})" if refused_labels else "")
            + "; short: "
            + ("; ".join(short) if short else "none")
        )

    lines += ["", f"## {GALAXEA} by start (Wilson 95%)", "", "| start | " + " | ".join(names) + " |"]
    lines += ["| --- |" + " --- |" * len(names)]
    galaxea_keys = sorted(
        (key for key in every_start if every_start[key]["family"] == GALAXEA), key=lambda key: every_start[key]["label"]
    )
    report["starts"] = {name: starts[name] for name in names}
    for key in galaxea_keys:
        cells = []
        for name in names:
            start = starts[name].get(key)
            cells.append("-" if start is None else cell(rate(start["k"], start["n"])))
        lines.append(f"| {every_start[key]['label']} | " + " | ".join(cells) + " |")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.md").write_text(text)
        (args.out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
