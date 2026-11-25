"""Writes franka_trainval4.json: franka_val4's starts (its tasks, kinds and reset points, as many of each) with seeds of
the training pool franka_all in place of its held-out ones, for a comparison of the training's seeds with the held-out
seeds at the same composition. A task's seeds are drawn from its franka_all seeds in order, split into as many
contiguous runs as franka_val4 has starts of it, one at random from each run (random.Random(SEED)), so they spread over
the seeds the training draws.

    python scripts/galaxea_dojo_trainval_pool.py
"""

from __future__ import annotations

import collections
import itertools
import json
import random
from pathlib import Path

from pear.agent_loop.dataset import EpisodeDataset
from pear.envs.galaxea_dojo.env import GalaxeaDojoFrankaEnv

SEED = 20261125
CONFIGS = Path(__file__).resolve().parents[1] / "pear/envs/galaxea_dojo/configs"


def starts(name: str) -> tuple[dict, list[dict]]:
    """The episode file ``name`` and its starts' env args, in its order."""
    episode_file = json.loads((CONFIGS / f"{name}.json").read_text())
    rows = []
    for product in episode_file["env"]:
        values = [EpisodeDataset._parse_range(v) if isinstance(v, str) else list(v) for v in product.values()]
        rows.extend(dict(zip(product, combination, strict=True)) for combination in itertools.product(*values))
    return episode_file, rows


val_file, val = starts("franka_val4")
_, train = starts("franka_all")
train_seeds = collections.defaultdict(list)
for env_args in train:
    train_seeds[GalaxeaDojoFrankaEnv.task_name(env_args)].append(env_args["seed"])
by_task = collections.defaultdict(list)  # franka_val4's starts by task, in its order
for env_args in val:
    by_task[GalaxeaDojoFrankaEnv.task_name(env_args)].append(env_args)

rng = random.Random(SEED)
products = []
for task, rows in by_task.items():
    seeds = sorted(train_seeds[task])  # none for a task of franka_val4 that franka_all lacks: refused below
    if len(seeds) < len(rows):
        raise ValueError(f"{task}: {len(seeds)} training seeds for {len(rows)} starts")
    runs = [seeds[len(seeds) * i // len(rows) : len(seeds) * (i + 1) // len(rows)] for i in range(len(rows))]
    chosen = [rng.choice(run) for run in runs]
    template = {key: [value] for key, value in rows[0].items() if key != "seed"}
    products.append({**template, "seed": ",".join(str(seed) for seed in chosen)})

out = {**val_file, "env": products}
(CONFIGS / "franka_trainval4.json").write_text(json.dumps(out, indent=2) + "\n")
print(f"franka_trainval4.json: {sum(len(r) for r in by_task.values())} starts of {len(by_task)} tasks")
