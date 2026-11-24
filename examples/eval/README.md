# Evaluation

One recipe per benchmark:

| Recipe | Benchmark | Episodes |
| --- | --- | --- |
| `eval_libero.sh` | LIBERO | 2,000 |
| `eval_libero_plus.sh` | LIBERO-Plus | 10,030 |
| `eval_libero_pro.sh` | LIBERO-Pro | 10,000 |
| `eval_robodojo.sh` | RoboDojo's general_pickup and align_blocks | 328 |
| `eval_robolab.sh` | RoboLab-120 | 120 |
| `eval_galaxea_dojo.sh` | galaxea_dojo: `ROBOT=franka` (the default) Manipulate's six kinds, Appliance-TableLamp, Connector-RJ45, Connector-IO and Connector-PowerPlug, Assembly-NIST-Single from their first reset point, plus galaxea_dojo's staged starts of those without successes from it, of Appliance-Toaster (pre_serve only: its 140 s task outlasts the run's response tokens) and of four other Appliance-* (pre_reclose only: galaxea_dojo's own scripted teacher gives up on nearly all of their full 180 s tasks, and their 70 s pre_serve starts wait for a larger response budget), with the wrist camera; `ROBOT=arx` 40 of the 41 Robodojo-*, out of the default pool (galaxea_dojo's RoboDojo physics flings objects off the table under its own teacher too, and its upstream removed them after 5a5e438, the checkout they need; MakeKong is left out: its scripted opponent never knocks the tile over, so the task invalidates every episode) | 1,206, 2,000 |
| `eval_general.sh` | Nine reasoning, coding and vision benchmarks | |

## Robotic Benchmarks

Run a recipe on the head of a Ray cluster whose GPU nodes all started as `rollout`:
[Quick Start](../../docs/getting_started/quickstart.md) shows how to start one.

```bash
export WORK_DIR=<work dir> RAY_ADDRESS=<head ip>:6379
export GPU=h100    # H100 and H200. On GB300: GPU=gb300

ROLLOUT_NNODES=32 MODEL=<model dir> EVAL_STEP=<step> RUN=<run dir> bash examples/eval/eval_libero.sh

# RoboDojo on H100. On GB300: ROBODOJO_APPS_PER_GPU=24 ROLLOUT_NNODES=26 SIM_NNODES=6
ROLLOUT_NNODES=24 SIM_NNODES=8 \
  MODEL=<model dir> EVAL_STEP=<step> RUN=<run dir> bash examples/eval/eval_robodojo.sh
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `GPU` | Required | `h100` for H100 and H200, `gb300` for GB300 |
| `ROLLOUT_NNODES` | Required | The GPU nodes of the cluster, all started as `rollout` |
| `SIM_NNODES` | Required for RoboDojo, RoboLab and galaxea_dojo | The simulator nodes |
| `ROBODOJO_APPS_PER_GPU`, `ROBOLAB_APPS_PER_GPU` | 8, 10 | The Apps on a simulator GPU, an episode each |
| `ROBOT` | `franka` | galaxea_dojo's robot whose tasks it evaluates: `franka`, or `arx` (out of the default pool) |
| `GALAXEA_DOJO_PROCESSES_PER_GPU` | 16 | galaxea_dojo's simulator processes on a GPU, an episode each |
| `GALAXEA_DOJO_RENDERER` | `warp` | galaxea_dojo's renderer: `warp` (fast) or `rtx` (RTX path tracing at DLSS quality: truer light, 4-5 GB more GPU memory a process) |
| `SIM_GPUS_PER_NODE` | The GPUs of a rollout node | galaxea_dojo's servers on a simulator node, a GPU each |
| `MODEL` | Required | The model directory to evaluate |
| `MODEL_FILE` | `examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh` | The model's settings on each GPU |
| `EVAL_STEP` | Required | An integer that names the results, such as the checkpoint's step |
| `EPISODES` | The benchmark's full set | The episodes to run |
| `N` | 1 | The rollouts per episode |

The Apps cap the sessions in flight: `SIM_NNODES` x GPUs per node x Apps per GPU. Extra arguments are Hydra overrides.

galaxea_dojo's simulator nodes start as `galaxea_dojo` with `GALAXEA_DOJO_ROOT` (a galaxea_dojo checkout at
upstream 357b8f5 with the wrist camera and the Connector and NIST instructions of its merge request !3, whose assets
its own link_assets.sh linked) and `GALAXEA_DOJO_PYTHON` (the Python of its Isaac Lab 3.0 and Newton).

The records and the summary land in `$RUN/val_dumps/eval_<step>.jsonl` and `$RUN/val_dumps/eval_<step>_summary.json`.
A session whose start its env refused (InvalidStart) is a record of its own, `refused` set with the start's data source
and env arguments and no episode: outside the scores, and counted apart in the summary (`refused`,
`refused_by_data_source`). A group that failed otherwise ends the evaluation.

### The mix's checkpoints

A checkpoint of the LIBERO + galaxea_dojo mix (`examples/models/qwen3_8_27b_pear/train/run_mix.sh`, which validates
nothing in the run) is evaluated on its held-out starts under the mix's own conditions: `eval_galaxea_dojo.sh` with the
mix's tool config (LIBERO's response budget, galaxea_dojo's cap on a turn's thinking), LIBERO's worker variables, both
families' held-out files, training's top_p and budget, and every episode dumped:

```bash
ROLLOUT_NNODES=1 SIM_NNODES=1 SIM_GPUS_PER_NODE=8 SESSIONS_PER_REPLICA=32 N=4 MAX_RESPONSE=160000 \
  EPISODES=pear/envs/libero/configs/libero_gso_heldout_stateful.json,pear/envs/galaxea_dojo/configs/franka_val.json,pear/envs/galaxea_dojo/configs/franka_val.json \
  MODEL=<model dir> EVAL_STEP=<step> RUN=<run dir> bash examples/eval/eval_galaxea_dojo.sh \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.multi_turn.tool_config_path=examples/models/qwen3_8_27b_pear/train/libero_galaxea_dojo_tool_config.yaml \
  +ray_kwargs.ray_init.runtime_env.env_vars.LIBERO_CONFIG_PATH=$WORK_DIR/envs/libero/etc/libero \
  +ray_kwargs.ray_init.runtime_env.env_vars.LIBERO_PYTHON=$WORK_DIR/envs/libero/bin/python \
  +ray_kwargs.ray_init.runtime_env.env_vars.LIBERO_MESA_DIR=$WORK_DIR/envs/mesa \
  trajectory_dump.group_fraction=1.0
```

galaxea_dojo's file is listed twice, 8 episodes a start at `N=4`; a start its env refuses is recorded as refused, and
the evaluation ends by itself. `analyze_mix_eval.py <run dir> [<run dir> ...]` reports each run's success rates with
Wilson 95% intervals (LIBERO's by suite, galaxea_dojo's by family and by start), its budget and parse ends, its capped
turns and, apart from all of them, its refused starts; and the paired difference of each later run from the first,
start by start, with a stratified permutation test.

## General Benchmarks

The general benchmarks run through [EvalScope](https://github.com/modelscope/evalscope), on vLLM servers of their own.
Install them with `bash scripts/install.sh evalscope`, then:

```bash
export WORK_DIR=<work dir> MODEL=<model dir> NAME=<served name> RUN=<run dir>
export GPU=h100    # H100 and H200. On GB300: GPU=gb300

bash examples/eval/eval_general.sh serve                             # on every GPU node, left running
bash examples/eval/eval_general.sh run <host>:8000,<host>:8001,...   # on one of them
```
