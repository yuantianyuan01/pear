#!/usr/bin/env bash
# LIBERO and RoboUniverse-10K's Franka tasks in one GRPO run of Qwen3.8-27B, from a model directory written from a
# checkpoint of stage 1 (scripts/export_checkpoint.sh): LIBERO's goal, spatial and object suites with their episodes
# kept live (libero_gso_all_stateful, 1500 episodes, 30 tasks) and RoboUniverse-10K's Franka train split (3656
# episodes, 20 categories) pooled into one cross-family adaptive TaskSampler (pool_families=true,
# task_weight_power=0.5, no fixed per-family mix ratio), at a 160k response budget with token-mean, 128 groups x 8 per
# step: the actor and the replicas on the trainer and rollout machines (or colocated on the same ones,
# GPU=b200_colocated) with LIBERO's simulators, RoboUniverse's on machines of their own, whose processes reuse one warm
# Kit backend per case across its group of 8 episodes. Run it on the Ray head of a cluster started with
# scripts/start_ray_node.sh, the simulator machines as robouniverse (examples/README.md). Extra arguments are Hydra
# overrides; an existing RUN resumes from RUN/ckpt:
#   WORK_DIR=<work dir> GPU=<gb300 | h100 | b200 | b200_colocated> TRAINER_NNODES=<trainer machines> \
#     ROLLOUT_NNODES=<rollout machines> SIM_NNODES=<robouniverse machines> MODEL=<stage 1's model directory> \
#     RUN=<run dir> bash examples/models/qwen3_8_27b_pear/train/run_mix_robouniverse.sh
set -euo pipefail

# resolved: the simulator machines' containers mount the repository at its resolved path
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd -P)
cd "$ROOT"

# ---- user-adjustable ----
WORK_DIR=${WORK_DIR:?the directory scripts/install.sh built}
GPU=${GPU:?gb300 | h100 | b200 | b200_colocated}
RUN=${RUN:?the run directory}
TRAINER_NNODES=${TRAINER_NNODES:?the machines started as trainer}
ROLLOUT_NNODES=${ROLLOUT_NNODES:?the machines started as rollout}
SIM_NNODES=${SIM_NNODES:?the robouniverse simulator machines}
MODEL=${MODEL:?the model directory written from a checkpoint of stage 1}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
# the head's own disk: the LOCAL_DIR scripts/start_ray_node.sh got there, with the caches of what is compiled
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}
# the two families' episode files, one each: StatefulLiberoEnv's and RoboUniverseFrankaEnv's
LIBERO_EPISODES=${LIBERO_EPISODES:-$ROOT/pear/envs/libero/configs/libero_gso_all_stateful.json}
ROBOUNIVERSE_EPISODES=${ROBOUNIVERSE_EPISODES:-$ROOT/pear/envs/robouniverse/configs/robouniverse_franka_train.json}
# the validation's episodes, comma-separated, of the same two env classes
VAL_EPISODES=${VAL_EPISODES:-$ROOT/pear/envs/libero/configs/libero_gso_heldout_stateful.json,$ROOT/pear/envs/robouniverse/configs/robouniverse_franka_val.json}
# a validation every TEST_FREQ steps and at the last one (-1: none), one more before the first step with
# VAL_BEFORE_TRAIN=true; its success rates go to the metrics as val-success/<task>/rate and val-success/all/rate
TEST_FREQ=${TEST_FREQ:--1}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-false}
# the share of the prompt groups whose episodes are written whole, a JSON line each, to RUN/trajectories; above 0 every
# validation episode is written too (0: none)
DUMP_FRACTION=${DUMP_FRACTION:-0.1}
# λ of the length bonus of a group's successful episodes (training.yaml): a number from 0 (off) to 0.5
LENGTH_BONUS=${LENGTH_BONUS:-0.05}
# dead-zone floor in generated tokens (0: symmetric; >0: one-sided penalty only above this length)
LENGTH_BONUS_FLOOR=${LENGTH_BONUS_FLOOR:-25000}
# a of the repetition penalty of looping turns (training.yaml): a number, 0: off
REPETITION_PENALTY=${REPETITION_PENALTY:-1.0}
# true: terminate a training episode at its first loop (base.yaml)
LOOP_STOP=${LOOP_STOP:-true}
# terminate a training episode after this many consecutive pure-zero actions (0: off)
NOOP_STOP=${NOOP_STOP:-3}
# every episode's camera frames as the model saw them turn by turn, one file per episode in
# RUN/frames/<UTC hour>/<episode uid>.zip; false: none
SAVE_FRAMES=${SAVE_FRAMES:-true}
# true: the vision tower keeps its weights (actor.freeze_vision_tower)
FREEZE_VISION=${FREEZE_VISION:-true}
# simulator sizing overrides; unset: the tool config's own defaults (6 procs/GPU, 1 open/server, 8 eps/proc, 8 procs/case)
ROBOUNIVERSE_PROCESSES_PER_GPU=${ROBOUNIVERSE_PROCESSES_PER_GPU:-}
ROBOUNIVERSE_OPENS_PER_SERVER=${ROBOUNIVERSE_OPENS_PER_SERVER:-}
ROBOUNIVERSE_EPISODES_PER_PROCESS=${ROBOUNIVERSE_EPISODES_PER_PROCESS:-}
ROBOUNIVERSE_PROCESSES_PER_CASE=${ROBOUNIVERSE_PROCESSES_PER_CASE:-}
ROBOUNIVERSE_SESSION_CAP_MULTIPLIER=${ROBOUNIVERSE_SESSION_CAP_MULTIPLIER:-}
# >0 when RoboUniverse servers colocate on trainer/rollout GPUs (GPUs per node; unset/0: dedicated robouniverse nodes)
ROBOUNIVERSE_COLOCATED_GPUS=${ROBOUNIVERSE_COLOCATED_GPUS:-}
# rotating warm working-set window for RoboUniverse (keeps W active cases warm across groups for K uses each, so all
# N trajectories of a group run in parallel like LIBERO while amortizing cold Kit opens by ~K x); empty size derives
# max(1, total_procs / N - SIM_NNODES) to leave cold buffer headroom for zero-wait rotation
ROBOUNIVERSE_WARM_WINDOW_SIZE=${ROBOUNIVERSE_WARM_WINDOW_SIZE:-}
ROBOUNIVERSE_WARM_WINDOW_USES=${ROBOUNIVERSE_WARM_WINDOW_USES:-8}
ROBOUNIVERSE_WARM_WINDOW_MAX_FAILS=${ROBOUNIVERSE_WARM_WINDOW_MAX_FAILS:-2}
# the GPUs of a simulator machine, a server each; unset: those of a GPU machine (the model file's GPUS_PER_NODE)
SIM_GPUS_PER_NODE=${SIM_GPUS_PER_NODE:-}
# upper bounds: a run ends when you stop it
STEPS=${STEPS:-500}
EPOCHS=${EPOCHS:-100}
# 128 usable groups x 8 = 1024 trajectories per step. Use a power-of-two number of trainer machines: the data-parallel
# size (trainer GPUs / SP) then divides the batch, which verl v1 would otherwise pad to lcm(dp, 8 x BATCH)
BATCH=${BATCH:-128}
N=${N:-8}
# token budgets, both families' episodes; vLLM's max_model_len is their sum, at most the model's context
MAX_PROMPT=${MAX_PROMPT:-4096}
MAX_RESPONSE=${MAX_RESPONSE:-160000}
# sessions a replica keeps generating at this budget (both families run 8-way parallel per group)
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-32}
# add "wandb" or "swanlab" as needed
LOGGER=${LOGGER:-'["console","file","tensorboard"]'}
# ---- end user-adjustable ----

# the run's longest sequence
MAX_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE))
# the model on this GPU: its arguments, its sizes, its answer parser and its image tokens
# shellcheck source=../qwen3_8_27b.sh
source "$ROOT/examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh"

# ---- derived ----
if ! [[ $LENGTH_BONUS =~ ^([0-9]+(\.[0-9]*)?|\.[0-9]+)$ ]] ||
  ! awk -v bonus="$LENGTH_BONUS" 'BEGIN { exit !(bonus <= 0.5) }'; then
  echo "LENGTH_BONUS=$LENGTH_BONUS: a number from 0 to 0.5"
  exit 1
fi
if ! [[ $LENGTH_BONUS_FLOOR =~ ^[0-9]+$ ]]; then
  echo "LENGTH_BONUS_FLOOR=$LENGTH_BONUS_FLOOR: a non-negative integer"
  exit 1
fi
if ! [[ $REPETITION_PENALTY =~ ^([0-9]+(\.[0-9]*)?|\.[0-9]+)$ ]]; then
  echo "REPETITION_PENALTY=$REPETITION_PENALTY: a number, 0 or more"
  exit 1
fi
if ! [[ $NOOP_STOP =~ ^[0-9]+$ ]]; then
  echo "NOOP_STOP=$NOOP_STOP: a non-negative integer"
  exit 1
fi
case "$LOOP_STOP" in
  true | false) ;;
  *)
    echo "LOOP_STOP=$LOOP_STOP: true or false"
    exit 1
    ;;
esac
case "$FREEZE_VISION" in
  true | false) ;;
  *)
    echo "FREEZE_VISION=$FREEZE_VISION: true or false"
    exit 1
    ;;
esac
# the run's RoboUniverse servers, a GPU of a simulator machine each
ROBOUNIVERSE_SERVER_N=$((SIM_NNODES * ${SIM_GPUS_PER_NODE:-$GPUS_PER_NODE}))
if [ -z "$ROBOUNIVERSE_WARM_WINDOW_SIZE" ]; then
  _ru_total_procs=$((ROBOUNIVERSE_SERVER_N * ${ROBOUNIVERSE_PROCESSES_PER_GPU:-6}))
  ROBOUNIVERSE_WARM_WINDOW_SIZE=$((_ru_total_procs / N - SIM_NNODES))
  if [ "$ROBOUNIVERSE_WARM_WINDOW_SIZE" -lt 1 ]; then
    ROBOUNIVERSE_WARM_WINDOW_SIZE=1
  fi
fi
# each family listed once: unified cross-family TaskSampler (pool_families=true, task_weight_power=0.5) weights tasks
# directly by sqrt(task_rows) and adapts them by posterior P(mixed), with no hardcoded family ratio
EPISODES="$LIBERO_EPISODES,$ROBOUNIVERSE_EPISODES"
# both families' tools in one tool config, this recipe's own file
TOOL_CONFIG=$ROOT/examples/models/qwen3_8_27b_pear/train/libero_robouniverse_tool_config.yaml
# the smallest frame in the model's tokens: RoboUniverse's 480 x 360 (LIBERO's 512 x 512 is larger)
IMAGE_TOKENS=$(model_image_tokens 480 360)
# images in one prompt: only the token budget bounds the observations
LIMIT_IMAGES=$((MAX_MODEL_LEN / IMAGE_TOKENS))
VERL_SRC=$ROOT/3rdparty/verl/src
# the run directory, resolved: every machine's workers write there
RUN_DIR=$(readlink -m "$RUN")
PEAR_LOG_DIR=$RUN_DIR/sim
START_TIME=$(date -u +%Y%m%dT%H%M%SZ)

# ---- parameter arrays ----
DATA_ARGS=(
  # the episode files, turned into rows by pear/agent_loop/dataset.py
  "data.train_files=[$EPISODES]"
  "data.val_files=[$VAL_EPISODES]"
  # a validation's episodes in one batch: verl waits for every episode of a batch before it sends the next
  data.val_batch_size=null
  data.max_prompt_length="$MAX_PROMPT"
  data.max_response_length="$MAX_RESPONSE"
  data.train_batch_size="$BATCH"
)

ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.nnodes="$ROLLOUT_NNODES"
  actor_rollout_ref.rollout.n_gpus_per_node="$GPUS_PER_NODE"
  actor_rollout_ref.rollout.n="$N"
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  +actor_rollout_ref.rollout.limit_images="$LIMIT_IMAGES"
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG"
)

ACTOR_ARGS=(
  # the actor's update: the step's batch as one mini-batch
  actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH"
  actor_rollout_ref.actor.freeze_vision_tower="$FREEZE_VISION"
)

TRAINER_ARGS=(
  # the run directory: the config takes the workers' paths from it
  run_dir="$RUN_DIR"
  trainer.n_gpus_per_node="$GPUS_PER_NODE"
  trainer.nnodes="$TRAINER_NNODES"
  trainer.validation_data_dir="$RUN/val_dumps"
  trainer.test_freq="$TEST_FREQ"
  trainer.val_before_train="$VAL_BEFORE_TRAIN"
  trajectory_dump.group_fraction="$DUMP_FRACTION"
  length_bonus="$LENGTH_BONUS"
  length_bonus_floor="$LENGTH_BONUS_FLOOR"
  repetition_penalty="$REPETITION_PENALTY"
  loop_stop="$LOOP_STOP"
  noop_stop="$NOOP_STOP"
  episode_frames.save="$SAVE_FRAMES"
  task_sampling.enable=true
  task_sampling.pool_families=true
  task_sampling.task_weight_power=0.5
  task_sampling.epsilon=0.15
  "task_sampling.env_classes=[pear.envs.libero.env.StatefulLiberoEnv,pear.envs.robouniverse.env.RoboUniverseFrankaEnv]"
  "task_sampling.warm_windows=[{env_class: pear.envs.robouniverse.env.RoboUniverseFrankaEnv, size: $ROBOUNIVERSE_WARM_WINDOW_SIZE, uses: $ROBOUNIVERSE_WARM_WINDOW_USES, max_consec_fails: $ROBOUNIVERSE_WARM_WINDOW_MAX_FAILS, retire_on_all_pass: true}]"
  trainer.total_training_steps="$STEPS"
  trainer.total_epochs="$EPOCHS"
  trainer.logger="$LOGGER"
  trainer.experiment_name="$(basename "$RUN")"
  trainer.default_local_dir="$RUN/ckpt"
  # Hydra's record of a launch (composed config, overrides) goes to the run, not to the working directory
  hydra.run.dir="$RUN/hydra/$START_TIME"
  # sessions a replica keeps generating, refilled as groups finish; the router pins each to a replica
  run_sizes.sessions_per_replica="$SESSIONS_PER_REPLICA"
)

# what the Ray workers read, next to the variables of pear/configs/base.yaml
ENV_VAR=+ray_kwargs.ray_init.runtime_env.env_vars
# the modules verl imports in every process, the driver's included: they register PEAR's vLLM replica under
# rollout.name=vllm and the model's answer parser under rollout.multi_turn.format
EXTERNAL_MODULES=pear.rollout.server,$MODEL_MODULES
RAY_ARGS=(
  "$ENV_VAR.VERL_USE_EXTERNAL_MODULES='$EXTERNAL_MODULES'"
  # this tree's pear and verl; pear/utils/sitecustomize presizes each process's descriptor table
  "$ENV_VAR.PYTHONPATH='$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC'"
  "$ENV_VAR.VERL_FILE_LOGGER_PATH=$RUN/metrics_$START_TIME.jsonl"
  # LIBERO's servers, one per slot the rollout (or colocated) machines offer as libero (scripts/start_ray_node.sh),
  # each processes_per_server simulator processes in LIBERO's environment, rendering on the CPU
  "$ENV_VAR.LIBERO_CONFIG_PATH=$WORK_DIR/envs/libero/etc/libero"
  "$ENV_VAR.LIBERO_PYTHON=$WORK_DIR/envs/libero/bin/python"
  "$ENV_VAR.LIBERO_MESA_DIR=$WORK_DIR/envs/mesa"
  # RoboUniverse's servers (the tool config); quoted: strings to Hydra
  "$ENV_VAR.ROBOUNIVERSE_SERVER_N='$ROBOUNIVERSE_SERVER_N'"
)
# simulator sizing overrides read by the tool config from the workers' environment, when given
if [ -n "$ROBOUNIVERSE_PROCESSES_PER_GPU" ]; then
  RAY_ARGS+=("$ENV_VAR.ROBOUNIVERSE_PROCESSES_PER_GPU='$ROBOUNIVERSE_PROCESSES_PER_GPU'")
fi
if [ -n "$ROBOUNIVERSE_OPENS_PER_SERVER" ]; then
  RAY_ARGS+=("$ENV_VAR.ROBOUNIVERSE_OPENS_PER_SERVER='$ROBOUNIVERSE_OPENS_PER_SERVER'")
fi
if [ -n "$ROBOUNIVERSE_EPISODES_PER_PROCESS" ]; then
  RAY_ARGS+=("$ENV_VAR.ROBOUNIVERSE_EPISODES_PER_PROCESS='$ROBOUNIVERSE_EPISODES_PER_PROCESS'")
fi
if [ -n "$ROBOUNIVERSE_PROCESSES_PER_CASE" ]; then
  RAY_ARGS+=("$ENV_VAR.ROBOUNIVERSE_PROCESSES_PER_CASE='$ROBOUNIVERSE_PROCESSES_PER_CASE'")
fi
if [ -n "$ROBOUNIVERSE_SESSION_CAP_MULTIPLIER" ]; then
  export ROBOUNIVERSE_SESSION_CAP_MULTIPLIER
  RAY_ARGS+=("$ENV_VAR.ROBOUNIVERSE_SESSION_CAP_MULTIPLIER='$ROBOUNIVERSE_SESSION_CAP_MULTIPLIER'")
fi
if [ -n "$ROBOUNIVERSE_COLOCATED_GPUS" ]; then
  RAY_ARGS+=("$ENV_VAR.ROBOUNIVERSE_COLOCATED_GPUS='$ROBOUNIVERSE_COLOCATED_GPUS'")
fi

# ---- launch ----
mkdir -p "$RUN"
# the environment of a GPU machine's processes for the one this recipe starts on the head, which imports vLLM and
# Triton: they compile into the machine's caches, as in a Ray worker
# shellcheck source=../../../../scripts/gpu_process_variables.sh
source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export PEAR_LOG_DIR
export WANDB_DIR=$RUN
export VERL_USE_EXTERNAL_MODULES=$EXTERNAL_MODULES
export PYTHONPATH=$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC${PYTHONPATH:+:$PYTHONPATH}
# verl: the launch goes on only with the checkout scripts/install.sh verl built, the upstream commit of
# 3rdparty/verl/UPSTREAM with 3rdparty/verl/patches
bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check | tee -a "$RUN/train.log"
# next to the driver, the progress panel's non-interactive mode: a line per refresh into RUN/progress.log, the numbers
# in RUN/progress.json
python -m pear.monitor.progress_panel \
  --target $((BATCH * N)) \
  --group "$N" \
  --run "$RUN" \
  --json \
  >> "$RUN/progress.log" 2>&1 &
PROGRESS_PID=$!
# it may have ended already
trap 'kill "$PROGRESS_PID" 2> /dev/null || true' EXIT
# appended: a resumed run keeps one log
python -m pear.trainer.main \
  "${DATA_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  "${MODEL_ROLLOUT_ARGS[@]}" \
  "${MODEL_TRAINING_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${ACTOR_ARGS[@]}" \
  "${TRAINER_ARGS[@]}" \
  "${RAY_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$RUN/train.log"
