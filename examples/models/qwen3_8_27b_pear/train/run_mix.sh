#!/usr/bin/env bash
# LIBERO and galaxea_dojo's Franka in one GRPO run of Qwen3.8-27B, from a model directory written from a checkpoint of
# stage 1 (scripts/export_checkpoint.sh): LIBERO's goal, spatial and object suites with their episodes kept live
# (libero_gso_all_stateful, 1500 episodes) and galaxea_dojo's Franka pool as one dataset, the pool listed so that the
# dataloader draws about as many rows of each family, at a 160k response budget with token-mean, 128 groups x 8 per
# step: the actor and the replicas on the trainer and rollout machines (or colocated on the same ones,
# GPU=b200_colocated) with LIBERO's simulators, galaxea_dojo's on machines of their own, whose processes cap its
# sessions in flight. Run it on the Ray head of a cluster started with scripts/start_ray_node.sh, the simulator
# machines as galaxea_dojo (examples/README.md). Extra arguments are Hydra overrides; an existing RUN resumes from
# RUN/ckpt:
#   WORK_DIR=<work dir> GPU=<gb300 | h100 | b200 | b200_colocated> TRAINER_NNODES=<trainer machines> \
#     ROLLOUT_NNODES=<rollout machines> SIM_NNODES=<galaxea_dojo machines> MODEL=<stage 1's model directory> \
#     RUN=<run dir> bash examples/models/qwen3_8_27b_pear/train/run_mix.sh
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
SIM_NNODES=${SIM_NNODES:?the galaxea_dojo simulator machines}
MODEL=${MODEL:?the model directory written from a checkpoint of stage 1}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
# the head's own disk: the LOCAL_DIR scripts/start_ray_node.sh got there, with the caches of what is compiled
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}
# the two families' episode files, one each: StatefulLiberoEnv's and GalaxeaDojoFrankaEnv's
LIBERO_EPISODES=${LIBERO_EPISODES:-$ROOT/pear/envs/libero/configs/libero_gso_all_stateful.json}
GALAXEA_EPISODES=${GALAXEA_EPISODES:-$ROOT/pear/envs/galaxea_dojo/configs/franka_all.json}
# the validation's episodes, comma-separated, of the same two env classes: by default LIBERO's trials 45-49 (also in
# libero_gso_all_stateful); add galaxea_dojo's held-out seeds with a file of them
VAL_EPISODES=${VAL_EPISODES:-$ROOT/pear/envs/libero/configs/libero_gso_heldout_stateful.json}
# a validation every TEST_FREQ steps and at the last one (-1: none), one more before the first step with
# VAL_BEFORE_TRAIN=true; its success rates go to the metrics as val-success/<task>/rate and val-success/all/rate
TEST_FREQ=${TEST_FREQ:--1}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-false}
# the share of the prompt groups whose episodes are written whole, a JSON line each, to RUN/trajectories; above 0 every
# validation episode is written too (0: none)
DUMP_FRACTION=${DUMP_FRACTION:-0.1}
# λ of the length bonus of a group's successful episodes (run_stage1.sh): a number from 0 (off) to 0.5
LENGTH_BONUS=${LENGTH_BONUS:-0.2}
# a of the repetition penalty of looping turns (run_stage1.sh): a number, 0: off
REPETITION_PENALTY=${REPETITION_PENALTY:-0}
# every episode's camera frames as the model saw them turn by turn, one file per episode in
# RUN/frames/<UTC hour>/<episode uid>.zip; false: none
SAVE_FRAMES=${SAVE_FRAMES:-true}
# true: the vision tower keeps its weights (actor.freeze_vision_tower), as in stage 1's checkpoints since its step 50
FREEZE_VISION=${FREEZE_VISION:-true}
# the simulator processes of a galaxea_dojo server, an episode each; unset: the tool config's own number
GALAXEA_DOJO_PROCESSES_PER_GPU=${GALAXEA_DOJO_PROCESSES_PER_GPU:-}
# the GPUs of a simulator machine, a server each; unset: those of a GPU machine (the model file's GPUS_PER_NODE)
SIM_GPUS_PER_NODE=${SIM_GPUS_PER_NODE:-}
# galaxea_dojo's renderer: warp (Newton's Warp raytracer, no RTX GPU needed) or rtx
GALAXEA_DOJO_RENDERER=${GALAXEA_DOJO_RENDERER:-warp}
# upper bounds: a run ends when you stop it
STEPS=${STEPS:-1000}
EPOCHS=${EPOCHS:-100}
# 128 usable groups x 8 = 1024 trajectories per step. Use a power-of-two number of trainer machines: the data-parallel
# size (trainer GPUs / SP) then divides the batch, which verl v1 would otherwise pad to lcm(dp, 8 x BATCH)
BATCH=${BATCH:-128}
N=${N:-8}
# token budgets, both families' episodes; vLLM's max_model_len is their sum, at most the model's context
MAX_PROMPT=${MAX_PROMPT:-4096}
MAX_RESPONSE=${MAX_RESPONSE:-160000}
# sessions a replica keeps generating at this budget
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-64}
# add "wandb" for Weights & Biases (WANDB_API_KEY in the machines' environment)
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
if ! [[ $REPETITION_PENALTY =~ ^([0-9]+(\.[0-9]*)?|\.[0-9]+)$ ]]; then
  echo "REPETITION_PENALTY=$REPETITION_PENALTY: a number, 0 or more"
  exit 1
fi
case "$FREEZE_VISION" in
  true | false) ;;
  *)
    echo "FREEZE_VISION=$FREEZE_VISION: true or false"
    exit 1
    ;;
esac
# the run's galaxea_dojo servers, a GPU of a simulator machine each, whose processes, an episode each, cap its sessions
# in flight
GALAXEA_DOJO_SERVER_N=$((SIM_NNODES * ${SIM_GPUS_PER_NODE:-$GPUS_PER_NODE}))
# the rows of an episode file, as pear/agent_loop/dataset.py makes them: every combination of each product's values,
# "a-b,c" ranges expanded. galaxea_dojo's file is listed round(LIBERO's rows / its rows) times (a file listed k times
# weighs k), so the dataloader draws about as many rows of each family
MIX_ROWS=$("$VERL_ENV/bin/python" -c '
import json, math, sys


def values(value):
    if isinstance(value, list):
        return len(value)
    bounds = [part.split("-") for part in value.split(",") if part.strip()]
    return sum(int(bound[-1]) - int(bound[0]) + 1 for bound in bounds)


def rows(path):
    env = json.load(open(path))["env"]
    return sum(math.prod(map(values, product.values())) for product in (env if isinstance(env, list) else [env]))


libero, galaxea = rows(sys.argv[1]), rows(sys.argv[2])
print(max(1, round(libero / galaxea)), libero, galaxea)
' "$LIBERO_EPISODES" "$GALAXEA_EPISODES")
read -r GALAXEA_REPEAT_N LIBERO_ROW_N GALAXEA_ROW_N <<< "$MIX_ROWS"
echo "the mix: LIBERO's $LIBERO_ROW_N rows, galaxea_dojo's $GALAXEA_ROW_N x $GALAXEA_REPEAT_N"
EPISODES=$LIBERO_EPISODES
for _ in $(seq "$GALAXEA_REPEAT_N"); do
  EPISODES+=",$GALAXEA_EPISODES"
done
# both families' tools in one tool config, this recipe's own file
TOOL_CONFIG=$ROOT/examples/models/qwen3_8_27b_pear/train/libero_galaxea_dojo_tool_config.yaml
# the smallest frame in the model's tokens: the Franka's 640 x 360 (LIBERO's 512 x 512 is larger)
IMAGE_TOKENS=$(model_image_tokens 640 360)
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
  repetition_penalty="$REPETITION_PENALTY"
  episode_frames.save="$SAVE_FRAMES"
  trainer.total_training_steps="$STEPS"
  trainer.total_epochs="$EPOCHS"
  trainer.logger="$LOGGER"
  trainer.experiment_name="$(basename "$RUN")"
  trainer.default_local_dir="$RUN/ckpt"
  # Hydra's record of a launch (composed config, overrides) goes to the run, not to the working directory
  hydra.run.dir="$RUN/hydra/$START_TIME"
  # sessions a replica keeps generating, refilled as groups finish; the router pins each to a replica. The replicas'
  # decoding slots, the agent loop's processes and the run's session cap follow from it (run_sizes of base.yaml);
  # within the cap galaxea_dojo's sessions stay under its servers' processes: the refill skips a row whose family is at
  # its cap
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
  # galaxea_dojo's servers (the tool config) and its renderer; quoted: strings to Hydra
  "$ENV_VAR.GALAXEA_DOJO_FRANKA_SERVER_N='$GALAXEA_DOJO_SERVER_N'"
  "$ENV_VAR.GALAXEA_DOJO_RENDERER='$GALAXEA_DOJO_RENDERER'"
)
# the tool config reads the processes of a server from the workers' environment, when given
if [ -n "$GALAXEA_DOJO_PROCESSES_PER_GPU" ]; then
  RAY_ARGS+=("$ENV_VAR.GALAXEA_DOJO_PROCESSES_PER_GPU='$GALAXEA_DOJO_PROCESSES_PER_GPU'")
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
