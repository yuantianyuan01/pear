#!/usr/bin/env bash
# Stage 1 of Qwen3.8-27B's training, from the base model: GRPO on LIBERO's goal, spatial and object suites
# (libero_gso_all, 1500 episodes) at a 160k response budget with token-mean, 128 groups x 8 per step: the actor on the
# trainer machines, standalone vLLM replicas (verl's separate_async with hybrid_engine=False) and the simulators on
# the rollout machines. Run it on the Ray head of a cluster started with scripts/start_ray_node.sh
# (examples/README.md). Extra arguments are Hydra overrides; an existing RUN resumes from RUN/ckpt:
#   WORK_DIR=<work dir> GPU=<gb300 | h100 | b200 | b200_colocated> TRAINER_NNODES=<trainer machines> \
#     ROLLOUT_NNODES=<rollout machines> RUN=<run dir> bash examples/models/qwen3_8_27b_pear/train/run_stage1.sh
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
MODEL=${MODEL:-$WORK_DIR/models/Qwen3.8-27B}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
# the head's own disk: the LOCAL_DIR scripts/start_ray_node.sh got there, with the caches of what is compiled
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}
# the episode files of EPISODES and VAL_EPISODES are of env classes the tools of TOOL_CONFIG play, or the launch
# refuses them (even without a validation): change them together. By default LiberoEnv's; StatefulLiberoEnv's, of
# pear/envs/libero/configs:
# TOOL_CONFIG=tool_config_stateful.yaml, EPISODES=libero_gso_train_stateful.json (trials 0-44) or
# libero_gso_all_stateful.json, VAL_EPISODES=libero_gso_heldout_stateful.json (trials 45-49)
TOOL_CONFIG=${TOOL_CONFIG:-$ROOT/pear/envs/libero/configs/tool_config.yaml}
# the episodes: files of pear/envs/libero/configs or your own, comma-separated
EPISODES=${EPISODES:-$ROOT/pear/envs/libero/configs/libero_gso_all.json}
# the validation's episodes, comma-separated too: by default libero_goal's trials 40-49
VAL_EPISODES=${VAL_EPISODES:-$ROOT/pear/envs/libero/configs/libero_goal_val.json}
# a validation every TEST_FREQ steps and at the last one (-1: none), one more before the first step with
# VAL_BEFORE_TRAIN=true; its success rates go to the metrics as val-success/<suite>/rate and val-success/all/rate
TEST_FREQ=${TEST_FREQ:--1}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-false}
# the share of the prompt groups whose episodes are written whole, a JSON line each, to RUN/trajectories; above 0 every
# validation episode is written too (0: none)
DUMP_FRACTION=${DUMP_FRACTION:-0}
# λ of the length bonus of a group's successful episodes: their rewards spread over [1 - λ/2, 1 + λ/2], the shortest
# (generated tokens: thinking and answers) highest, in a group of two successes or more of different lengths; failures
# stay 0, and the DAPO filter and every success metric still go by success (pear/configs/training.yaml, length_bonus).
# Applied per step: rollout/length_bonus/{mean,min,max,groups}. A number from 0 (off) to 0.5
LENGTH_BONUS=${LENGTH_BONUS:-0}
# a of the repetition penalty: an episode with a looping turn fails for GRPO and the DAPO filter (its reward 0, its
# success the env's for every success metric), the 128 tokens around its first loop's onset get the advantage -a and
# every token after them leaves the loss; a looping episode of a group the DAPO filter evicts trains on that window
# alone (pear/configs/training.yaml, repetition_penalty). Counted per step: rollout/repetition/*,
# training/repetition/*. A number, 0: off
REPETITION_PENALTY=${REPETITION_PENALTY:-0}
# every episode's camera frames as the model saw them turn by turn, training's and validation's, one file per episode
# in RUN/frames/<UTC hour>/<episode uid>.zip (JPEG q90: ~1.7 MiB per LIBERO episode, ~3 GB per step); false: none
SAVE_FRAMES=${SAVE_FRAMES:-true}
# true: the vision tower (model.visual: its patch embedding, blocks and merger) keeps its weights: no gradient, no
# optimizer state, no update (actor.freeze_vision_tower). A frozen run resumes from a checkpoint of an unfrozen one, the
# tower's optimizer state left out, and from its own; a frozen run's checkpoint resumes only frozen
FREEZE_VISION=${FREEZE_VISION:-false}
# upper bounds: a run ends when you stop it
STEPS=${STEPS:-1000}
EPOCHS=${EPOCHS:-100}
# 128 usable groups x 8 = 1024 trajectories per step. Use a power-of-two number of trainer machines: the data-parallel
# size (trainer GPUs / SP) then divides the batch, which verl v1 would otherwise pad to lcm(dp, 8 x BATCH)
BATCH=${BATCH:-128}
N=${N:-8}
# token budgets; vLLM's max_model_len is their sum, at most the model's context
MAX_PROMPT=${MAX_PROMPT:-4096}
MAX_RESPONSE=${MAX_RESPONSE:-160000}
# sessions a replica keeps generating at this budget
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-64}
# speculative decoding in the vLLM replicas: the tokens the model's MTP layer, frozen, proposes per step, 0 for none
SPECULATIVE_TOKENS=${SPECULATIVE_TOKENS:-3}
# the directory of the MTP layer's weights, empty for the base model's (README.md)
DRAFT_MODEL=${DRAFT_MODEL:-}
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
# one 512 x 512 LIBERO frame in the model's tokens
IMAGE_TOKENS=$(model_image_tokens 512 512)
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
  # decoding slots, the agent loop's processes and the run's session cap follow from it (run_sizes of base.yaml)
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
  # LIBERO's servers (pear/envs/libero/configs/tool_config.yaml), one per slot the rollout machines offer as libero
  # (scripts/start_ray_node.sh), each a simulator process in LIBERO's environment, rendering on the CPU
  "$ENV_VAR.LIBERO_CONFIG_PATH=$WORK_DIR/envs/libero/etc/libero"
  "$ENV_VAR.LIBERO_PYTHON=$WORK_DIR/envs/libero/bin/python"
  "$ENV_VAR.LIBERO_MESA_DIR=$WORK_DIR/envs/mesa"
)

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
