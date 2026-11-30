#!/usr/bin/env bash
# Starts Ray on this machine for a PEAR run and stays in the foreground until Ray stops. Run it once on every machine,
# the head first, with whatever the cluster offers (ssh, a pod's command, a batch scheduler's step).
#   export WORK_DIR=<the directory scripts/install.sh built>
#   bash scripts/start_ray_node.sh trainer                   # the first machine: a trainer machine and the Ray head
#   bash scripts/start_ray_node.sh trainer <head ip>:6379    # the other trainer machines
#   bash scripts/start_ray_node.sh rollout <head ip>:6379    # the vLLM replicas and LIBERO's simulators
#   bash scripts/start_ray_node.sh trainer_rollout           # one machine as both: half its GPUs each (GPU=b200)
#   bash scripts/start_ray_node.sh colocated                 # one machine as both: every GPU (GPU=b200_colocated)
#   bash scripts/start_ray_node.sh robodojo <head ip>:6379   # a RoboDojo simulator machine
#   bash scripts/start_ray_node.sh robolab <head ip>:6379    # a RoboLab simulator machine
#   bash scripts/start_ray_node.sh galaxea_dojo <head ip>:6379    # a galaxea_dojo simulator machine
#   bash scripts/start_ray_node.sh robouniverse <head ip>:6379    # a RoboUniverse-10K simulator machine
# Start it from a clean shell: a Conda base's compiler variables and library paths would reach the simulators. On a
# shared network turn on Ray's token authentication, on every machine and for the recipe:
#   export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH=<a file only you can read>
set -euo pipefail

# resolved: the container of a RoboDojo machine mounts the repository at its resolved path
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
ROLE=${1:?trainer | rollout | trainer_rollout | colocated | robodojo | robolab | galaxea_dojo | robouniverse}
HEAD_ADDRESS=${2:-} # none: this machine is the head
cd "$ROOT"

# ---- user-adjustable ----
WORK_DIR=${WORK_DIR:?the directory scripts/install.sh built}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
# the machine's own disk: not a shared file system, and not a /tmp held in memory
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}
PORT=${PORT:-6379}        # of the head
NUM_CPUS=${NUM_CPUS:-120} # the CPU slots a trainer or rollout machine offers
# a rollout machine's LIBERO servers, one CPU slot each: a run starts one per slot of its cluster; enough that the
# machine's sessions seldom queue for a simulator, speculative decoding's shorter generation included
LIBERO_SERVERS_PER_NODE=${LIBERO_SERVERS_PER_NODE:-32}
# shared memory next to the replicas' LMCache tiers and TransferQueue's storage units, so not Ray's default (up to
# 30% of RAM)
OBJECT_STORE_GB=${OBJECT_STORE_GB:-64}
# ---- end user-adjustable ----

# owner-only (mode 700) when this script makes it; one that exists keeps its mode
# shellcheck disable=SC2174  # the mode is for the directory named, not for the parents -p makes
mkdir -p -m 700 "$LOCAL_DIR"
export RAY_TMPDIR=${RAY_TMPDIR:-$LOCAL_DIR/ray}
GPU_N=$(nvidia-smi -L | wc -l)
RAY=$VERL_ENV/bin/ray
# Ray's processes import from it: the sitecustomize.py that presizes the descriptor table, which the raylet and
# gcs_server inherit
RAY_PYTHONPATH=$ROOT/pear/utils/sitecustomize
PORT_ARGS=()
# a simulator machine's object store: the sessions' results in flight, one per App at most
SIM_OBJECT_STORE_GB=8
# Ray's workers, below the ephemeral range and Ray's own fixed ports (GCS 6379, dashboard 8265, client 10001)
MIN_WORKER_PORT=3000
MAX_WORKER_PORT=5999

# A trainer or rollout machine: the GPU processes' variables, the role as a Ray resource, the workers' ports.
configure_gpu_machine() {
  local first_ephemeral_port
  # shellcheck source=gpu_process_variables.sh
  source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
  # the role, by which verl places the trainer's and the replicas' pools
  RESOURCES="{\"$ROLE\": $GPU_N}"
  if [ "$ROLE" = rollout ]; then
    RESOURCES="{\"rollout\": $GPU_N, \"libero\": $LIBERO_SERVERS_PER_NODE}"
  fi
  # one machine as a trainer machine and a rollout machine of half its GPUs each: the labels only steer the pools,
  # Ray's GPU count keeps them apart
  if [ "$ROLE" = trainer_rollout ]; then
    RESOURCES="{\"trainer\": $((GPU_N / 2)), \"rollout\": $((GPU_N / 2)), \"libero\": $LIBERO_SERVERS_PER_NODE}"
  fi
  # one machine whose every GPU trains and generates (trainer_mode colocate_async): the replicas are the actor's, so
  # the label rollout only places TransferQueue's storage units (a recipe's TQ_NODE_RESOURCE). When
  # ROBOUNIVERSE_COLOCATED=true, also expose per-GPU robouniverse_gpu<0..N-1> slots (num_gpus=0 on the sim servers) so
  # RoboUniverse Kit processes can share the colocated GPUs without fighting trainer/rollout Ray GPU slots.
  if [ "$ROLE" = colocated ]; then
    if [ "${ROBOUNIVERSE_COLOCATED:-false}" = true ]; then
      local gpu_slots="" g path
      ROBOUNIVERSE_ROOT=$(readlink -f "${ROBOUNIVERSE_ROOT:?the RoboUniverse data root}")
      export ROBOUNIVERSE_ROOT
      export ROBOUNIVERSE_PYTHON=${ROBOUNIVERSE_PYTHON:?the Python of the robouni environment}
      export ROBOUNIVERSE_LOCAL_DIR=${ROBOUNIVERSE_LOCAL_DIR:-/dev/shm/${USER:-$(id -un)}/pear/robouniverse_sim}
      for path in "$ROBOUNIVERSE_PYTHON" "$ROBOUNIVERSE_ROOT/dataset/catalog.csv" "$ROBOUNIVERSE_ROOT/asset_cache" \
        "$ROBOUNIVERSE_ROOT/b1/notes_v3" "$ROBOUNIVERSE_ROOT/tools/kit_seed/cache"; do
        if [ ! -e "$path" ]; then
          echo "$path is missing"
          exit 1
        fi
      done
      mkdir -p "$ROBOUNIVERSE_LOCAL_DIR"
      for ((g = 0; g < GPU_N; g++)); do
        gpu_slots+=", \"robouniverse_gpu$g\": 1"
      done
      RESOURCES="{\"trainer\": $GPU_N, \"rollout\": $GPU_N, \"libero\": $LIBERO_SERVERS_PER_NODE, \"robouniverse\": $GPU_N$gpu_slots}"
    else
      RESOURCES="{\"trainer\": $GPU_N, \"rollout\": $GPU_N, \"libero\": $LIBERO_SERVERS_PER_NODE}"
    fi
  fi
  # Ray's workers bind ports 10002-19999 by default, which the ephemeral range can cover: a port picked with bind(0),
  # as verl's TCPStore master port, could then go to a worker that starts before the store binds it.
  read -r first_ephemeral_port _ < /proc/sys/net/ipv4/ip_local_port_range
  if [ "$first_ephemeral_port" -le "$MAX_WORKER_PORT" ]; then
    echo "ephemeral ports from $first_ephemeral_port overlap the Ray worker ports"
    exit 1
  fi
  PORT_ARGS=(--min-worker-port="$MIN_WORKER_PORT" --max-worker-port="$MAX_WORKER_PORT")
}

# A RoboDojo simulator machine, inside the Isaac container: the Apps run the image's
# Python, the machine's Ray the environment install.sh built for it, at its resolved path, which the container mounts.
configure_robodojo_machine() {
  : "${HEAD_ADDRESS:?the address of the head}"
  SIM_RUNTIME_DIR=$(readlink -f "${SIM_RUNTIME_DIR:-$WORK_DIR/robodojo_runtime}")
  RAY=$(readlink -f "$WORK_DIR/envs/robodojo/bin")/ray
  ROBODOJO_ROOT=$(readlink -f "${ROBODOJO_ROOT:-$SIM_RUNTIME_DIR/RoboDojo}")
  export ROBODOJO_ROOT
  export ROBODOJO_KIT_EXTS_DIR=$SIM_RUNTIME_DIR/kit_exts
  export ROBODOJO_LOCAL_DIR=${ROBODOJO_LOCAL_DIR:-$LOCAL_DIR/robodojo_sim}
  if [ ! -d "$ROBODOJO_KIT_EXTS_DIR" ]; then
    echo "$ROBODOJO_KIT_EXTS_DIR is missing"
    exit 1
  fi
  mkdir -p "$ROBODOJO_LOCAL_DIR"
  if [ -n "${NVIDIA_GRAPHICS_DIR:-}" ]; then
    install_graphics_libraries
  fi
  # only RoboDojo's servers ask for it (RoboDojoEnv.SERVER_RESOURCES)
  RESOURCES="{\"robodojo\": $GPU_N}"
  offer_simulator_resources
}

# A driver without its graphics libraries: those of its version (scripts/install.sh robodojo), mounted at
# NVIDIA_GRAPHICS_DIR, go into the writable container. The container runtime mounts the compute libraries, some of
# them read-only (libnvidia-gpucomp): only the missing files are copied.
install_graphics_libraries() {
  local library_dir path
  library_dir=/usr/lib/$(uname -m)-linux-gnu
  for path in "$NVIDIA_GRAPHICS_DIR"/lib*; do
    if [ ! -e "$library_dir/${path##*/}" ]; then
      cp "$path" "$library_dir/"
    fi
  done
  mkdir -p /etc/vulkan/icd.d /usr/share/nvidia
  cp "$NVIDIA_GRAPHICS_DIR/nvidia_icd.json" /etc/vulkan/icd.d/
  cp "$NVIDIA_GRAPHICS_DIR/nvoptix.bin" /usr/share/nvidia/
  ldconfig
}

# A RoboLab simulator machine, without a container: the Apps run Isaac Sim's pip packages in RoboLab's uv
# environment, the machine's Ray is the training's.
configure_robolab_machine() {
  local path
  : "${HEAD_ADDRESS:?the address of the head}"
  SIM_RUNTIME_DIR=$(readlink -f "${SIM_RUNTIME_DIR:-$WORK_DIR/robolab_runtime}")
  export ROBOLAB_PYTHON=${ROBOLAB_PYTHON:-$WORK_DIR/envs/robolab/bin/python}
  export ROBOLAB_LOCAL_DIR=${ROBOLAB_LOCAL_DIR:-$LOCAL_DIR/robolab_sim}
  # omni.client reads omniverse.toml (the local copy's aliases) in the directory OMNI_CONFIG_PATH names
  export ROBOLAB_OMNI_CONFIG_PATH=$SIM_RUNTIME_DIR/omni_config
  export ROBOLAB_HOST_LIB_DIR=$SIM_RUNTIME_DIR/host/lib
  for path in "$ROBOLAB_PYTHON" "$ROBOLAB_OMNI_CONFIG_PATH/omniverse.toml" "$ROBOLAB_HOST_LIB_DIR"; do
    if [ ! -e "$path" ]; then
      echo "$path is missing"
      exit 1
    fi
  done
  mkdir -p "$ROBOLAB_LOCAL_DIR"
  RAY_PYTHONPATH=$RAY_PYTHONPATH:$ROOT
  # only RoboLab's servers ask for it (RoboLabEnv.SERVER_RESOURCES)
  RESOURCES="{\"robolab\": $GPU_N}"
  offer_simulator_resources
}

# A galaxea_dojo simulator machine, without a container: its processes run galaxea_dojo's checkout
# (GALAXEA_DOJO_ROOT, its assets linked) in the Python of its Isaac Lab and Newton (GALAXEA_DOJO_PYTHON), the machine's
# Ray is the training's.
configure_galaxea_dojo_machine() {
  local path
  : "${HEAD_ADDRESS:?the address of the head}"
  GALAXEA_DOJO_ROOT=$(readlink -f "${GALAXEA_DOJO_ROOT:?the galaxea_dojo checkout, its assets linked}")
  export GALAXEA_DOJO_ROOT
  export GALAXEA_DOJO_PYTHON=${GALAXEA_DOJO_PYTHON:?the Python of the galaxea_dojo environment}
  export GALAXEA_DOJO_LOCAL_DIR=${GALAXEA_DOJO_LOCAL_DIR:-$LOCAL_DIR/galaxea_dojo_sim}
  for path in "$GALAXEA_DOJO_PYTHON" "$GALAXEA_DOJO_ROOT/galaxea_dojo/registry.py"; do
    if [ ! -e "$path" ]; then
      echo "$path is missing"
      exit 1
    fi
  done
  mkdir -p "$GALAXEA_DOJO_LOCAL_DIR"
  RAY_PYTHONPATH=$RAY_PYTHONPATH:$ROOT
  # only galaxea_dojo's servers ask for it (GalaxeaDojoEnv.SERVER_RESOURCES)
  RESOURCES="{\"galaxea_dojo\": $GPU_N}"
  offer_simulator_resources
}

# A RoboUniverse-10K simulator machine, without a container: its processes run each task's own Isaac Sim 5.1 backend
# in the Python of the robouni environment (ROBOUNIVERSE_PYTHON), the tasks materialized from the data root
# (ROBOUNIVERSE_ROOT: dataset/, asset_cache/, b1/notes_v3/, tools/kit_seed/) into the machine's shared memory, where Kit's
# portable roots must be; the machine's Ray is the training's.
configure_robouniverse_machine() {
  local path
  : "${HEAD_ADDRESS:?the address of the head}"
  ROBOUNIVERSE_ROOT=$(readlink -f "${ROBOUNIVERSE_ROOT:?the RoboUniverse data root}")
  export ROBOUNIVERSE_ROOT
  export ROBOUNIVERSE_PYTHON=${ROBOUNIVERSE_PYTHON:?the Python of the robouni environment}
  export ROBOUNIVERSE_LOCAL_DIR=${ROBOUNIVERSE_LOCAL_DIR:-/dev/shm/${USER:-$(id -un)}/pear/robouniverse_sim}
  for path in "$ROBOUNIVERSE_PYTHON" "$ROBOUNIVERSE_ROOT/dataset/catalog.csv" "$ROBOUNIVERSE_ROOT/asset_cache" \
    "$ROBOUNIVERSE_ROOT/b1/notes_v3" "$ROBOUNIVERSE_ROOT/tools/kit_seed/cache"; do
    if [ ! -e "$path" ]; then
      echo "$path is missing"
      exit 1
    fi
  done
  mkdir -p "$ROBOUNIVERSE_LOCAL_DIR"
  RAY_PYTHONPATH=$RAY_PYTHONPATH:$ROOT
  # only RoboUniverse's servers ask for it (RoboUniverseFrankaEnv.SERVER_RESOURCES)
  RESOURCES="{\"robouniverse\": $GPU_N}"
  offer_simulator_resources
}

# What a simulator machine offers: no CPU slots, so that the training's processes go to the training's own machines,
# and the object store of a simulator machine.
offer_simulator_resources() {
  NUM_CPUS=0
  OBJECT_STORE_GB=$SIM_OBJECT_STORE_GB
}

# A limit on a machine's threads may apply: without these, numpy's OpenBLAS alone starts one thread per core in each
# of the machine's processes. The Apps set their own values.
configure_simulator_processes() {
  export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
}

case "$ROLE" in
  trainer | rollout | trainer_rollout | colocated)
    configure_gpu_machine
    ;;
  robodojo)
    configure_robodojo_machine
    configure_simulator_processes
    ;;
  robolab)
    configure_robolab_machine
    configure_simulator_processes
    ;;
  galaxea_dojo)
    configure_galaxea_dojo_machine
    configure_simulator_processes
    ;;
  robouniverse)
    configure_robouniverse_machine
    configure_simulator_processes
    ;;
  *)
    echo "unknown role $ROLE (trainer | rollout | trainer_rollout | colocated | robodojo | robolab | galaxea_dojo |" \
      "robouniverse)"
    exit 1
    ;;
esac

# No dashboard and no Ray Client on the head: `ray start --head` waits at most 30 s for the raylet, which starts only
# after the dashboard's subprocess modules import; from a cold page cache on a shared file system that takes longer.
CONNECT_ARGS=(--head --port="$PORT" --include-dashboard=false)
if [ -n "$HEAD_ADDRESS" ]; then
  CONNECT_ARGS=(--address="$HEAD_ADDRESS")
fi
mkdir -p "$RAY_TMPDIR"
PYTHONPATH=$RAY_PYTHONPATH exec "$RAY" start --block --disable-usage-stats \
  --num-cpus="$NUM_CPUS" \
  --num-gpus="$GPU_N" \
  --resources="$RESOURCES" \
  --temp-dir="$RAY_TMPDIR" \
  --object-store-memory=$((OBJECT_STORE_GB << 30)) \
  "${PORT_ARGS[@]}" \
  "${CONNECT_ARGS[@]}"
