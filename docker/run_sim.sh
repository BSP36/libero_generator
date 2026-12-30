#!/usr/bin/env bash
# Run a command in the simulation image (docker/Dockerfile, tag libero-generator-sim):
#   docker/run_sim.sh python scripts/make_demos.py --example examples/microwave_mug_to_plate --camera 256 \
#       --out /work/demos/microwave_mug_to_plate
# Mounts: the workspace ($LG_WORKSPACE, default <checkout>/workspace) -> /work, this checkout -> /work/libero_generator (the
# working directory). PYTHONPATH carries src/, vendor/ and scripts/. Non-interactive (no -it).
# SIM_IMAGE overrides the image tag; SIM_GPUS is the value of docker's --gpus (default "all", empty = no GPU);
# SIM_DOCKER_ARGS adds docker run arguments, split on spaces.
# The LG_* environment variables that are passed through, and the data locations given as host paths: docs/configuration.md.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="${LG_WORKSPACE:-$HERE/workspace}"
IMG="${SIM_IMAGE:-libero-generator-sim}"

if [ $# -eq 0 ]; then
  echo "usage: docker/run_sim.sh <command> [arguments...]   e.g. docker/run_sim.sh python scripts/make_demos.py --example examples/pudding_to_cabinet_top --camera 256 --out /work/demos/pudding_to_cabinet_top" >&2
  exit 2
fi
if ! command -v docker >/dev/null 2>&1; then
  echo "run_sim.sh: Error: docker is not installed or not on PATH" >&2
  exit 2
fi
if ! ERR="$(docker image inspect "$IMG" 2>&1 >/dev/null)"; then
  shopt -s nocasematch
  if [[ "$ERR" == *"no such image"* || "$ERR" == *"no such object"* ]]; then
    echo "run_sim.sh: Error: the image '$IMG' does not exist on this machine: build the image first (README, Quick start)" >&2
  else
    echo "run_sim.sh: Error: docker cannot be used: $ERR" >&2
  fi
  exit 2
fi

case "$WS$HERE" in
  *:*) echo "run_sim.sh: the workspace '$WS' or the checkout '$HERE' contains ':', which docker cannot mount" >&2; exit 2 ;;
esac
mkdir -p "$WS/home" "$WS/runs" "$WS/logs" "$WS/inits" "$WS/libero_generator"   # after the checks: a refused call leaves nothing
WS="$(cd "$WS" && pwd)"                                  # absolute: a relative -v source would name a docker volume

# The integer settings (docs/configuration.md): refuse a bad value here, with the variable's name, instead of inside the container.
check_int() {                                            # check_int <variable> <min> <max> <what> <default>
  local var=$1 lo=$2 hi=$3 val
  [ -n "${!var+set}" ] || return 0
  val="${!var}"
  if ! [[ "$val" =~ ^[0-9]{1,10}$ ]] || [ "$((10#$val))" -lt "$lo" ] || [ "$((10#$val))" -gt "$hi" ]; then
    echo "run_sim.sh: $var='$val' is not a valid $4: it must be an integer from $lo to $hi; leave it unset for the default $5" >&2
    exit 2
  fi
}
check_int LG_MAX_STEPS 1 990 "episode step budget" 300
check_int LG_CAMERA 16 2048 "camera image size" 256
check_int LG_ENV_SEED 0 4294967294 "environment seed" 42
check_int LG_CONTROL_FREQ 1 100 "control rate" 20

ARGS=(--rm --tmpfs /tmp:exec)
case "${LG_VERBOSE:-}" in
  ""|0) ARGS+=(--entrypoint "") ;;                       # no start-up banner of the base image
esac
GPUS="${SIM_GPUS-all}"
if [ -n "$GPUS" ]; then ARGS+=(--gpus "$GPUS"); fi

# container path of a host path: under /work when it lies in the workspace or the checkout, else a mount (read-only by default)
map_path() {                                             # map_path <mount name> <host path> [rw]; sets MAPPED, adds the mount
  local name=$1 p=$2 mode=${3:-ro} abs
  if [ ! -e "$p" ]; then
    case "$p" in
      /work/*|/mnt/*) MAPPED="$p"; return 0 ;;
    esac
    echo "run_sim.sh: $name: '$p' does not exist on the host (give a host path, or a container path under /work)" >&2
    exit 2
  fi
  abs="$(realpath "$p")"
  case "$abs" in
    *:*) echo "run_sim.sh: $name: '$abs' contains ':', which docker cannot mount" >&2; exit 2 ;;
  esac
  if [ "$abs" = "$HERE" ] || [ "${abs#"$HERE"/}" != "$abs" ]; then
    MAPPED="/work/libero_generator${abs#"$HERE"}"
  elif [ "$abs" = "$WS" ] || [ "${abs#"$WS"/}" != "$abs" ]; then
    MAPPED="/work${abs#"$WS"}"
  else
    MAPPED="/mnt/lg/$name"
    ARGS+=(-v "$abs:$MAPPED:$mode")
  fi
}

for var in LG_LIBERO_HDF5 LG_INITS LG_REFERENCE_DATASET LG_EXPORTED_ACTIONS; do
  val="${!var:-}"
  if [ -n "$val" ]; then
    mode=ro; [ "$var" = LG_INITS ] && mode=rw              # sample_inits.py writes the scenes it draws
    map_path "$(echo "${var#LG_}" | tr '[:upper:]' '[:lower:]')" "$val" "$mode"
    ARGS+=(-e "$var=$MAPPED")
  fi
done
if [ -n "${LG_REFERENCE_ACTIONS:-}" ]; then                # a ':'-separated list of directories
  IFS=':' read -ra ROOTS <<< "$LG_REFERENCE_ACTIONS"
  joined=""; i=0
  for root in "${ROOTS[@]}"; do
    [ -z "$root" ] && continue
    map_path "reference_actions_$i" "$root"; i=$((i + 1))
    joined="${joined:+$joined:}$MAPPED"
  done
  ARGS+=(-e "LG_REFERENCE_ACTIONS=$joined")
fi
COMMIT="${LG_COMMIT:-$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || true)}"

# shellcheck disable=SC2086
exec docker run "${ARGS[@]}" ${SIM_DOCKER_ARGS:-} -v "$WS":/work -v "$HERE":/work/libero_generator -w /work/libero_generator \
  -e LG_WORKSPACE=/work -e LG_RELEASE_TAIL -e LG_UPRIGHT_GATE -e LG_POSED_PRUNE -e LG_CAND_EARLY -e LG_MAX_STEPS -e LG_CAMERA -e LG_ENV_SEED -e LG_CONTROL_FREQ \
  -e LG_VERBOSE \
  -e LG_HOST_WORKSPACE="$WS" -e LG_HOST_CHECKOUT="$HERE" -e LG_COMMIT="$COMMIT" \
  -e MUJOCO_GL=egl -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH="/workspace/LIBERO-plus:/work/libero_generator/src:/work/libero_generator/vendor:/work/libero_generator/scripts" \
  -e HF_HOME=/work/home/.hf_home -e HOME=/work/home --user "$(id -u):$(id -g)" \
  "$IMG" "$@"
