#!/usr/bin/env bash
# recipe.sh TAG EPFILE [PAR] [generate.py args...] : generate every episode id of EPFILE (one per line) with the
# four-suite configuration (ops/recipe/options.txt + ops/recipe/task_options.txt), one container per episode, PAR (default 8) in parallel.
# Runs land in <workspace>/runs/TAG/, per-episode logs in <workspace>/logs/TAG_<ep>.log (the workspace is $LG_WORKSPACE, default
# <checkout>/workspace). Resumable: an episode whose log already holds its result line is skipped. Extra arguments go to
# generate.py (e.g. --fail-retries 5).
#   scripts/recipe.sh chk ops/recipe/episodes.txt 10         # 200 reference scenes; then scripts/recipe_check.py chk --require-all
#   scripts/recipe.sh smoke three_ids.txt 3                  # a few episodes; then scripts/recipe_check.py smoke
# One line is printed per finished episode. Exit status 1 when an episode left no result line (the container did not start, or
# the run crashed): the count and the log files are printed. With PAR > 1 do not put a fixed --name into SIM_DOCKER_ARGS.
set -euo pipefail
if [ $# -lt 2 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  [ $# -ge 1 ] && { [ "$1" = "-h" ] || [ "$1" = "--help" ]; } && exit 0
  exit 2
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
G="${LG_WORKSPACE:-$HERE/workspace}"
TAG=$1; EPF=$(realpath "$2"); shift 2
PAR=8                                                    # the third argument is PAR only when it is a number; else it belongs to generate.py
if [ $# -ge 1 ]; then
  if [[ "$1" =~ ^[0-9]+$ ]]; then
    PAR=$((10#$1)); shift
    if [ "$PAR" -lt 1 ]; then echo "recipe.sh: PAR must be at least 1 (got $PAR)" >&2; exit 2; fi
  elif [[ "$1" != -* ]]; then
    echo "recipe.sh: the third argument '$1' is neither PAR (a number of parallel containers) nor a generate.py option" >&2; exit 2
  fi
fi
read -ra OPTS <<< "--no-render --set-lenient --set $(cat "$HERE/ops/recipe/options.txt") $(cat "$HERE/ops/recipe/task_options.txt")"
mkdir -p "$G/logs"
G="$(cd "$G" && pwd)"; export LG_WORKSPACE="$G"          # absolute: the working directory changes below
cd "$HERE"
IDS=$(tr -d '\r' < "$EPF" | grep -v '^[[:space:]]*$' || true)   # no carriage returns (a file written on Windows), no empty lines
if [ -z "$IDS" ]; then echo "recipe.sh: $EPF holds no episode id" >&2; exit 2; fi
TODO=$(echo "$IDS" | while read -r e; do f=$G/logs/${TAG}_$e.log; [ -s "$f" ] && grep -q '^{' "$f" && continue; echo "$e"; done)
N=$(echo "$TODO" | grep -c . || true)
echo "$N episodes to run ($(echo "$IDS" | grep -c .) in $EPF), $PAR in parallel"
# the options go in as arguments (never into the bash -c string: they hold parentheses)
echo "$TODO" | grep -v '^$' | xargs -P "$PAR" -I{} bash -c 'e=$1 t=$2 g=$3; shift 3
  docker/run_sim.sh python scripts/generate.py --episodes "$e" --tag "$t" "$@" > "$g/logs/${t}_$e.log" 2>&1 || true
  if grep -q "^{" "$g/logs/${t}_$e.log"; then echo "  finished $e"; else echo "  FAILED   $e (no result line; $g/logs/${t}_$e.log)"; fi' \
  _ {} "$TAG" "$G" "${OPTS[@]}" "$@" || true
find "$G/runs/${TAG}_cand" -name "*.npy" -delete 2>/dev/null || true
FAILED=0
while read -r e; do
  [ -z "$e" ] && continue
  grep -q '^{' "$G/logs/${TAG}_$e.log" 2>/dev/null || FAILED=$((FAILED + 1))
done <<< "$TODO"
if [ "$FAILED" -gt 0 ]; then
  echo "FAILED: $FAILED of $N episodes left no result (logs: $G/logs/${TAG}_<episode>.log; the first lines of one log show the cause)"
  exit 1
fi
OK=0
while read -r e; do
  [ -z "$e" ] && continue
  grep -q '^{.*"success": true' "$G/logs/${TAG}_$e.log" && OK=$((OK + 1))
done <<< "$TODO"
echo "DONE: $N episodes ran, $OK reached the goal, results in $G/runs/$TAG"
