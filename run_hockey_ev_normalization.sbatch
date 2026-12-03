#!/bin/bash
# Divide-by-max against the saved peak-above-average hockey roster.
#
# One array task scores one ready player from the pooled manifest. The curves
# are computed once per player and every scaling, including divide-by-max, is
# read off them. After the array, aggregate writes the Spearman comparison and
# the rank-agreement figure. Finished player files are skipped, so submitting
# this script again continues a partial roster.
#
# From the repository root:
#
#   sbatch run_hockey_ev_normalization.sbatch
#   sbatch run_hockey_ev_normalization.sbatch Data/Hockey/experiments/ev_normalization_max
#
# Overrides (optional):
#   EV_NORM_MANIFEST, EV_NORM_SHUFFLE_SEED, EV_NORM_WORKER_TIME, EV_NORM_WORKER_MEM
#   EV_NORM_AGGREGATE_TIME, EV_NORM_AGGREGATE_MEM, EV_NORM_BASELINE

#SBATCH --job-name=ev-norm-bootstrap
#SBATCH --time=00:05:00
#SBATCH --mem=1G
#SBATCH --output=slurm-ev-norm-bootstrap-%j.out

set -euo pipefail

OUTPUT_DIR="${1:-Data/Hockey/experiments/ev_normalization_max}"
MANIFEST="${EV_NORM_MANIFEST:-Data/Hockey/experiments/hjeeds_pooled_20212022_20252026/manifest.json}"
BASELINE="${EV_NORM_BASELINE:-Data/Hockey/experiments/ev_normalization/player_estimates.csv}"
SHUFFLE_SEED="${EV_NORM_SHUFFLE_SEED:-0}"
REPO_ROOT="${HJEEDS_REPO_ROOT:-$PWD}"

cd "$REPO_ROOT"
module load miniforge3
eval "$(conda shell.bash hook)"
conda activate skill-estimation
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [[ -z "${EV_NORM_MODE:-}" ]]; then
  READY_COUNT="$(python -c 'from HJEEDS.run_hockey_ev_normalization import ordered_players; import json,sys; print(len(ordered_players(json.load(open(sys.argv[1])), int(sys.argv[2]))))' "$MANIFEST" "$SHUFFLE_SEED")"
  if [[ "$READY_COUNT" -le 0 ]]; then
    echo "No ready players in $MANIFEST"
    exit 1
  fi
  mkdir -p "$OUTPUT_DIR"

  WORKER_JOB="$(sbatch --parsable \
    --array="1-${READY_COUNT}%50" \
    --time="${EV_NORM_WORKER_TIME:-24:00:00}" \
    --mem="${EV_NORM_WORKER_MEM:-16G}" \
    --job-name="ev-norm-player" \
    --output="${OUTPUT_DIR}/slurm-player-%A_%a.out" \
    --export=ALL,EV_NORM_MODE=worker,EV_NORM_OUTPUT="$OUTPUT_DIR",EV_NORM_MANIFEST="$MANIFEST",EV_NORM_SHUFFLE_SEED="$SHUFFLE_SEED" \
    "$0")"
  echo "Submitted player array: $WORKER_JOB (${READY_COUNT} players)"

  AGGREGATE_JOB="$(sbatch --parsable \
    --dependency="afterany:${WORKER_JOB}" \
    --time="${EV_NORM_AGGREGATE_TIME:-24:00:00}" \
    --mem="${EV_NORM_AGGREGATE_MEM:-16G}" \
    --job-name="ev-norm-aggregate" \
    --output="${OUTPUT_DIR}/slurm-aggregate-%j.out" \
    --export=ALL,EV_NORM_MODE=aggregate,EV_NORM_OUTPUT="$OUTPUT_DIR",EV_NORM_BASELINE="$BASELINE" \
    "$0")"
  echo "Submitted aggregate job: $AGGREGATE_JOB"
  exit 0
fi

if [[ "$EV_NORM_MODE" == "worker" ]]; then
  INDEX=$((${SLURM_ARRAY_TASK_ID:-1} - 1))
  exec python -m HJEEDS.run_hockey_ev_normalization run \
    --manifest "$EV_NORM_MANIFEST" \
    --output-dir "$EV_NORM_OUTPUT" \
    --shuffle-seed "$EV_NORM_SHUFFLE_SEED" \
    --player-index "$INDEX" \
    --workers 1
fi

if [[ "$EV_NORM_MODE" == "aggregate" ]]; then
  python -m HJEEDS.run_hockey_ev_normalization aggregate \
    --output-dir "$EV_NORM_OUTPUT" \
    --baseline-estimates "$EV_NORM_BASELINE"
  exec python -m HJEEDS.plot_hockey_ev_normalization \
    --output-dir "$EV_NORM_OUTPUT" \
    --baseline-estimates "$EV_NORM_BASELINE" \
    --skip-surfaces
fi

echo "Unknown EV_NORM_MODE: ${EV_NORM_MODE}"
exit 1
