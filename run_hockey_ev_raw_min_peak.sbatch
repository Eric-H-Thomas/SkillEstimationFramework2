#!/bin/bash
# No-normalization JEEDS after dropping shots with a low unblurred xG-map peak.
#
# One array task scores one ready player from the pooled manifest under the
# ``raw`` scaling only. Shots with map peak below the cutoff are excluded
# before the likelihood is built. After the array, aggregate writes estimates
# and a comparison figure against the unfiltered raw run.
#
# From the repository root:
#
#   sbatch run_hockey_ev_raw_min_peak.sbatch 0.1
#   sbatch run_hockey_ev_raw_min_peak.sbatch 0.2
#   sbatch run_hockey_ev_raw_min_peak.sbatch 0.1 Data/Hockey/experiments/custom_dir
#
# Overrides (optional):
#   EV_RAW_MANIFEST, EV_RAW_SHUFFLE_SEED, EV_RAW_WORKER_TIME, EV_RAW_WORKER_MEM
#   EV_RAW_AGGREGATE_TIME, EV_RAW_AGGREGATE_MEM, EV_RAW_UNFILTERED

#SBATCH --job-name=ev-raw-peak-bootstrap
#SBATCH --time=00:05:00
#SBATCH --mem=1G
#SBATCH --output=slurm-ev-raw-peak-bootstrap-%j.out

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: sbatch $0 <min_raw_max> [output_dir]"
  exit 1
fi

MIN_RAW_MAX="$1"
CUTOFF_TAG="${MIN_RAW_MAX//./p}"
OUTPUT_DIR="${2:-Data/Hockey/experiments/ev_raw_min_peak_${CUTOFF_TAG}}"
MANIFEST="${EV_RAW_MANIFEST:-Data/Hockey/experiments/hjeeds_pooled_20212022_20252026/manifest.json}"
UNFILTERED="${EV_RAW_UNFILTERED:-Data/Hockey/experiments/ev_normalization_max/player_estimates.csv}"
SHUFFLE_SEED="${EV_RAW_SHUFFLE_SEED:-0}"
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

if [[ -z "${EV_RAW_MODE:-}" ]]; then
  READY_COUNT="$(python -c 'from HJEEDS.run_hockey_ev_normalization import ordered_players; import json,sys; print(len(ordered_players(json.load(open(sys.argv[1])), int(sys.argv[2]))))' "$MANIFEST" "$SHUFFLE_SEED")"
  if [[ "$READY_COUNT" -le 0 ]]; then
    echo "No ready players in $MANIFEST"
    exit 1
  fi
  mkdir -p "$OUTPUT_DIR"

  WORKER_JOB="$(sbatch --parsable \
    --array="1-${READY_COUNT}%50" \
    --time="${EV_RAW_WORKER_TIME:-24:00:00}" \
    --mem="${EV_RAW_WORKER_MEM:-16G}" \
    --job-name="ev-raw-peak-player" \
    --output="${OUTPUT_DIR}/slurm-player-%A_%a.out" \
    --export=ALL,EV_RAW_MODE=worker,EV_RAW_OUTPUT="$OUTPUT_DIR",EV_RAW_MANIFEST="$MANIFEST",EV_RAW_SHUFFLE_SEED="$SHUFFLE_SEED",EV_RAW_MIN_RAW_MAX="$MIN_RAW_MAX" \
    "$0" "$MIN_RAW_MAX" "$OUTPUT_DIR")"
  echo "Submitted player array: $WORKER_JOB (${READY_COUNT} players, min_raw_max=${MIN_RAW_MAX}, output=${OUTPUT_DIR})"

  AGGREGATE_JOB="$(sbatch --parsable \
    --dependency="afterany:${WORKER_JOB}" \
    --time="${EV_RAW_AGGREGATE_TIME:-24:00:00}" \
    --mem="${EV_RAW_AGGREGATE_MEM:-16G}" \
    --job-name="ev-raw-peak-aggregate" \
    --output="${OUTPUT_DIR}/slurm-aggregate-%j.out" \
    --export=ALL,EV_RAW_MODE=aggregate,EV_RAW_OUTPUT="$OUTPUT_DIR",EV_RAW_UNFILTERED="$UNFILTERED",EV_RAW_MIN_RAW_MAX="$MIN_RAW_MAX" \
    "$0" "$MIN_RAW_MAX" "$OUTPUT_DIR")"
  echo "Submitted aggregate job: $AGGREGATE_JOB"
  exit 0
fi

if [[ "$EV_RAW_MODE" == "worker" ]]; then
  INDEX=$((${SLURM_ARRAY_TASK_ID:-1} - 1))
  exec python -m HJEEDS.run_hockey_ev_normalization run \
    --manifest "$EV_RAW_MANIFEST" \
    --output-dir "$EV_RAW_OUTPUT" \
    --shuffle-seed "$EV_RAW_SHUFFLE_SEED" \
    --player-index "$INDEX" \
    --min-raw-max "$EV_RAW_MIN_RAW_MAX" \
    --scalings raw \
    --workers 1
fi

if [[ "$EV_RAW_MODE" == "aggregate" ]]; then
  python -m HJEEDS.run_hockey_ev_normalization aggregate \
    --output-dir "$EV_RAW_OUTPUT" \
    --unfiltered-estimates "$EV_RAW_UNFILTERED"
  exec python -m HJEEDS.plot_hockey_ev_raw_min_peak \
    --output-dir "$EV_RAW_OUTPUT" \
    --unfiltered-estimates "$EV_RAW_UNFILTERED" \
    --min-raw-max "$EV_RAW_MIN_RAW_MAX"
fi

echo "Unknown EV_RAW_MODE: ${EV_RAW_MODE}"
exit 1
