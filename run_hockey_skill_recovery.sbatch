#!/bin/bash
# Synthetic hockey skill-grid recovery.
#
# 10 seeds x 8 sigma lattice nodes. Each task runs every lambda node for one
# sigma node and scores the 200-shot prefix and the full 500 shots.
# Submit from the repository root:
#
#   sbatch run_hockey_skill_recovery.sbatch
#   sbatch run_hockey_skill_recovery.sbatch Data/Hockey/experiments/skill_grid_recovery
#
# The heatmap is local, after the array finishes:
#
#   conda run -n skill-estimation python -m HJEEDS.run_hockey_skill_recovery \
#       --plot-from-dir Data/Hockey/experiments/skill_grid_recovery
#
# Overrides (optional):
#   RECOVERY_PLAYER_ID, RECOVERY_NUM_SHOTS, RECOVERY_PREFIX_NS,
#   RECOVERY_NUM_SEEDS, RECOVERY_SIGMA_COUNT, RECOVERY_LAMBDA_COUNT,
#   RECOVERY_BASE_SEED, RECOVERY_NUM_SIGMA_GRID, RECOVERY_NUM_LOG_LAMBDA_GRID,
#   RECOVERY_SHOT_GROUP, RECOVERY_DATA_DIR
#
# The array is 0-79 for the default 10 seeds and 8 sigma nodes. Change
# --array together with RECOVERY_NUM_SEEDS and RECOVERY_SIGMA_COUNT.

#SBATCH --job-name=hockey-skill-recovery
#SBATCH --array=0-79
#SBATCH --time=24:00:00
#SBATCH --mem=16G
#SBATCH --output=slurm-hockey-skill-recovery-%A_%a.out

set -euo pipefail

OUTPUT_DIR="${1:-Data/Hockey/experiments/skill_grid_recovery}"
REPO_ROOT="${HJEEDS_REPO_ROOT:-$PWD}"
SIGMA_COUNT="${RECOVERY_SIGMA_COUNT:-8}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
SEED=$((TASK_ID / SIGMA_COUNT))
SIGMA_INDEX=$((TASK_ID % SIGMA_COUNT))

cd "$REPO_ROOT"
module load miniforge3
eval "$(conda shell.bash hook)"
conda activate skill-estimation
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -m HJEEDS.run_hockey_skill_recovery \
  --output-dir "$OUTPUT_DIR" \
  --player-id "${RECOVERY_PLAYER_ID:-950160}" \
  --data-dir "${RECOVERY_DATA_DIR:-Data/Hockey}" \
  --shot-group "${RECOVERY_SHOT_GROUP:-wristshot_snapshot}" \
  --num-shots "${RECOVERY_NUM_SHOTS:-500}" \
  --prefix-ns ${RECOVERY_PREFIX_NS:-200 500} \
  --num-seeds "${RECOVERY_NUM_SEEDS:-10}" \
  --seed "$SEED" \
  --sigma-index "$SIGMA_INDEX" \
  --sigma-count "$SIGMA_COUNT" \
  --lambda-count "${RECOVERY_LAMBDA_COUNT:-8}" \
  --base-seed "${RECOVERY_BASE_SEED:-20261203}" \
  --num-sigma-grid "${RECOVERY_NUM_SIGMA_GRID:-50}" \
  --num-log-lambda-grid "${RECOVERY_NUM_LOG_LAMBDA_GRID:-100}"
