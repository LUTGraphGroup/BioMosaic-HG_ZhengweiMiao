#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 2 ]]; then
  echo "Usage: bash run_trance_compatible_cold_start.sh {OpenBioLink|PrimeKG|BioKG} {cold_drug|cold_disease} [extra args...]" >&2
  exit 2
fi

DATASET="$1"
SPLIT_MODE="$2"
shift 2
case "$DATASET" in
  OpenBioLink|PrimeKG|BioKG) ;;
  *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac
case "$SPLIT_MODE" in
  cold_drug|cold_disease) ;;
  *) echo "Unsupported cold-start mode: $SPLIT_MODE" >&2; exit 2 ;;
esac

if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  echo "Missing .venv; run: bash setup_server.sh" >&2
  exit 1
fi

SEED="${BIOMOSAIC_SEED:-2027}"
SPLIT_SEED="${BIOMOSAIC_SPLIT_SEED:-1234}"
DATASET_KEY="$(printf '%s' "$DATASET" | tr '[:upper:]' '[:lower:]')"
RUN_NAME="${DATASET_KEY}_biomosaic_hg_trance20pct_${SPLIT_MODE}_5repeat_seed${SEED}"

echo "===== BioMosaic-HG TraNce-compatible cold-start ====="
echo "Dataset: $DATASET"
echo "Cold side: $SPLIT_MODE"
echo "Protocol: five independent random 20% entity holdouts"
echo "Train/validation/test class ratios: 1:1"
echo "Checkpoint: maximum validation AUC+AUPR+MCC"
echo "Early stopping: patience 10, minimum 10 epochs"
echo "Model seed: $SEED"
echo "Split seed: $SPLIT_SEED"
echo "Run name: $RUN_NAME"

exec bash "$PROJECT_DIR/run_final.sh" "$DATASET" \
  --dda_split_mode "$SPLIT_MODE" \
  --cold_start_partition_protocol trance_random_repeated \
  --cold_start_test_ratio 0.20 \
  --K_fold 5 \
  --fold_ids all \
  --validation_ratio 0.10 \
  --split_specific_negative_sampling \
  --no_fixed_global_evaluation_pool \
  --dda_split_seed "$SPLIT_SEED" \
  --train_negative_rate 1 \
  --validation_negative_rate 1 \
  --test_negative_rate 1 \
  --dda_positive_loss_weight 1 \
  --best_metric Mix \
  --checkpoint_selection_mode raw \
  --checkpoint_smoothing_window 5 \
  --checkpoint_top_k 1 \
  --checkpoint_weight_average none \
  --primary_checkpoint joint \
  --patience 10 \
  --min_epochs 10 \
  --cold_start_full_ranking \
  --run_name "$RUN_NAME" \
  "$@"
