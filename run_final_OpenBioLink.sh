#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEED="${BIOMOSAIC_SEED:-2027}"

exec bash "$PROJECT_DIR/run_dataset.sh" OpenBioLink paper38_optimized \
  --seed "$SEED" \
  --K_fold 10 \
  --fold_ids all \
  --split_specific_negative_sampling \
  --fixed_global_evaluation_pool \
  --dda_split_seed 1234 \
  --train_negative_rate 30 \
  --validation_negative_rate 1 \
  --test_negative_rate 1 \
  --dda_positive_loss_weight 30 \
  --batch_size 1024 \
  --dda_hard_negative_fraction 0.1 \
  --hidden_dim 128 \
  --out_dim 64 \
  --semantic_projection_mode linear \
  --semantic_projection_dropout 0.05 \
  --semantic_reconstruction_weight 0.01 \
  --semantic_reconstruction_samples 256 \
  --reliability_dual_adapter \
  --dual_adapter_rank 16 \
  --dual_adapter_dropout 0.05 \
  --dual_adapter_initial_scale 0.05 \
  --dual_adapter_max_scale 0.20 \
  --mediator_crosstalk \
  --crosstalk_rank 16 \
  --crosstalk_heads 4 \
  --crosstalk_topk 6 \
  --crosstalk_dropout 0.10 \
  --crosstalk_initial_scale 0.05 \
  --crosstalk_max_scale 0.20 \
  --relation_parameter_sharing typed \
  --relation_fusion_mode hierarchical_gated \
  --threshold_metric fixed \
  --threshold_calibration point \
  --run_name "openbiolink_biomosaic_hg_train1to30_eval1to1_seed${SEED}" \
  "$@"
