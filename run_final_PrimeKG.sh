#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEED="${BIOMOSAIC_SEED:-2027}"

exec bash "$PROJECT_DIR/run_dataset.sh" PrimeKG paper37_optimized \
  --seed "$SEED" \
  --K_fold 10 \
  --fold_ids all \
  --training_mode mini_batch \
  --dda_sampling_mode degree_entity_mixed \
  --dda_balanced_fraction 0.35 \
  --batch_size 1024 \
  --epochs 175 \
  --patience 40 \
  --min_epochs 85 \
  --cosine_t_max 160 \
  --bio_decay_start 55 \
  --bio_decay_end 110 \
  --split_specific_negative_sampling \
  --fixed_global_evaluation_pool \
  --dda_split_seed 1234 \
  --train_negative_rate 30 \
  --validation_negative_rate 1 \
  --test_negative_rate 1 \
  --dda_positive_loss_weight 30 \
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
  --bio_relation_weights "disease-gene=1,disease-phenotype=1,drug-gene=0.75,drug-phenotype=0.5" \
  --bio_relation_weighting quality_aware \
  --bio_relation_weight_power 1.0 \
  --bio_relation_weight_min 0.5 \
  --bio_relation_weight_max 1.5 \
  --bio_negative_strategy_overrides "drug-phenotype=mixed" \
  --bio_pu_relations "drug-phenotype" \
  --bio_unlabeled_weight 0.25 \
  --bio_pu_ranking_weight 0.5 \
  --bio_pu_margin 0.25 \
  --bio_decoder bilinear \
  --bio_decoder_overrides "drug-phenotype=hybrid" \
  --bio_decoder_dropout 0.15 \
  --dda_hard_negative_fraction 0.1 \
  --dda_hard_negative_candidates 16 \
  --primary_checkpoint peak_weight_average \
  --threshold_metric fixed \
  --threshold_calibration point \
  --run_name "primekg_biomosaic_hg_train1to30_10fold_seed${SEED}" \
  "$@"
