#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash run_dataset.sh DATASET [paper38_optimized|paper37_optimized|paper36_optimized|paper35_optimized|paper34_optimized|paper33_optimized|paper32_optimized|optimized|paper_plus_control|v3|semantic|paper_hparams] [extra args...]" >&2
  exit 2
fi

DATASET="$1"
PROFILE="${2:-v3}"
if [[ $# -ge 2 ]]; then
  shift 2
else
  shift 1
fi

case "$DATASET" in
  OpenBioLink|PrimeKG) MEDIATOR="phenotype" ;;
  BioKG) MEDIATOR="pathway" ;;
  *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing .venv; run: bash setup_server.sh" >&2
  exit 1
fi

DATASET_KEY="$(printf '%s' "$DATASET" | tr '[:upper:]' '[:lower:]')"
case "$PROFILE" in
  paper38_optimized)
    if [[ "$DATASET" != "OpenBioLink" ]]; then
      echo "paper38_optimized is pre-registered for OpenBioLink drug-side-effect reconstruction only" >&2
      exit 2
    fi
    FEATURE_MODE="semantic"
    PROFILE_ARGS=(
      --training_mode mini_batch
      --dda_sampling_mode degree_entity_mixed
      --dda_balanced_fraction 0.35
      --batch_size 256
      --epochs 175
      --patience 40
      --min_epochs 85
      --cosine_t_max 160
      --semantic_feature_types all
      --semantic_adapter_rank 16
      --semantic_adapter_dropout 0.05
      --semantic_adapter_initial_scale 0.04
      --semantic_adapter_max_scale 0.15
      --semantic_adapter_lr_multiplier 3
      --semantic_adapter_node_gate
      --semantic_anchor_weight 0.005
      --dda_degree_balance_power 0.3
      --dda_entity_balance_power 0.1
      --dda_sampling_weight_clip 2.5
      --num_layers 2
      --hidden_dim 64
      --id_embedding_mode drug_disease
      --entity_bias_scale 0.1
      --label_smoothing 0.04
      --degree_feature_mode supporting_relation_hybrid
      --degree_feature_scale 0.15
      --degree_feature_gate
      --ranking_loss_weight 0.05
      --ranking_pairs 4096
      --ranking_mode hard_topk
      --ranking_margin 1.0
      --dda_hard_negative_fraction 0.5
      --dda_hard_negative_candidates 16
      --dda_hard_negative_warmup 10
      --dda_graph_hard_fraction 0.5
      --dda_graph_pool_cap 256
      --dda_degree_match_strength 0.15
      --relation_dropout 0.05
      --relation_dropout_mode paired_safe
      --bio_reconstruction_weight 0.03
      --bio_weight_schedule warmup_cosine_decay
      --bio_decay_start 55
      --bio_decay_end 110
      --bio_final_weight 0.005
      --bio_max_loss_share 0.15
      --bio_relation_weights "disease-gene=1,disease-phenotype=1,drug-gene=0.75,drug-phenotype=0.5"
      --bio_relation_weighting quality_aware
      --bio_relation_ema_decay 0.95
      --bio_relation_weight_power 1.0
      --bio_relation_weight_min 0.5
      --bio_relation_weight_max 1.5
      --bio_reconstruction_mode masked
      --bio_mask_rate 0.1
      --bio_warmup_epochs 25
      --bio_edges_per_relation 2048
      --bio_negative_strategy degree_matched
      --bio_negative_strategy_overrides "drug-phenotype=mixed"
      --bio_degree_matched_fraction 0.5
      --bio_pu_relations "drug-phenotype"
      --bio_unlabeled_weight 0.25
      --bio_pu_ranking_weight 0.5
      --bio_pu_margin 0.25
      --bio_decoder bilinear
      --bio_decoder_overrides "drug-phenotype=hybrid"
      --bio_decoder_dropout 0.15
      --scheduler cosine
      --min_lr 1e-5
      --early_stop_min_delta 2e-4
      --checkpoint_smoothing_window 5
      --checkpoint_selection_mode smoothed_current
      --checkpoint_top_k 3
      --checkpoint_weight_average topk_joint
      --checkpoint_average_temperature 0.02
      --primary_checkpoint peak_weight_average
      --threshold_metric MCC
      --threshold_calibration bootstrap
      --threshold_bootstraps 100
      --probability_calibration platt
      --platt_l2 1e-3
      --best_metric AUC_AUPR
      --fold_ids all
      --run_name "${DATASET_KEY}_paper38_optimized_seed1234"
    )
    ;;
  paper37_optimized)
    FEATURE_MODE="semantic"
    if [[ "$DATASET" == "OpenBioLink" ]]; then
      PAPER37_TRAINING_ARGS=(
        --training_mode mini_batch
        --dda_sampling_mode degree_entity_mixed
        --dda_balanced_fraction 0.35
        --batch_size 256
        --epochs 175
        --patience 40
        --min_epochs 85
        --cosine_t_max 160
        --bio_decay_start 55
        --bio_decay_end 110
        --dda_hard_negative_fraction 0.5
        --dda_hard_negative_candidates 16
      )
    else
      PAPER37_TRAINING_ARGS=(
        --training_mode full_graph_epoch
        --dda_sampling_mode shuffle
        --dda_balanced_fraction 0
        --batch_size 4096
        --epochs 270
        --patience 48
        --min_epochs 105
        --cosine_t_max 225
        --bio_decay_start 80
        --bio_decay_end 160
        --dda_hard_negative_fraction 0.25
        --dda_hard_negative_candidates 8
      )
    fi
    PROFILE_ARGS=(
      "${PAPER37_TRAINING_ARGS[@]}"
      --semantic_feature_types all
      --semantic_adapter_rank 16
      --semantic_adapter_dropout 0.05
      --semantic_adapter_initial_scale 0.04
      --semantic_adapter_max_scale 0.15
      --semantic_adapter_lr_multiplier 3
      --semantic_adapter_node_gate
      --semantic_anchor_weight 0.005
      --dda_degree_balance_power 0.3
      --dda_entity_balance_power 0.1
      --dda_sampling_weight_clip 2.5
      --num_layers 2
      --hidden_dim 64
      --id_embedding_mode drug_disease
      --entity_bias_scale 0.1
      --label_smoothing 0.04
      --degree_feature_mode supporting_relation_hybrid
      --degree_feature_scale 0.15
      --degree_feature_gate
      --ranking_loss_weight 0.05
      --ranking_pairs 4096
      --ranking_mode hard_topk
      --ranking_margin 1.0
      --dda_hard_negative_warmup 10
      --dda_graph_hard_fraction 0.5
      --dda_graph_pool_cap 256
      --dda_degree_match_strength 0.15
      --relation_dropout 0.05
      --relation_dropout_mode paired_safe
      --bio_reconstruction_weight 0.03
      --bio_weight_schedule warmup_cosine_decay
      --bio_final_weight 0.005
      --bio_max_loss_share 0.15
      --bio_relation_weights "disease-gene=1,disease-phenotype=1,drug-gene=0.75,drug-phenotype=0"
      --bio_relation_weighting adaptive_loss
      --bio_relation_ema_decay 0.95
      --bio_relation_weight_power 0.5
      --bio_relation_weight_min 0.5
      --bio_relation_weight_max 1.75
      --bio_reconstruction_mode masked
      --bio_decoder bilinear
      --bio_mask_rate 0.1
      --bio_warmup_epochs 25
      --bio_edges_per_relation 2048
      --bio_negative_strategy degree_matched
      --scheduler cosine
      --min_lr 1e-5
      --early_stop_min_delta 2e-4
      --checkpoint_smoothing_window 5
      --checkpoint_selection_mode smoothed_current
      --checkpoint_top_k 3
      --checkpoint_weight_average topk_joint
      --checkpoint_average_temperature 0.02
      --primary_checkpoint peak_weight_average
      --threshold_metric MCC
      --threshold_calibration bootstrap
      --threshold_bootstraps 100
      --probability_calibration platt
      --platt_l2 1e-3
      --best_metric AUC_AUPR
      --fold_ids all
      --run_name "${DATASET_KEY}_paper37_optimized_seed1234"
    )
    ;;
  paper36_optimized)
    FEATURE_MODE="semantic"
    if [[ "$DATASET" == "OpenBioLink" ]]; then
      PAPER36_TRAINING_ARGS=(
        --training_mode mini_batch
        --dda_sampling_mode degree_entity_balanced
        --batch_size 256
        --epochs 170
        --patience 38
        --min_epochs 80
        --cosine_t_max 155
        --bio_decay_start 55
        --bio_decay_end 110
        --dda_hard_negative_fraction 0.5
        --dda_hard_negative_candidates 16
      )
    else
      PAPER36_TRAINING_ARGS=(
        --training_mode full_graph_epoch
        --dda_sampling_mode shuffle
        --batch_size 4096
        --epochs 270
        --patience 48
        --min_epochs 105
        --cosine_t_max 225
        --bio_decay_start 80
        --bio_decay_end 160
        --dda_hard_negative_fraction 0.25
        --dda_hard_negative_candidates 8
      )
    fi
    PROFILE_ARGS=(
      "${PAPER36_TRAINING_ARGS[@]}"
      --semantic_feature_types all
      --semantic_adapter_rank 16
      --semantic_adapter_dropout 0.05
      --semantic_adapter_initial_scale 0.02
      --semantic_adapter_max_scale 0.2
      --semantic_anchor_weight 0.01
      --dda_degree_balance_power 0.5
      --dda_entity_balance_power 0.2
      --dda_sampling_weight_clip 3
      --num_layers 2
      --hidden_dim 64
      --id_embedding_mode drug_disease
      --entity_bias_scale 0.1
      --label_smoothing 0.04
      --degree_feature_mode supporting_relation_hybrid
      --degree_feature_scale 0.15
      --degree_feature_gate
      --ranking_loss_weight 0.05
      --ranking_pairs 4096
      --ranking_mode hard_topk
      --ranking_margin 1.0
      --dda_hard_negative_warmup 10
      --dda_graph_hard_fraction 0.5
      --dda_graph_pool_cap 256
      --dda_degree_match_strength 0.15
      --relation_dropout 0.05
      --relation_dropout_mode paired_safe
      --bio_reconstruction_weight 0.03
      --bio_weight_schedule warmup_cosine_decay
      --bio_final_weight 0.005
      --bio_max_loss_share 0.15
      --bio_relation_weights "disease-gene=1,disease-phenotype=1,drug-gene=0.75,drug-phenotype=0.1"
      --bio_relation_weighting adaptive_loss
      --bio_relation_ema_decay 0.95
      --bio_relation_weight_power 0.5
      --bio_relation_weight_min 0.5
      --bio_relation_weight_max 1.75
      --bio_reconstruction_mode masked
      --bio_decoder bilinear
      --bio_mask_rate 0.1
      --bio_warmup_epochs 25
      --bio_edges_per_relation 2048
      --bio_negative_strategy degree_matched
      --scheduler cosine
      --min_lr 1e-5
      --early_stop_min_delta 2e-4
      --checkpoint_smoothing_window 5
      --checkpoint_selection_mode raw
      --checkpoint_top_k 3
      --checkpoint_weight_average topk_joint
      --checkpoint_average_temperature 0.01
      --threshold_metric MCC
      --threshold_calibration bootstrap
      --threshold_bootstraps 100
      --probability_calibration platt
      --platt_l2 1e-3
      --best_metric AUC_AUPR
      --fold_ids all
      --run_name "${DATASET_KEY}_paper36_optimized_seed1234"
    )
    ;;
  paper35_optimized)
    FEATURE_MODE="semantic"
    if [[ "$DATASET" == "OpenBioLink" ]]; then
      PAPER35_TRAINING_ARGS=(
        --training_mode mini_batch
        --batch_size 256
        --epochs 160
        --patience 35
        --min_epochs 75
        --cosine_t_max 150
        --bio_decay_start 50
        --bio_decay_end 100
        --dda_hard_negative_fraction 0.5
        --dda_hard_negative_candidates 16
      )
    else
      PAPER35_TRAINING_ARGS=(
        --training_mode full_graph_epoch
        --batch_size 4096
        --epochs 260
        --patience 45
        --min_epochs 100
        --cosine_t_max 220
        --bio_decay_start 75
        --bio_decay_end 150
        --dda_hard_negative_fraction 0.25
        --dda_hard_negative_candidates 8
      )
    fi
    PROFILE_ARGS=(
      "${PAPER35_TRAINING_ARGS[@]}"
      --semantic_feature_types all
      --num_layers 2
      --hidden_dim 64
      --id_embedding_mode drug_disease
      --entity_bias_scale 0.1
      --label_smoothing 0.04
      --degree_feature_mode supporting_relation_hybrid
      --degree_feature_scale 0.15
      --degree_feature_gate
      --ranking_loss_weight 0.05
      --ranking_pairs 4096
      --ranking_mode hard_topk
      --ranking_margin 1.0
      --dda_hard_negative_warmup 10
      --dda_graph_hard_fraction 0.5
      --dda_graph_pool_cap 256
      --relation_dropout 0.05
      --relation_dropout_mode paired_safe
      --bio_reconstruction_weight 0.03
      --bio_weight_schedule warmup_cosine_decay
      --bio_final_weight 0.005
      --bio_max_loss_share 0.15
      --bio_relation_weights "disease-gene=1,disease-phenotype=1,drug-gene=0.5,drug-phenotype=0"
      --bio_reconstruction_mode masked
      --bio_decoder bilinear
      --bio_mask_rate 0.1
      --bio_warmup_epochs 25
      --bio_edges_per_relation 2048
      --bio_negative_strategy degree_matched
      --scheduler cosine
      --min_lr 1e-5
      --early_stop_min_delta 2e-4
      --checkpoint_smoothing_window 5
      --checkpoint_selection_mode raw
      --checkpoint_top_k 3
      --threshold_metric MCC
      --threshold_calibration bootstrap
      --threshold_bootstraps 100
      --probability_calibration platt
      --platt_l2 1e-3
      --best_metric AUC_AUPR
      --fold_ids all
      --run_name "${DATASET_KEY}_paper35_optimized_seed1234"
    )
    ;;
  paper34_optimized)
    FEATURE_MODE="semantic"
    if [[ "$DATASET" == "OpenBioLink" ]]; then
      PAPER34_TRAINING_ARGS=(
        --training_mode mini_batch
        --batch_size 256
        --epochs 180
        --patience 35
        --min_epochs 75
        --cosine_t_max 150
        --bio_decay_start 50
        --bio_decay_end 100
      )
    else
      PAPER34_TRAINING_ARGS=(
        --training_mode full_graph_epoch
        --batch_size 4096
        --epochs 300
        --patience 50
        --min_epochs 100
        --cosine_t_max 250
        --bio_decay_start 75
        --bio_decay_end 150
      )
    fi
    PROFILE_ARGS=(
      "${PAPER34_TRAINING_ARGS[@]}"
      --semantic_feature_types all
      --hidden_dim 64
      --id_embedding_mode drug_disease
      --entity_bias_scale 0.1
      --label_smoothing 0.04
      --degree_feature_mode supporting_relation_buckets
      --degree_feature_scale 0.1
      --ranking_loss_weight 0.05
      --ranking_pairs 4096
      --relation_dropout 0.05
      --relation_dropout_mode paired_safe
      --bio_reconstruction_weight 0.03
      --bio_weight_schedule warmup_cosine_decay
      --bio_final_weight 0.005
      --bio_max_loss_share 0.15
      --bio_relation_weights "disease-gene=1,disease-phenotype=1,drug-gene=0.5,drug-phenotype=0"
      --bio_reconstruction_mode masked
      --bio_mask_rate 0.1
      --bio_warmup_epochs 25
      --bio_edges_per_relation 2048
      --bio_negative_strategy degree_matched
      --scheduler cosine
      --min_lr 1e-5
      --early_stop_min_delta 2e-4
      --checkpoint_smoothing_window 5
      --checkpoint_selection_mode raw
      --threshold_metric MCC
      --threshold_calibration bootstrap
      --threshold_bootstraps 100
      --probability_calibration platt
      --platt_l2 1e-3
      --best_metric AUC_AUPR
      --fold_ids all
      --run_name "${DATASET_KEY}_paper34_optimized_seed1234"
    )
    ;;
  paper33_optimized)
    FEATURE_MODE="semantic"
    if [[ "$DATASET" == "OpenBioLink" ]]; then
      PAPER33_TRAINING_ARGS=(
        --training_mode mini_batch
        --batch_size 256
        --epochs 180
        --patience 35
        --min_epochs 75
        --cosine_t_max 150
        --bio_decay_start 50
        --bio_decay_end 100
      )
    else
      PAPER33_TRAINING_ARGS=(
        --training_mode full_graph_epoch
        --batch_size 4096
        --epochs 300
        --patience 50
        --min_epochs 100
        --cosine_t_max 250
        --bio_decay_start 75
        --bio_decay_end 150
      )
    fi
    PROFILE_ARGS=(
      "${PAPER33_TRAINING_ARGS[@]}"
      --semantic_feature_types all
      --hidden_dim 64
      --id_embedding_mode drug_disease
      --entity_bias_scale 0.5
      --label_smoothing 0
      --degree_feature_mode supporting_relations
      --degree_feature_scale 0.25
      --relation_dropout 0.05
      --relation_dropout_mode paired_safe
      --bio_reconstruction_weight 0.03
      --bio_weight_schedule warmup_cosine_decay
      --bio_final_weight 0.005
      --bio_relation_weights "disease-gene=1,disease-phenotype=1,drug-gene=0.5,drug-phenotype=0"
      --bio_reconstruction_mode masked
      --bio_mask_rate 0.1
      --bio_warmup_epochs 25
      --bio_edges_per_relation 2048
      --bio_negative_strategy degree_matched
      --scheduler cosine
      --min_lr 1e-5
      --early_stop_min_delta 2e-4
      --checkpoint_smoothing_window 5
      --checkpoint_selection_mode raw
      --threshold_metric MCC
      --threshold_calibration bootstrap
      --threshold_bootstraps 100
      --probability_calibration platt
      --platt_l2 1e-3
      --best_metric AUC
      --fold_ids all
      --run_name "${DATASET_KEY}_paper33_optimized_seed1234"
    )
    ;;
  paper32_optimized)
    FEATURE_MODE="semantic"
    if [[ "$DATASET" == "OpenBioLink" ]]; then
      PAPER32_TRAINING_ARGS=(
        --training_mode mini_batch
        --batch_size 256
        --epochs 180
        --patience 35
        --min_epochs 75
        --cosine_t_max 150
        --bio_decay_start 50
        --bio_decay_end 100
      )
    else
      PAPER32_TRAINING_ARGS=(
        --training_mode full_graph_epoch
        --batch_size 4096
        --epochs 300
        --patience 50
        --min_epochs 100
        --cosine_t_max 250
        --bio_decay_start 75
        --bio_decay_end 150
      )
    fi
    PROFILE_ARGS=(
      "${PAPER32_TRAINING_ARGS[@]}"
      --semantic_feature_types all
      --hidden_dim 64
      --id_embedding_mode drug_disease
      --entity_bias_scale 0.1
      --label_smoothing 0.04
      --relation_dropout 0.05
      --relation_dropout_mode paired_safe
      --bio_reconstruction_weight 0.03
      --bio_weight_schedule warmup_cosine_decay
      --bio_final_weight 0.005
      --bio_relation_weights "disease-gene=1,disease-phenotype=1,drug-gene=0.5,drug-phenotype=0"
      --bio_reconstruction_mode masked
      --bio_mask_rate 0.1
      --bio_warmup_epochs 25
      --bio_edges_per_relation 2048
      --bio_negative_strategy degree_matched
      --scheduler cosine
      --min_lr 1e-5
      --early_stop_min_delta 2e-4
      --checkpoint_smoothing_window 5
      --checkpoint_selection_mode smoothed_current
      --degree_feature_mode none
      --threshold_metric MCC
      --threshold_calibration bootstrap
      --threshold_bootstraps 100
      --probability_calibration platt
      --platt_l2 1e-3
      --best_metric AUC
      --run_name "${DATASET_KEY}_paper32_optimized_seed1234"
    )
    ;;
  optimized)
    FEATURE_MODE="semantic"
    if [[ "$DATASET" == "OpenBioLink" ]]; then
      OPTIMIZED_TRAINING_ARGS=(
        --training_mode mini_batch
        --batch_size 256
        --epochs 400
        --patience 60
        --min_epochs 100
        --cosine_t_max 400
      )
    else
      OPTIMIZED_TRAINING_ARGS=(
        --training_mode full_graph_epoch
        --batch_size 4096
        --epochs 800
        --patience 80
        --min_epochs 150
        --cosine_t_max 800
      )
    fi
    PROFILE_ARGS=(
      "${OPTIMIZED_TRAINING_ARGS[@]}"
      --semantic_feature_types all
      --hidden_dim 64
      --id_embedding_mode drug_disease
      --relation_dropout 0.05
      --relation_dropout_mode paired_safe
      --bio_reconstruction_weight 0.1
      --bio_weight_schedule warmup_only
      --bio_reconstruction_mode masked
      --bio_mask_rate 0.1
      --bio_warmup_epochs 25
      --bio_edges_per_relation 2048
      --bio_negative_strategy degree_matched
      --scheduler cosine
      --min_lr 2e-5
      --early_stop_min_delta 2e-4
      --threshold_metric MCC
      --threshold_calibration bootstrap
      --threshold_bootstraps 100
      --probability_calibration none
      --checkpoint_smoothing_window 1
      --entity_bias_scale 1
      --label_smoothing 0
      --best_metric AUC
      --run_name "${DATASET_KEY}_paper31_optimized_seed1234"
    )
    ;;
  paper_plus_control)
    FEATURE_MODE="semantic"
    PROFILE_ARGS=(
      --semantic_feature_types drug,gene
      --training_mode mini_batch
      --batch_size 256
      --hidden_dim 64
      --id_embedding_mode none
      --relation_dropout 0
      --bio_reconstruction_weight 0
      --scheduler cosine
      --min_lr 2e-5
      --threshold_metric fixed
      --threshold_calibration point
      --best_metric Mix
      --run_name "${DATASET_KEY}_paper_plus_control_seed1234"
    )
    ;;
  v3)
    FEATURE_MODE="random"
    PROFILE_ARGS=(
      --training_mode full_graph_epoch
      --batch_size 4096
      --semantic_feature_types all
      --id_embedding_mode drug_disease
      --relation_dropout 0.15
      --relation_dropout_mode independent_legacy
      --bio_reconstruction_weight 0.1
      --bio_reconstruction_mode visible_legacy
      --bio_edges_per_relation 2048
      --scheduler plateau
      --threshold_metric MCC
      --threshold_calibration point
      --best_metric AUC
      --run_name "${DATASET_KEY}_v3_seed1234"
    )
    ;;
  semantic)
    FEATURE_MODE="semantic"
    PROFILE_ARGS=(
      --training_mode full_graph_epoch
      --batch_size 4096
      --semantic_feature_types all
      --id_embedding_mode drug_disease
      --relation_dropout 0.15
      --relation_dropout_mode independent_legacy
      --bio_reconstruction_weight 0.1
      --bio_reconstruction_mode visible_legacy
      --bio_edges_per_relation 2048
      --scheduler plateau
      --threshold_metric MCC
      --threshold_calibration point
      --best_metric AUC
      --run_name "${DATASET_KEY}_semantic_seed1234"
    )
    ;;
  paper_hparams)
    FEATURE_MODE="random"
    PROFILE_ARGS=(
      --training_mode mini_batch
      --batch_size 256
      --semantic_feature_types all
      --id_embedding_mode none
      --relation_dropout 0
      --bio_reconstruction_weight 0
      --scheduler cosine
      --min_lr 2e-5
      --threshold_metric fixed
      --threshold_calibration point
      --best_metric Mix
      --run_name "${DATASET_KEY}_paper_hparams_seed1234"
    )
    ;;
  *) echo "Unsupported profile: $PROFILE" >&2; exit 2 ;;
esac

cd "$PROJECT_DIR/code"
export DGLBACKEND=pytorch
exec "$PYTHON_BIN" -u main.py \
  --dataset "$DATASET" --data_root ../data \
  --mediator_type "$MEDIATOR" --feature_mode "$FEATURE_MODE" \
  --protein_mode none --protein_graph none \
  --seed 1234 --epochs 1000 --K_fold 10 --patience 80 --min_epochs 50 \
  --num_layers 3 --in_dim 64 --hidden_dim 128 --out_dim 64 \
  --num_heads 4 --dropout 0.2 --lr 2e-4 --weight_decay 1e-3 \
  "${PROFILE_ARGS[@]}" "$@"
