#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEED="${BIOMOSAIC_SEED:-2027}"

if [[ ! -f "$PROJECT_DIR/data/BioKG/gene-pathway.csv" || \
      ! -f "$PROJECT_DIR/data/BioKG/GENE_PATHWAY_BRIDGE_AUDIT.json" ]]; then
  "$PROJECT_DIR/.venv/bin/python" \
    "$PROJECT_DIR/code/build_biokg_gene_pathway_bridge.py" \
    --data_root "$PROJECT_DIR/data"
fi

PATHWAY_GATE_ARGS=(
  --biokg_pathway_reliability_gate
  --biokg_pathway_reliability_min 0.15
  --biokg_pathway_gate_adjustment 0.25
)
if [[ "${BIOMOSAIC_DISABLE_BIOKG_PATHWAY_GATE:-0}" == "1" ]]; then
  PATHWAY_GATE_ARGS=()
fi

exec bash "$PROJECT_DIR/run_dataset.sh" BioKG paper37_optimized \
  --seed "$SEED" \
  --K_fold 10 \
  --fold_ids all \
  --training_mode mini_batch \
  --dda_sampling_mode degree_entity_mixed \
  --dda_balanced_fraction 0.50 \
  --batch_size 8192 \
  --epochs 150 \
  --patience 35 \
  --min_epochs 60 \
  --cosine_t_max 140 \
  --bio_decay_start 45 \
  --bio_decay_end 90 \
  --split_specific_negative_sampling \
  --fixed_global_evaluation_pool \
  --dda_split_seed 1234 \
  --train_negative_rate 10 \
  --validation_negative_rate 1 \
  --test_negative_rate 1 \
  --dda_positive_loss_weight 10 \
  --ranking_loss_weight 0.02 \
  --ranking_pairs 2048 \
  --dda_hard_negative_fraction 0.01 \
  --dda_hard_negative_candidates 4 \
  --dda_hard_negative_warmup 40 \
  --dda_graph_hard_fraction 0.20 \
  --dda_graph_pool_cap 128 \
  --dda_degree_match_strength 0.10 \
  --hidden_dim 128 \
  --out_dim 64 \
  --dropout 0.25 \
  --relation_dropout 0.02 \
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
  --biokg_gene_pathway_bridge \
  --biokg_gene_pathway_bridge_initial_weight 0.05 \
  --relation_parameter_sharing typed \
  --relation_fusion_mode hierarchical_gated \
  --bio_reconstruction_weight 0.02 \
  --bio_final_weight 0.003 \
  --bio_max_loss_share 0.10 \
  --bio_relation_weights "disease-gene=1,disease-phenotype=0.35,drug-gene=0.75,drug-phenotype=0.35" \
  --bio_relation_weighting quality_aware \
  --bio_relation_weight_power 1.0 \
  --bio_relation_weight_min 0.4 \
  --bio_relation_weight_max 1.3 \
  --bio_negative_strategy_overrides "drug-phenotype=mixed,disease-phenotype=mixed" \
  --bio_pu_relations "drug-phenotype,disease-phenotype" \
  --bio_unlabeled_weight 0.20 \
  --bio_pu_ranking_weight 0.30 \
  --bio_pu_margin 0.20 \
  --bio_decoder_overrides "drug-phenotype=hybrid,disease-phenotype=hybrid" \
  --bio_decoder_dropout 0.20 \
  "${PATHWAY_GATE_ARGS[@]}" \
  --threshold_metric MCC \
  --threshold_calibration bootstrap \
  --run_name "biokg_biomosaic_hg_bridge_10fold_seed${SEED}" \
  "$@"
