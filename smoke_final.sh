#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing .venv; run: bash setup_server.sh" >&2
  exit 1
fi
TARGET="${1:-all}"
case "$TARGET" in all|OpenBioLink|PrimeKG|BioKG) ;; *) echo "Unsupported dataset: $TARGET" >&2; exit 2 ;; esac

export DGLBACKEND=pytorch
cd "$PROJECT_DIR/code"
"$PYTHON_BIN" -m unittest -v test_biomosaic_modules.py
for dataset in OpenBioLink PrimeKG BioKG; do
  [[ "$TARGET" == all || "$TARGET" == "$dataset" ]] || continue
  extra=()
  [[ "$dataset" == BioKG ]] && extra=(
    --biokg_pathway_reliability_gate
    --biokg_gene_pathway_bridge
    --biokg_gene_pathway_bridge_initial_weight 0.05)
  echo "===== Smoke testing $dataset ====="
  "$PYTHON_BIN" smoke_test_paper3.py \
    --dataset "$dataset" --data_root ../data --mediator_type auto \
    --feature_mode semantic --semantic_feature_types all \
    --semantic_adapter_rank 0 --no_semantic_adapter_node_gate \
    --semantic_anchor_weight 0 --semantic_projection_mode linear \
    --semantic_reconstruction_weight 0.01 --semantic_reconstruction_samples 32 \
    --reliability_dual_adapter --dual_adapter_rank 16 \
    --dual_adapter_dropout 0.05 --dual_adapter_initial_scale 0.05 \
    --dual_adapter_max_scale 0.20 \
    --mediator_crosstalk --crosstalk_rank 16 --crosstalk_heads 4 \
    --crosstalk_topk 6 --crosstalk_dropout 0.10 \
    --crosstalk_initial_scale 0.05 --crosstalk_max_scale 0.20 \
    --num_layers 2 --hidden_dim 128 --out_dim 64 --num_heads 4 \
    --relation_parameter_sharing typed --relation_fusion_mode hierarchical_gated \
    --degree_feature_mode supporting_relation_hybrid --degree_feature_scale 0.15 \
    --degree_feature_gate --ranking_loss_weight 0.05 --ranking_pairs 64 \
    --ranking_mode hard_topk --dda_hard_negative_fraction 0.1 \
    --dda_hard_negative_candidates 4 --dda_hard_negative_warmup 0 \
    --dda_graph_hard_fraction 0.5 --dda_degree_match_strength 0.15 \
    --bio_reconstruction_weight 0.03 --bio_reconstruction_mode masked \
    --bio_edges_per_relation 16 --bio_negative_strategy degree_matched \
    --bio_relation_weighting quality_aware --bio_decoder bilinear \
    --bio_weight_schedule warmup_cosine_decay --bio_warmup_epochs 2 \
    --bio_decay_start 3 --bio_decay_end 5 --bio_final_weight 0.005 \
    --bio_max_loss_share 0.15 --best_metric AUC_AUPR --gpu 0 \
    "${extra[@]}"
done

echo "===== Final-package smoke tests passed ====="
