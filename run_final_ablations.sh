#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "Usage: bash run_final_ablations.sh {OpenBioLink|PrimeKG|BioKG} [extra args...]" >&2
  exit 2
fi
DATASET="$1"
shift
case "$DATASET" in OpenBioLink|PrimeKG|BioKG) ;; *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;; esac

SEED="${BIOMOSAIC_SEED:-2027}"
DATASET_KEY="$(printf '%s' "$DATASET" | tr '[:upper:]' '[:lower:]')"
RUN_ROOT="$PROJECT_DIR/code/Logs_/BioMosaic-HG-Paper4.0/$DATASET"
ABLATIONS=(
  no_reliability_dual_adapter
  no_mediator_crosstalk
  no_real_semantic_subsystem
  no_semantic_reconstruction
  no_bio_reconstruction
  no_hard_negative_mining
  no_gene_mediator_hyperedges
  no_type_aware_propagation
)

for experiment in "${ABLATIONS[@]}"; do
  overrides=()
  case "$experiment" in
    no_reliability_dual_adapter)
      overrides=(--no_reliability_dual_adapter)
      ;;
    no_mediator_crosstalk)
      overrides=(--no_mediator_crosstalk)
      ;;
    no_real_semantic_subsystem)
      overrides=(--feature_mode random --semantic_adapter_rank 0
        --no_semantic_adapter_node_gate --semantic_anchor_weight 0
        --semantic_projection_mode linear --semantic_reconstruction_weight 0
        --no_reliability_dual_adapter)
      ;;
    no_semantic_reconstruction)
      overrides=(--semantic_reconstruction_weight 0)
      ;;
    no_bio_reconstruction)
      overrides=(--bio_reconstruction_weight 0 --bio_final_weight 0)
      ;;
    no_hard_negative_mining)
      overrides=(--dda_hard_negative_fraction 0 --dda_graph_hard_fraction 0
        --ranking_mode random)
      ;;
    no_gene_mediator_hyperedges)
      overrides=(--disabled_biological_node_types gene
        --bio_relation_weights "disease-phenotype=1,drug-phenotype=0.5")
      ;;
    no_type_aware_propagation)
      overrides=(--relation_parameter_sharing shared --relation_fusion_mode uniform)
      ;;
  esac

  run_name="${DATASET_KEY}_biomosaic_hg_ablation_${experiment}_seed${SEED}"
  if [[ -f "$RUN_ROOT/$run_name/test_summary.json" ]]; then
    echo "===== Completed; skipping $DATASET/$experiment ====="
    continue
  fi
  echo "===== Running $DATASET ablation: $experiment (seed $SEED) ====="
  if [[ "$DATASET" == "BioKG" && \
        "$experiment" == "no_real_semantic_subsystem" ]]; then
    BIOMOSAIC_DISABLE_BIOKG_PATHWAY_GATE=1 \
      bash "$PROJECT_DIR/run_final.sh" "$DATASET" \
        --run_name "$run_name" "${overrides[@]}" "$@"
  else
    bash "$PROJECT_DIR/run_final.sh" "$DATASET" \
      --run_name "$run_name" "${overrides[@]}" "$@"
  fi
done

echo "===== Eight matched BioMosaic-HG ablations completed for $DATASET ====="
