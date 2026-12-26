#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: bash run_parameter_sensitivity.sh DATASET [screen3|full10] [all|depth|heads|topk|adapter] [extra args...]" >&2
  exit 2
fi

DATASET="$1"
MODE="${2:-screen3}"
GROUP="${3:-all}"
if [[ $# -ge 3 ]]; then
  shift 3
elif [[ $# -eq 2 ]]; then
  shift 2
else
  shift 1
fi
USER_ARGS=("$@")

case "$DATASET" in
  OpenBioLink|PrimeKG|BioKG) ;;
  *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac

case "$GROUP" in
  all|depth|heads|topk|adapter) ;;
  *) echo "Unsupported group: $GROUP" >&2; exit 2 ;;
esac

case "$MODE" in
  screen3)
    FOLD_IDS="1,2,3"
    MODE_SUFFIX="3fold_screen"
    # Every candidate, including the baseline, uses the same inexpensive
    # screening protocol.  The test folds remain fixed and are never selected
    # post hoc.
    MODE_ARGS=(--patience 10 --min_epochs 10)
    ;;
  full10)
    FOLD_IDS="all"
    MODE_SUFFIX="10fold_confirm"
    # Full confirmation inherits the pre-registered training schedule from
    # run_final_<dataset>.sh; only the parameter under study is changed.
    MODE_ARGS=()
    ;;
  *) echo "Unsupported mode: $MODE" >&2; exit 2 ;;
esac

if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  echo "Missing .venv; run: bash setup_server.sh" >&2
  exit 1
fi

SEED="${BIOMOSAIC_SEED:-2027}"
DATASET_KEY="$(printf '%s' "$DATASET" | tr '[:upper:]' '[:lower:]')"
RUN_ROOT="$PROJECT_DIR/code/Logs_/BioMosaic-HG-Paper4.0/$DATASET"

summary_is_complete() {
  local summary_path="$1"
  local expected_folds="$2"
  "$PROJECT_DIR/.venv/bin/python" - "$summary_path" "$expected_folds" <<'PY'
import json
import math
import sys

path, expected_text = sys.argv[1], sys.argv[2]
expected = [1, 2, 3] if expected_text == "1,2,3" else list(range(1, 11))
try:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    fold_ids = [int(value) for value in payload["selected_fold_ids"]]
    folds = payload["folds"]
    metrics = payload["preregistered_primary"]["mean"]
    valid = (
        fold_ids == expected
        and len(folds) == len(expected)
        and all(math.isfinite(float(metrics[name])) for name in ("AUC", "AUPR", "F1", "MCC"))
    )
except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
    valid = False
raise SystemExit(0 if valid else 1)
PY
}

run_variant() {
  local family="$1"
  local value_label="$2"
  shift 2
  local overrides=("$@")
  local run_name="${DATASET_KEY}_biomosaic_hg_sensitivity_${family}_${value_label}_${MODE_SUFFIX}_seed${SEED}"
  local summary_path="$RUN_ROOT/$run_name/test_summary.json"

  if [[ -f "$summary_path" ]] && summary_is_complete "$summary_path" "$FOLD_IDS"; then
    echo "===== Completed; skipping $DATASET/$family/$value_label ====="
    return
  fi

  echo "===== Running $DATASET parameter sensitivity: $family=$value_label ($MODE, seed $SEED) ====="
  bash "$PROJECT_DIR/run_final.sh" "$DATASET" \
    --fold_ids "$FOLD_IDS" \
    --run_name "$run_name" \
    "${MODE_ARGS[@]}" \
    "${overrides[@]}" \
    "${USER_ARGS[@]}"
}

# Shared reference configuration used by the final model:
# L=2 propagation blocks, H=4 attention heads, K=6 crosstalk neighbours,
# and r=16 semantic-adapter rank.
run_variant baseline default \
  --num_layers 2 --num_heads 4 --crosstalk_topk 6 --semantic_adapter_rank 16

if [[ "$GROUP" == "all" || "$GROUP" == "depth" ]]; then
  run_variant depth L1 --num_layers 1
  run_variant depth L3 --num_layers 3
  run_variant depth L4 --num_layers 4
fi

if [[ "$GROUP" == "all" || "$GROUP" == "heads" ]]; then
  run_variant heads H2 --num_heads 2
  run_variant heads H8 --num_heads 8
fi

if [[ "$GROUP" == "all" || "$GROUP" == "topk" ]]; then
  run_variant topk K3 --crosstalk_topk 3
  run_variant topk K9 --crosstalk_topk 9
  run_variant topk K12 --crosstalk_topk 12
fi

if [[ "$GROUP" == "all" || "$GROUP" == "adapter" ]]; then
  run_variant adapter R8 --semantic_adapter_rank 8
  run_variant adapter R32 --semantic_adapter_rank 32
fi

"$PROJECT_DIR/.venv/bin/python" \
  "$PROJECT_DIR/code/summarize_parameter_sensitivity.py" \
  --project_root "$PROJECT_DIR" \
  --dataset "$DATASET" \
  --mode_suffix "$MODE_SUFFIX"

if "$PROJECT_DIR/.venv/bin/python" -c 'import matplotlib' >/dev/null 2>&1; then
  "$PROJECT_DIR/.venv/bin/python" \
    "$PROJECT_DIR/code/plot_parameter_sensitivity.py" \
    --project_root "$PROJECT_DIR" \
    --dataset "$DATASET" \
    --mode_suffix "$MODE_SUFFIX"
else
  echo "matplotlib is unavailable; CSV/JSON summaries were generated without a plot."
fi

echo "===== Parameter sensitivity suite completed for $DATASET ($MODE/$GROUP) ====="

