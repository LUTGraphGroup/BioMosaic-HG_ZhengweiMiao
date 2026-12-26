#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing .venv; run: bash setup_server.sh" >&2
  exit 1
fi

SEED="${BIOMOSAIC_SEED:-2027}"
DATASETS=(OpenBioLink PrimeKG BioKG)
MODES=(cold_drug cold_disease)

is_complete() {
  local summary_path="$1"
  local expected_mode="$2"
  "$PYTHON_BIN" - "$summary_path" "$expected_mode" <<'PY'
import json
import math
import os
import sys

path, expected_mode = sys.argv[1:]
if not os.path.isfile(path):
    raise SystemExit(1)
with open(path, encoding="utf-8") as handle:
    summary = json.load(handle)
if summary.get("dda_split_mode") != expected_mode:
    raise SystemExit(1)
if summary.get("selected_fold_ids") != [1, 2, 3, 4, 5]:
    raise SystemExit(1)
if len(summary.get("folds", [])) != 5:
    raise SystemExit(1)
primary = summary.get("preregistered_primary", {}).get("mean", {})
if not all(math.isfinite(float(primary[key])) for key in ("AUC", "AUPR")):
    raise SystemExit(1)
ranking = summary.get("cold_start_full_ranking") or {}
if ranking.get("fold_observations") != 5:
    raise SystemExit(1)
PY
}

for dataset in "${DATASETS[@]}"; do
  dataset_key="$(printf '%s' "$dataset" | tr '[:upper:]' '[:lower:]')"
  for mode in "${MODES[@]}"; do
    run_name="${dataset_key}_biomosaic_hg_${mode}_5fold_seed${SEED}"
    summary="$PROJECT_DIR/code/Logs_/BioMosaic-HG-Paper4.0/$dataset/$run_name/test_summary.json"
    if is_complete "$summary" "$mode"; then
      echo "===== Completed; skipping $dataset $mode ====="
      continue
    fi
    echo "===== Running $dataset $mode ====="
    bash "$PROJECT_DIR/run_cold_start.sh" "$dataset" "$mode"
  done
done

echo "===== BioMosaic-HG cold-start suite completed ====="
