#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
RESULT_DIR="${1:-$PROJECT_DIR/code/Logs_/BioMosaic-HG-Paper4.0/PrimeKG/primekg_biomosaic_hg_L4_K9_R8_earlystop10_10fold_seed2027}"
if [[ "$RESULT_DIR" != /* ]]; then
  RESULT_DIR="$PROJECT_DIR/$RESULT_DIR"
fi
OUTPUT_DIR="${2:-$RESULT_DIR/case_study_primekg}"
if [[ "$OUTPUT_DIR" != /* ]]; then
  OUTPUT_DIR="$PROJECT_DIR/$OUTPUT_DIR"
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing environment: $PYTHON_BIN" >&2
  echo "Run: bash setup_server.sh" >&2
  exit 1
fi
if [[ ! -d "$RESULT_DIR" ]]; then
  echo "Result directory not found: $RESULT_DIR" >&2
  exit 1
fi

cd "$PROJECT_DIR/code"
export DGLBACKEND=pytorch
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

exec "$PYTHON_BIN" -u case_study.py \
  --case-result-dir "$RESULT_DIR" \
  --case-output-dir "$OUTPUT_DIR" \
  --case-top-k 20 \
  --case-plot-k 8 \
  "${@:3}"
