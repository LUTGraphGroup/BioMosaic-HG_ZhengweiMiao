#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
DATASET="${1:-all}"
if [[ $# -ge 1 ]]; then shift; fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing .venv; run: bash setup_server.sh" >&2
  exit 1
fi

cd "$PROJECT_DIR/code"
exec "$PYTHON_BIN" -u build_semantic_features.py \
  --stage all --dataset "$DATASET" --data_root ../data \
  --cache_root ../feature_cache --device auto "$@"
