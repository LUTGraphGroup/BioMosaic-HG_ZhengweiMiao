#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing .venv; run: bash setup_server.sh" >&2
  exit 1
fi

cd "$PROJECT_DIR/code"
"$PYTHON_BIN" - <<'PY'
import dgl
import numpy as np
import torch

from cold_start import VALID_COLD_START_MODES

assert VALID_COLD_START_MODES == ("cold_drug", "cold_disease")
assert np.__version__
assert torch.__version__
assert dgl.__version__
print("PyTorch:", torch.__version__)
print("DGL:", dgl.__version__)
print("GPU available:", torch.cuda.is_available())
PY
"$PYTHON_BIN" -m unittest -v test_cold_start_protocol.py
"$PYTHON_BIN" -m py_compile \
  cold_start.py hypergraph_data.py dataloader.py model_train.py main.py parse_args.py
echo "Cold-start smoke test: PASS"
