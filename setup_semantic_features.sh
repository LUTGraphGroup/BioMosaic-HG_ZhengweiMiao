#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing .venv; run: bash setup_server.sh" >&2
  exit 1
fi

"$PYTHON_BIN" -m pip install -r "$PROJECT_DIR/requirements-features.txt"
# 0.1.4 is the last release compatible with torch 2.3/NumPy 1.x, but its
# package metadata requests pandas<2, which cannot be built on Python 3.12.
# All runtime dependencies used by UniMolRepr are pinned above, so bypass only
# that obsolete transitive constraint.
"$PYTHON_BIN" -m pip install \
  --no-deps --no-build-isolation unimol-tools==0.1.4
"$PYTHON_BIN" - <<'PY'
import dgl
import numpy
import torch
import transformers
import unimol_tools

if not torch.__version__.startswith("2.3."):
    raise RuntimeError("Semantic setup changed the tested PyTorch 2.3 stack")
if int(numpy.__version__.split(".", 1)[0]) >= 2:
    raise RuntimeError("Semantic setup changed the tested NumPy 1.x stack")
print("Semantic feature dependencies: OK")
print("PyTorch:", torch.__version__, "DGL:", dgl.__version__)
print("NumPy:", numpy.__version__, "Transformers:", transformers.__version__)
PY
