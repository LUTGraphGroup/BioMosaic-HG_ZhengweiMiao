#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-600}"
export PIP_RETRIES="${PIP_RETRIES:-20}"
export PIP_RESUME_RETRIES="${PIP_RESUME_RETRIES:-20}"
export OMP_NUM_THREADS="${BIOMOSAIC_OMP_THREADS:-4}"
export DGLBACKEND=pytorch

# A stale or interrupted wheel installation can leave an importable but empty
# torch namespace.  Reuse a verified environment; rebuild only when its core
# imports are absent or incomplete.
if [[ -x .venv/bin/python ]] && .venv/bin/python - <<'PY' >/dev/null 2>&1
import torch
import dgl
import numpy
import pandas
import psutil
import pydantic
import scipy
import sklearn
import tensorboard
import torchdata
import yaml
raise SystemExit(
    0 if hasattr(torch, "__version__") and hasattr(torch, "cuda") else 1)
PY
then
  echo "Existing project .venv is complete; skipping dependency download"
  exit 0
fi

BASE_PYTHON=""
for candidate in \
  /root/miniconda3/bin/python3 \
  /root/miniconda3/bin/python \
  /usr/local/bin/python3 \
  /usr/bin/python3; do
  if [[ -x "$candidate" ]] && "$candidate" -c \
      'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' \
      >/dev/null 2>&1; then
    BASE_PYTHON="$candidate"
    break
  fi
done
if [[ -z "$BASE_PYTHON" ]]; then
  echo "A system Python >=3.12 outside .venv is required" >&2
  exit 1
fi
"$BASE_PYTHON" -m venv --clear .venv
source .venv/bin/activate

PYPI_MIRROR="${PYPI_MIRROR:-http://mirrors.aliyun.com/pypi/simple}"
PYPI_HOST="${PYPI_HOST:-mirrors.aliyun.com}"

python -m pip install --index-url "$PYPI_MIRROR" \
  --trusted-host "$PYPI_HOST" --upgrade \
  pip==25.1.1 setuptools==75.8.2 packaging==24.2

# The PyTorch wheel index does not mirror every ordinary Python dependency.
# Install those small dependencies first so its resolver cannot backtrack on
# Jinja2/MarkupSafe, then install the exact CUDA build required by DGL.
python -m pip install --index-url "$PYPI_MIRROR" \
  --trusted-host "$PYPI_HOST" \
  filelock typing-extensions "sympy<1.13" networkx \
  "jinja2==3.1.4" "MarkupSafe>=2.1" fsspec
python -m pip install \
  torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121

# DGL declares torch>=2. Installing it with dependencies enabled can silently
# replace the pinned runtime with a newer, GraphBolt-incompatible PyTorch.
python -m pip install --no-deps "dgl==2.2.1+cu121" \
  -f https://data.dgl.ai/wheels/torch-2.3/cu121/repo.html
python -m pip install --index-url "$PYPI_MIRROR" \
  --trusted-host "$PYPI_HOST" -r requirements-base.txt
python -m pip check

export DGLBACKEND=pytorch
python - <<'PY'
import torch
if not hasattr(torch, "__version__") or not hasattr(torch, "cuda"):
    raise RuntimeError("PyTorch installation is incomplete")
if not torch.__version__.startswith("2.3.0") or torch.version.cuda != "12.1":
    raise RuntimeError(
        "Expected PyTorch 2.3.0+cu121, got {} (CUDA {})".format(
            torch.__version__, torch.version.cuda))
import dgl
import psutil
import pydantic
import torchdata
if not torch.cuda.is_available():
    raise RuntimeError("A CUDA GPU is required for the formal experiments")
print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("DGL:", dgl.__version__)
print("torchdata:", torchdata.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
PY
