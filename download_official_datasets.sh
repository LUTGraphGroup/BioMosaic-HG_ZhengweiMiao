#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing .venv; run: bash setup_server.sh" >&2
  exit 1
fi

"$PYTHON_BIN" -m pip install -r "$PROJECT_DIR/requirements-download.txt"
GDOWN_BIN="$PROJECT_DIR/.venv/bin/gdown"
if [[ ! -x "$GDOWN_BIN" ]]; then
  echo "gdown was not installed into the project environment" >&2
  exit 1
fi
mkdir -p "$PROJECT_DIR/downloads"

download_folder() {
  local dataset="$1"
  local url="$2"
  local output="$PROJECT_DIR/downloads/$dataset"
  if [[ -d "$output" ]] && find "$output" -type f -print -quit | grep -q .; then
    echo "Keeping existing download: $output"
    return
  fi
  "$GDOWN_BIN" "$url" -O "$output" --folder
}

download_folder OpenBioLink \
  "https://drive.google.com/drive/folders/1K7yE0mgQOZsKCcDM-k_rYZFYmKmxWbrZ"
download_folder PrimeKG \
  "https://drive.google.com/drive/folders/1jqJGuecCuvgi-0gNtQuPNv2HyXt-rFjO"
download_folder BioKG \
  "https://drive.google.com/drive/folders/1lVFo0o2dTV8FH6uhd73-x9RTOgLU-buL"

cd "$PROJECT_DIR/code"
"$PYTHON_BIN" prepare_official_datasets.py \
  --source_root ../downloads --data_root ../data
"$PYTHON_BIN" validate_paper_datasets.py --data_root ../data
