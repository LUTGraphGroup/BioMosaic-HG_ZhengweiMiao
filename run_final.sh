#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "Usage: bash run_final.sh {OpenBioLink|PrimeKG|BioKG} [extra args...]" >&2
  exit 2
fi

DATASET="$1"
shift
case "$DATASET" in
  OpenBioLink) exec bash "$PROJECT_DIR/run_final_OpenBioLink.sh" "$@" ;;
  PrimeKG) exec bash "$PROJECT_DIR/run_final_PrimeKG.sh" "$@" ;;
  BioKG) exec bash "$PROJECT_DIR/run_final_BioKG.sh" "$@" ;;
  *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac

