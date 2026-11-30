#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Reuse the virtual environment created for the FastAPI app, if it exists.
if [[ -z "${VIRTUAL_ENV:-}" && -f "$ROOT/apps/api/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/apps/api/.venv/bin/activate"
fi

PYTHON_BIN="${PYTHON:-python}"

if ! "$PYTHON_BIN" -c "import numpy, torch, gdown" >/dev/null 2>&1; then
  echo "Training dependencies are missing."
  echo "Run once: pip install -r ml/requirements.txt"
  exit 1
fi

DATA="$ROOT/data/islr101"
REQUIRED=(
  "$DATA/islr101_train.npy"
  "$DATA/islr101_train_label.npy"
  "$DATA/islr101_test.npy"
  "$DATA/islr101_test_label.npy"
)

missing=0
for file in "${REQUIRED[@]}"; do
  if [[ ! -s "$file" ]]; then
    missing=1
    break
  fi
done

if [[ "$missing" -eq 1 ]]; then
  bash "$ROOT/scripts/download_islr101.sh"
fi

echo "Starting ISLR101 training..."
"$PYTHON_BIN" -m ml.signbridge_ml.train \
  --source islr101 \
  --epochs "${EPOCHS:-30}" \
  --batch-size "${BATCH_SIZE:-32}"

echo
echo "Training finished. Model checkpoint:"
echo "  $ROOT/ml/models/signbridge.pt"
echo
echo "Restart the FastAPI server to load the new model."
