#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ -z "${VIRTUAL_ENV:-}" && -f "$ROOT/apps/api/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/apps/api/.venv/bin/activate"
fi

PYTHON_BIN="${PYTHON:-python}"
SAMPLES="$ROOT/data/samples.jsonl"
MODEL="$ROOT/ml/models/signbridge.pt"
BACKUP="$ROOT/ml/models/signbridge_islr101_backup.pt"

if [[ ! -s "$SAMPLES" ]]; then
  echo "No local samples found: $SAMPLES"
  echo "Open the web app, enable the camera, and record consented examples first."
  exit 1
fi

"$PYTHON_BIN" - "$SAMPLES" <<'PY'
import collections
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
counts = collections.Counter()
with path.open(encoding="utf-8") as handle:
    for line in handle:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("consent") and row.get("frames"):
            counts[str(row.get("label", "")).strip()] += 1

counts = +counts
print("Consented local training samples:")
for label, count in sorted(counts.items()):
    print(f"  {label}: {count}")

if len(counts) < 2:
    raise SystemExit("At least 2 different sign labels are required.")
if min(counts.values()) < 3:
    raise SystemExit("At least 3 samples per label are required. Aim for 10-15 per label.")
if min(counts.values()) < 10:
    print("WARNING: Some labels have fewer than 10 samples; expect unstable predictions.")
PY

mkdir -p "$ROOT/ml/models"
if [[ -s "$MODEL" && ! -s "$BACKUP" ]]; then
  cp "$MODEL" "$BACKUP"
  echo "Backed up current ISLR101 model to: $BACKUP"
fi

echo "Training a camera-matched local vocabulary model..."
"$PYTHON_BIN" -m ml.signbridge_ml.train \
  --source local \
  --epochs "${EPOCHS:-60}" \
  --batch-size "${BATCH_SIZE:-16}" \
  --patience "${PATIENCE:-10}" \
  --validation-fraction "${VALIDATION_FRACTION:-0.2}" \
  --output "$MODEL"

echo
echo "Local model saved to: $MODEL"
echo "Restart FastAPI to load it."
