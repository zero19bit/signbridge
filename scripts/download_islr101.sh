#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data/islr101"
mkdir -p "$DATA"

if ! python -c "import gdown" >/dev/null 2>&1; then
  echo "gdown is missing. Activate the API virtualenv and run: pip install -r ml/requirements.txt" >&2
  exit 1
fi

echo "Downloading ISLR101 OpenPose train/test arrays from the dataset authors' linked Google Drive files..."
python -m gdown "https://drive.google.com/uc?id=1mqWgZJ7mJZEDyuK5lixC4g4ZUKa1ZKme" -O "$DATA/islr101_train.npy"
python -m gdown "https://drive.google.com/uc?id=1Q1Y1noTdG0pJSLecLqZnvt_fnNbs306I" -O "$DATA/islr101_test.npy"

BASE="https://raw.githubusercontent.com/HoseinRanjbar/ISLR101/main/data"
for FILE in islr101_train_label.npy islr101_test_label.npy; do
  curl -fL --retry 3 "$BASE/$FILE" -o "$DATA/$FILE"
done

echo "Checking downloaded array shapes..."
python - "$DATA" <<'PY'
import sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
for name in ("islr101_train.npy", "islr101_test.npy",
             "islr101_train_label.npy", "islr101_test_label.npy"):
    path = root / name
    if not path.exists() or path.stat().st_size == 0:
        raise SystemExit(f"Missing or empty file: {path}")
    arr = np.load(path, mmap_mode="r")
    print(f"{name}: shape={arr.shape}, dtype={arr.dtype}")
train = np.load(root / "islr101_train.npy", mmap_mode="r")
test = np.load(root / "islr101_test.npy", mmap_mode="r")
if train.ndim != 5 or test.ndim != 5 or train.shape[1] != 3 or test.shape[1] != 3 or train.shape[3] != 67 or test.shape[3] != 67:
    raise SystemExit("Unexpected ISLR101 pose layout; expected (N,3,T,67,1).")
print("ISLR101 data download and basic shape checks passed.")
PY
