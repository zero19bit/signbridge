#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WEB="$ROOT/apps/web"
ROOT_VISION="$ROOT/node_modules/@mediapipe/tasks-vision"
WORKSPACE_VISION="$WEB/node_modules/@mediapipe/tasks-vision"

if [ -d "$ROOT_VISION/wasm" ]; then
  VISION_DIR="$ROOT_VISION/wasm"
elif [ -d "$WORKSPACE_VISION/wasm" ]; then
  VISION_DIR="$WORKSPACE_VISION/wasm"
else
  echo "MediaPipe package not found. Run 'npm install --include=dev' from the repository root." >&2
  exit 1
fi

mkdir -p "$WEB/public/mediapipe/wasm" "$WEB/public/models"
cp -R "$VISION_DIR/." "$WEB/public/mediapipe/wasm/"

curl -fL --retry 3 "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -o "$WEB/public/models/hand_landmarker.task"
curl -fL --retry 3 "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task" -o "$WEB/public/models/pose_landmarker_lite.task"

echo "MediaPipe WASM and model assets installed in apps/web/public."
