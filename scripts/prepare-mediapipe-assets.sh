#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WEB="$ROOT/apps/web"
mkdir -p "$WEB/public/mediapipe/wasm" "$WEB/public/models"
cp -R "$WEB/node_modules/@mediapipe/tasks-vision/wasm/." "$WEB/public/mediapipe/wasm/"
curl -fL --retry 3 "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -o "$WEB/public/models/hand_landmarker.task"
curl -fL --retry 3 "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task" -o "$WEB/public/models/pose_landmarker_lite.task"
echo "MediaPipe assets installed locally."
