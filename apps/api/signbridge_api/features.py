"""Shared 67-joint representation matching the ISLR101 OpenPose layout.

Node order: BODY_25, left hand (21), right hand (21).
Each node has x, y, confidence/visibility channels.
"""
from __future__ import annotations

import numpy as np

BODY_POINTS = 25
HAND_POINTS = 21
NUM_POINTS = BODY_POINTS + HAND_POINTS * 2
CHANNELS = 3
FEATURE_DIM = NUM_POINTS * CHANNELS
SEQ_LEN = 32

# OpenPose BODY_25 indices mapped from MediaPipe Pose's 33 landmarks.
# Indices: nose, neck, R shoulder/elbow/wrist, L shoulder/elbow/wrist,
# mid-hip, R hip/knee/ankle, L hip/knee/ankle, eyes, ears, toes, heels.
BODY25_MAP = (
    0,          # nose
    (11, 12),   # neck (midpoint of shoulders)
    12, 14, 16, # right shoulder, elbow, wrist
    11, 13, 15, # left shoulder, elbow, wrist
    (23, 24),   # mid hip
    24, 26, 28, # right hip, knee, ankle
    23, 25, 27, # left hip, knee, ankle
    5, 2, 8, 7, # right eye, left eye, right ear, left ear
    31, 31, 29, # left big toe, approximate small toe, heel
    32, 32, 30, # right big toe, approximate small toe, heel
)


def _get_point(points, index: int) -> np.ndarray:
    if index >= len(points):
        return np.zeros(3, dtype=np.float32)
    point = points[index]
    if isinstance(point, dict):
        return np.asarray([
            float(point.get("x", 0.0)),
            float(point.get("y", 0.0)),
            float(point.get("visibility", 1.0)),
        ], dtype=np.float32)
    values = np.asarray(point, dtype=np.float32).reshape(-1)
    result = np.zeros(3, dtype=np.float32)
    result[:min(3, len(values))] = values[:3]
    return result


def _mapped_body25(pose_points) -> np.ndarray:
    pose_points = pose_points or []
    output = []
    for item in BODY25_MAP:
        if isinstance(item, tuple):
            a, b = _get_point(pose_points, item[0]), _get_point(pose_points, item[1])
            output.append((a + b) / 2.0)
        else:
            output.append(_get_point(pose_points, item))
    return np.stack(output).astype(np.float32)


def _mapped_hand(hand_points) -> np.ndarray:
    output = np.zeros((HAND_POINTS, CHANNELS), dtype=np.float32)
    for i, point in enumerate((hand_points or [])[:HAND_POINTS]):
        if isinstance(point, dict):
            output[i] = (
                float(point.get("x", 0.0)),
                float(point.get("y", 0.0)),
                float(point.get("visibility", 1.0)),
            )
        else:
            values = np.asarray(point, dtype=np.float32).reshape(-1)
            output[i, :min(CHANNELS, len(values))] = values[:CHANNELS]
            if len(values) < 3:
                output[i, 2] = 1.0
    return output


def frame_to_vector(frame: dict) -> np.ndarray:
    """Convert one MediaPipe frame into the 67x3 ISLR101 joint layout."""
    body = _mapped_body25(frame.get("pose"))
    left = _mapped_hand(frame.get("left_hand"))
    right = _mapped_hand(frame.get("right_hand"))
    return np.concatenate([body, left, right], axis=0).reshape(-1).astype(np.float32)


def resample_sequence(sequence: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Linearly resample a (time, 201) sequence to a fixed frame count."""
    values = np.asarray(sequence, dtype=np.float32)
    if values.ndim == 3:
        values = values.reshape(values.shape[0], -1)
    if values.ndim != 2 or values.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected (time, {FEATURE_DIM}) features, got {values.shape}")
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    active = np.any(np.abs(values) > 1e-8, axis=1)
    if active.any():
        values = values[active]
    if len(values) == 0:
        return np.zeros((seq_len, FEATURE_DIM), dtype=np.float32)
    if len(values) == 1:
        return np.repeat(values, seq_len, axis=0)
    positions = np.linspace(0, len(values) - 1, seq_len)
    lo = np.floor(positions).astype(int)
    hi = np.ceil(positions).astype(int)
    alpha = (positions - lo)[:, None]
    return (values[lo] * (1.0 - alpha) + values[hi] * alpha).astype(np.float32)


def resample_frames(frames: list[dict], seq_len: int = SEQ_LEN) -> np.ndarray:
    if not frames:
        return np.zeros((seq_len, FEATURE_DIM), dtype=np.float32)
    vectors = np.stack([frame_to_vector(frame) for frame in frames])
    return resample_sequence(vectors, seq_len)
