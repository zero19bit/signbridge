"""Shared fixed-width feature representation for browser landmarks."""
from __future__ import annotations
import numpy as np

HAND_POINTS = 21
POSE_POINTS = 33
FEATURE_DIM = HAND_POINTS * 3 * 2 + POSE_POINTS * 4
SEQ_LEN = 32

def _points_to_array(points, count: int, include_visibility: bool = False) -> np.ndarray:
    width = 4 if include_visibility else 3
    out = np.zeros((count, width), dtype=np.float32)
    for i, point in enumerate((points or [])[:count]):
        if isinstance(point, dict):
            out[i, 0] = float(point.get("x", 0.0))
            out[i, 1] = float(point.get("y", 0.0))
            out[i, 2] = float(point.get("z", 0.0))
            if include_visibility:
                out[i, 3] = float(point.get("visibility", 1.0))
        else:
            out[i, :min(width, len(point))] = point[:width]
    return out

def frame_to_vector(frame: dict) -> np.ndarray:
    left = _points_to_array(frame.get("left_hand"), HAND_POINTS)
    right = _points_to_array(frame.get("right_hand"), HAND_POINTS)
    pose = _points_to_array(frame.get("pose"), POSE_POINTS, include_visibility=True)
    return np.concatenate([left.reshape(-1), right.reshape(-1), pose.reshape(-1)]).astype(np.float32)

def resample_frames(frames: list[dict], seq_len: int = SEQ_LEN) -> np.ndarray:
    if not frames:
        return np.zeros((seq_len, FEATURE_DIM), dtype=np.float32)
    vectors = np.stack([frame_to_vector(frame) for frame in frames])
    if len(vectors) == 1:
        return np.repeat(vectors, seq_len, axis=0)
    positions = np.linspace(0, len(vectors) - 1, seq_len)
    lo = np.floor(positions).astype(int)
    hi = np.ceil(positions).astype(int)
    alpha = (positions - lo)[:, None]
    return (vectors[lo] * (1 - alpha) + vectors[hi] * alpha).astype(np.float32)
