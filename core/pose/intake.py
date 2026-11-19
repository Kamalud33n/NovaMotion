"""Landmark intake: MediaPipe output / stored recordings -> one plain array layout.

Layout everywhere in core: float64 array of shape (..., 33, 4) = x, y, z, visibility,
indexed by core.pose.landmarks.POSE_LANDMARKS. Leading dimensions are free, so the
same functions handle one live frame (33, 4) or a whole recording (N, 33, 4).

Two conversions happen here, nowhere else:
  * patient sides  - the live pipeline mirrors the frame before inference, so MediaPipe's
                     left_* is the patient's right. to_patient_sides() swaps the pairs so
                     index POSE_INDEX["left_knee"] is the patient's real left knee.
  * aspect ratio   - image x / y are fractions of width / height. to_metric_xy() scales x
                     by width/height so both axes use the same unit (needed for angles).
Missing frames (no person) are NaN rows; they stay NaN through every function.
"""
from typing import Any, Optional, Sequence

import numpy as np

from core.pose.landmarks import POSE_INDEX, POSE_LANDMARKS, mediapipe_name

N_POSE = len(POSE_LANDMARKS)

# index permutation that swaps every left_*/right_* pair (an involution)
SIDE_SWAP = np.array([POSE_INDEX[mediapipe_name(n, mirrored=True)] for n in POSE_LANDMARKS], dtype=int)


def from_landmarks(landmarks: Optional[Sequence[Any]]) -> np.ndarray:
    """MediaPipe landmark list (objects with .x .y .z .visibility) -> (33, 4) array.
    None (no person) -> all-NaN array. Works for pose_landmarks.landmark and
    pose_world_landmarks.landmark alike."""
    out = np.full((N_POSE, 4), np.nan)
    if landmarks is None:
        return out
    if len(landmarks) != N_POSE:
        raise ValueError(f"expected {N_POSE} landmarks, got {len(landmarks)}")
    for i, p in enumerate(landmarks):
        out[i] = (p.x, p.y, p.z, getattr(p, "visibility", 1.0))
    return out


def as_pose_array(arr: Any) -> np.ndarray:
    """Validate / convert a stored pose array (..., 33, 4) (e.g. a recording's float16
    'pose') to float64. A (..., 33, 3) array gets visibility 1."""
    a = np.asarray(arr, dtype=float)
    if a.ndim < 2 or a.shape[-2] != N_POSE or a.shape[-1] not in (3, 4):
        raise ValueError(f"expected (..., {N_POSE}, 3|4), got {a.shape}")
    if a.shape[-1] == 3:
        a = np.concatenate([a, np.ones(a.shape[:-1] + (1,))], axis=-1)
    return a


def to_patient_sides(pose: np.ndarray, mirrored: bool = True) -> np.ndarray:
    """Reorder so left_*/right_* indices are the PATIENT'S sides. mirrored=True for
    frames flipped before inference (the live pipeline and every recording whose
    meta capture.pose_names_swapped is true)."""
    return pose[..., SIDE_SWAP, :] if mirrored else pose


def to_metric_xy(pose: np.ndarray, width: float, height: float) -> np.ndarray:
    """Scale image coordinates so x, y (and MediaPipe's z, which uses the x scale) share
    one unit: frame height. Visibility is untouched. Returns a new array."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    out = np.array(pose, dtype=float, copy=True)
    aspect = width / height
    out[..., 0] *= aspect
    out[..., 2] *= aspect
    return out
