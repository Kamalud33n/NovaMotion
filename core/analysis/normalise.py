"""Body-size / camera-distance normalisation for comparing two people (Me vs Baseline).

    origin = pelvis centre (midpoint of the hips)
    scale  = torso length (pelvis centre -> neck base), so the torso is always 1 unit long

When the hips are not visible (camera too close: common in the recordings), MediaPipe only
guesses them, so the pelvis is placed 1.25 shoulder widths below the neck base instead and
the scale is that same length. static/stickfigure.js normalisedMapper uses the same rule.

Input: (..., 33, 4) PATIENT-side pose in one unit on x and y (intake.to_metric_xy), visibility
in column 3. Rotation is not removed: a lean stays a lean.
"""
import numpy as np

from core.pose.landmarks import POSE_INDEX

TORSO_PER_SHOULDER_WIDTH = 1.25

_LH, _RH = POSE_INDEX["left_hip"], POSE_INDEX["right_hip"]
_LS, _RS = POSE_INDEX["left_shoulder"], POSE_INDEX["right_shoulder"]


def normalise_pose(pose, min_visibility: float = 0.5) -> np.ndarray:
    """Returns a new (..., 33, 4) array: x, y, z relative to the pelvis in torso lengths;
    visibility unchanged. Frames without shoulders become NaN."""
    p = np.asarray(pose, dtype=float)
    pelvis = (p[..., _LH, :3] + p[..., _RH, :3]) / 2
    neck = (p[..., _LS, :3] + p[..., _RS, :3]) / 2
    hips_ok = np.minimum(p[..., _LH, 3], p[..., _RH, 3]) >= min_visibility
    torso = np.linalg.norm(neck[..., :2] - pelvis[..., :2], axis=-1)
    sw = np.linalg.norm(p[..., _LS, :2] - p[..., _RS, :2], axis=-1)
    fallback = sw * TORSO_PER_SHOULDER_WIDTH
    scale = np.where(hips_ok & (torso > 1e-9), torso, fallback)
    origin = np.where(hips_ok[..., None], pelvis, neck + np.stack(
        [np.zeros_like(fallback), fallback, np.zeros_like(fallback)], axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        xyz = (p[..., :3] - origin[..., None, :]) / scale[..., None, None]
    xyz = np.where((scale > 1e-9)[..., None, None], xyz, np.nan)
    return np.concatenate([xyz, p[..., 3:4]], axis=-1)
