"""Derived points: 33 MediaPipe landmarks -> 41-point skeleton.

    pelvis_center  midpoint of left_hip / right_hip
    neck_base      midpoint of left_shoulder / right_shoulder
    lumbar         spine curve at 25 % (pelvis_center -> neck_base)
    mid_spine      ... at 50 %
    thoracic       ... at 75 %
                   The spine curve is CALCULATED from the hips and shoulders: it leaves the
                   pelvis square to the hip line and reaches the neck square to the shoulder
                   line (a cubic Hermite curve). Upright with level hips and shoulders gives a
                   straight spine; a side bend or hip shift gives a C-curve.
    head_center    skull centre: midpoint of the ears when both are visible, otherwise the
                   mean of the visible nose / ears
    neck_top       top of the neck: from neck_base, 0.3 x shoulder width along the torso's
                   "up" direction (square to the shoulder line). It follows the shoulders,
                   NOT the head, so tilting or turning only the head leaves the neck still
                   and moves only head_center / face_center.
    face_center    mean of the visible nose, eyes and mouth corners (shows where the face
                   points relative to head_center)

LIMITATION: MediaPipe Pose has no landmarks on the back or neck. The spine curve is
estimated from the hip and shoulder lines (side-to-side bending in the camera image);
forward rounding / arching of the back and neck curvature are not measured. Whole-trunk
lean, side bend and head tilt relative to the shoulders are real signal.

Coordinates must use one unit on both axes (intake.to_metric_xy) because neck_top is
placed with a perpendicular. Visibility of a derived point: midpoints / spine / neck_top
take the LOWER visibility of their sources; head_center and face_center take the highest
visibility among the points used.
"""
import numpy as np

from core.pose.landmarks import DERIVED_POINTS, POSE_INDEX, POSE_LANDMARKS

SKELETON_POINTS = POSE_LANDMARKS + DERIVED_POINTS
SKELETON_INDEX = {name: i for i, name in enumerate(SKELETON_POINTS)}
N_SKELETON = len(SKELETON_POINTS)

SPINE_IS_INTERPOLATED = True      # estimated from hips + shoulders, not tracked vertebrae
SPINE_NOTE = ("Spine curve is estimated from the hip and shoulder lines (side bending only); "
              "forward rounding of the back is not measured.")
SPINE_FRACTIONS = {"lumbar": 0.25, "mid_spine": 0.50, "thoracic": 0.75}
NECK_LENGTH_SHOULDER_RATIO = 0.3

_HEAD_FALLBACK = [POSE_INDEX[n] for n in ("nose", "left_ear", "right_ear")]
_FACE = [POSE_INDEX[n] for n in ("nose", "left_eye", "right_eye", "mouth_left", "mouth_right")]


def _midpoint(pose: np.ndarray, a: str, b: str) -> np.ndarray:
    pa, pb = pose[..., POSE_INDEX[a], :], pose[..., POSE_INDEX[b], :]
    out = (pa + pb) / 2.0
    out[..., 3] = np.minimum(pa[..., 3], pb[..., 3])
    return out


def _visible_mean(pose: np.ndarray, idx, min_visibility: float) -> np.ndarray:
    """Mean of the points in idx that are visible enough (all of them if none is);
    visibility = highest among the points used."""
    src = pose[..., idx, :]                               # (..., k, 4)
    vis = src[..., 3]
    use = vis >= min_visibility
    use = use | ~use.any(axis=-1, keepdims=True)
    w = use.astype(float)
    with np.errstate(invalid="ignore"):
        xyz = (src[..., :3] * w[..., None]).sum(axis=-2) / w.sum(axis=-1, keepdims=True)
        v = np.where(use, vis, -np.inf).max(axis=-1)
    out = np.concatenate([xyz, v[..., None]], axis=-1)
    out[np.isnan(src[..., 0]).any(axis=-1)] = np.nan      # a missing frame stays missing
    return out


def _head_center(pose: np.ndarray, min_visibility: float) -> np.ndarray:
    ears = _midpoint(pose, "left_ear", "right_ear")
    both = ears[..., 3] >= min_visibility
    fallback = _visible_mean(pose, _HEAD_FALLBACK, min_visibility)
    return np.where(both[..., None], ears, fallback)


def _up(pose: np.ndarray, left: str, right: str):
    """Unit vector square to the line left->right, pointing up (image y < 0), and the
    line's length. x, y only."""
    s = pose[..., POSE_INDEX[right], :2] - pose[..., POSE_INDEX[left], :2]
    width = np.linalg.norm(s, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        up = np.stack([s[..., 1], -s[..., 0]], axis=-1) / width
    up = np.where(up[..., 1:2] > 0, -up, up)              # image y points down: "up" has y < 0
    return up, width


def spine_point(pelvis: np.ndarray, neck: np.ndarray, up_hips: np.ndarray, up_shoulders: np.ndarray,
                t: float) -> np.ndarray:
    """Point at fraction t of the spine curve (cubic Hermite). The curve leaves the pelvis
    along up_hips and reaches the neck along up_shoulders; tangent length = pelvis-neck
    distance, so with both tangents along the chord the curve is the straight line."""
    p0, p1 = pelvis[..., :2], neck[..., :2]
    length = np.linalg.norm(p1 - p0, axis=-1, keepdims=True)
    m0, m1 = up_hips * length, up_shoulders * length
    h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
    h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    out = pelvis + (neck - pelvis) * t                    # z and visibility interpolate linearly
    out[..., :2] = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
    out[..., 3] = np.minimum(pelvis[..., 3], neck[..., 3])
    return out


def _neck_top(pose: np.ndarray, neck: np.ndarray) -> np.ndarray:
    ls, rs = pose[..., POSE_INDEX["left_shoulder"], :], pose[..., POSE_INDEX["right_shoulder"], :]
    up, width = _up(pose, "left_shoulder", "right_shoulder")   # square to the shoulder line
    out = np.array(neck, copy=True)
    out[..., :2] = neck[..., :2] + up * width * NECK_LENGTH_SHOULDER_RATIO
    out[..., 3] = np.minimum(ls[..., 3], rs[..., 3])
    out[(width[..., 0] < 1e-9)] = np.nan
    return out


def build_skeleton(pose: np.ndarray, min_visibility: float = 0.5) -> np.ndarray:
    """(..., 33, 4) patient-side pose -> (..., 41, 4) skeleton (the 33 + DERIVED_POINTS).
    Pure: the input is not modified. min_visibility decides which face points place the
    head and face centres."""
    pose = np.asarray(pose, dtype=float)
    pelvis = _midpoint(pose, "left_hip", "right_hip")
    neck = _midpoint(pose, "left_shoulder", "right_shoulder")
    derived = {"pelvis_center": pelvis, "neck_base": neck,
               "head_center": _head_center(pose, min_visibility),
               "neck_top": _neck_top(pose, neck),
               "face_center": _visible_mean(pose, _FACE, min_visibility)}
    up_hips, _ = _up(pose, "left_hip", "right_hip")
    up_shoulders, _ = _up(pose, "left_shoulder", "right_shoulder")
    for name, t in SPINE_FRACTIONS.items():
        derived[name] = spine_point(pelvis, neck, up_hips, up_shoulders, t)
    extra = np.stack([derived[n] for n in DERIVED_POINTS], axis=-2)
    return np.concatenate([pose, extra], axis=-2)
