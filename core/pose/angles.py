"""Joint angles from a 41-point skeleton (core.pose.derived.build_skeleton).

All functions are pure and vectorised: a skeleton of shape (..., 39, 4) gives angle
arrays of shape (...). NaN means "not measurable": missing frame, a point below the
visibility threshold, or a degenerate (zero-length) segment. (The old live code
returned 0 degrees for a zero-length segment; NaN avoids a fake reading.)

Coordinates must share one unit on every axis: use intake.to_metric_xy() on image
landmarks first, or pass world landmarks (metres).

Two families:
  * STANDARD_ANGLES - a fixed, exercise-agnostic catalogue (19 angles). Together with
    the 41 skeleton points that is 60 tracked values. This is an approximation built
    from MediaPipe's 33 landmarks, not a dense body model.
  * config_joint_angles() - the joints an exercise config declares.
"""
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from core.pose.derived import N_SKELETON, SKELETON_INDEX
from core.pose.rom import angle_to_rom_array

_PLANE_DIMS = {"image_2d": 2, "image_3d": 3, "world_3d": 3}
# image / MediaPipe world coordinates both have y pointing DOWN, so "up" is -y
_REFERENCE = {"vertical": np.array([0.0, -1.0, 0.0]), "horizontal": np.array([1.0, 0.0, 0.0])}


@dataclass(frozen=True)
class AngleDef:
    name: str
    points: Tuple[str, ...]
    reference: Optional[str] = None     # for 2-point segments: "vertical" | "horizontal"


def _bilateral(joint: str, a: str, b: str, c: str):
    return [AngleDef(f"{s}_{joint}", (f"{s}_{a}", f"{s}_{b}", f"{s}_{c}")) for s in ("left", "right")]


STANDARD_ANGLES: Tuple[AngleDef, ...] = tuple(
    _bilateral("elbow", "shoulder", "elbow", "wrist")
    + _bilateral("shoulder", "hip", "shoulder", "elbow")
    + _bilateral("hip", "shoulder", "hip", "knee")
    + _bilateral("knee", "hip", "knee", "ankle")
    + _bilateral("ankle", "knee", "ankle", "foot_index")
    + _bilateral("wrist", "elbow", "wrist", "index")
    + [
        AngleDef("trunk_lean", ("pelvis_center", "neck_base"), "vertical"),
        AngleDef("neck_lean", ("neck_base", "head_center"), "vertical"),
        AngleDef("shoulder_tilt", ("left_shoulder", "right_shoulder"), "horizontal"),
        AngleDef("pelvis_tilt", ("left_hip", "right_hip"), "horizontal"),
        AngleDef("head_tilt", ("left_ear", "right_ear"), "horizontal"),
        # head relative to the body: 180 = head in line with the neck; smaller = head bent
        AngleDef("head_neck", ("neck_base", "neck_top", "head_center")),
        # ear line vs shoulder line: sideways head tilt that ignores trunk lean (0 = level)
        AngleDef("head_side_tilt", ("left_ear", "right_ear", "left_shoulder", "right_shoulder")),
    ]
)
TRACKED_VALUE_COUNT = N_SKELETON + len(STANDARD_ANGLES)


def _vec_angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    nu, nv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.einsum("...i,...i->...", u, v) / (nu * nv)
        out = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return np.where((nu > 1e-12) & (nv > 1e-12), out, np.nan)


def compute_angle(skel: np.ndarray, points: Sequence[str], reference: Optional[str] = None,
                  dims: int = 2, min_visibility: float = 0.0) -> np.ndarray:
    """3 points: angle at the middle one (0..180).
    2 points: tilt of the segment p0->p1 against the reference axis; 'vertical' gives
    0 for upright and grows with lean (0..180), 'horizontal' gives 0 for level in either
    direction (0..90). Direction (left/right) is not kept.
    4 points: angle between line p0-p1 and line p2-p3, folded to 0..90."""
    if dims not in (2, 3):
        raise ValueError("dims must be 2 or 3")
    skel = np.asarray(skel, dtype=float)
    if skel.shape[-2] != N_SKELETON:
        raise ValueError(f"expected a ({N_SKELETON}, 4) skeleton, got {skel.shape}")
    idx = [SKELETON_INDEX[p] for p in points]
    pts = skel[..., idx, :]
    xyz, vis = pts[..., :dims], pts[..., 3]
    if len(idx) == 3:
        ang = _vec_angle(xyz[..., 0, :] - xyz[..., 1, :], xyz[..., 2, :] - xyz[..., 1, :])
    elif len(idx) == 2:
        if reference not in _REFERENCE:
            raise ValueError("a 2-point angle needs reference 'vertical' or 'horizontal'")
        seg = xyz[..., 1, :] - xyz[..., 0, :]
        ang = _vec_angle(seg, np.broadcast_to(_REFERENCE[reference][:dims], seg.shape))
        if reference == "horizontal":
            ang = np.minimum(ang, 180.0 - ang)
    elif len(idx) == 4:
        # angle between line p0-p1 and line p2-p3, folded to 0..90 (direction-free)
        ang = _vec_angle(xyz[..., 1, :] - xyz[..., 0, :], xyz[..., 3, :] - xyz[..., 2, :])
        ang = np.minimum(ang, 180.0 - ang)
    else:
        raise ValueError("an angle needs 2, 3 or 4 points")
    if min_visibility > 0:
        ang = np.where((vis >= min_visibility).all(axis=-1), ang, np.nan)
    return ang


def standard_angles(skel: np.ndarray, dims: int = 2, min_visibility: float = 0.5) -> Dict[str, np.ndarray]:
    return {a.name: compute_angle(skel, a.points, a.reference, dims, min_visibility) for a in STANDARD_ANGLES}


def _joint_sides(joint: Dict[str, Any], side: str):
    pts = joint["points"]
    if "center" in pts:
        return [("center", pts["center"])]
    wanted = ("left", "right") if side == "both" else (side,)
    return [(s, pts[s]) for s in wanted if s in pts]


def config_joint_angles(skel: np.ndarray, cfg: Dict[str, Any], side: str = "both",
                        min_visibility: float = 0.0,
                        world_skel: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Angles of the joints an exercise config declares, keyed "<side>_<joint id>"
    ("<joint id>" for center joints). side: the patient's 'left' | 'right' | 'both'.
    skel holds aspect-corrected image coordinates; world_3d joints read world_skel."""
    if cfg["tracker"] != "pose":
        raise ValueError(f"{cfg['id']}: tracker {cfg['tracker']!r} is not a pose skeleton")
    if side not in ("left", "right", "both"):
        raise ValueError(f"side must be left/right/both, got {side!r}")
    out: Dict[str, np.ndarray] = {}
    for joint in cfg["joints"]:
        plane = joint.get("plane", "image_2d")
        src = skel
        if plane == "world_3d":
            if world_skel is None:
                raise ValueError(f"{cfg['id']}/{joint['id']}: world_3d joint needs world_skel")
            src = world_skel
        for s, pts in _joint_sides(joint, side):
            key = joint["id"] if s == "center" else f"{s}_{joint['id']}"
            out[key] = compute_angle(src, pts, joint.get("reference"), _PLANE_DIMS[plane], min_visibility)
    return out


def primary_rom(angles: Dict[str, np.ndarray], cfg: Dict[str, Any], side: str = "both") -> np.ndarray:
    """The rep-detection signal: raw angles of every primary joint (on the chosen sides)
    are averaged, ignoring NaN, then turned into ROM with the primaries' shared "rom"
    block - the same order of operations as services/metrics.compute_primary_angle."""
    prim = [j for j in cfg["joints"] if j["primary"]]
    if not prim:
        raise ValueError(f"{cfg['id']}: no primary joint")
    series = []
    for joint in prim:
        for s, _ in _joint_sides(joint, side):
            series.append(angles[joint["id"] if s == "center" else f"{s}_{joint['id']}"])
    stacked = np.stack(np.broadcast_arrays(*series))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # all-NaN frame -> NaN, no warning
        raw = np.nanmean(stacked, axis=0)
    rom = prim[0]["rom"]
    return angle_to_rom_array(raw, rom["transform"], rom.get("offset", 0.0))
