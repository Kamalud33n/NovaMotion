"""Landmark name tables shared by the exercise validator and (from Stage 2) the
skeleton builder.

Pose: the 33 MediaPipe Pose landmarks, in MediaPipe's index order.
Derived: points NovaMotion computes from those 33 (Stage 2). The spine points are
interpolated on a straight line between pelvis and neck, so they cannot show
back rounding.
Hands: the 21 MediaPipe Hands landmarks (used only by the legacy Hand Grip exercise).

Side convention in exercise configs: "left_*" / "right_*" always mean the PATIENT'S
real side. The live pipeline mirrors the frame before inference, which makes
MediaPipe's names the opposite; mediapipe_name() converts.
"""
from typing import Dict, Tuple

POSE_LANDMARKS: Tuple[str, ...] = (
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)
POSE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(POSE_LANDMARKS)}

# Computed in Stage 2 (core/pose/derived.py). Listed here so configs can already
# reference them and the validator can check the names.
DERIVED_POINTS: Tuple[str, ...] = (
    "pelvis_center",   # midpoint of the hips
    "lumbar",          # interpolated: pelvis -> neck_base
    "mid_spine",       # interpolated
    "thoracic",        # interpolated
    "neck_base",       # midpoint of the shoulders
    "head_center",     # skull centre: midpoint of the ears (visible face points as fallback)
    "neck_top",        # top of the neck, along the torso's up direction (follows the shoulders, not the head)
    "face_center",     # mean of nose, eyes and mouth corners (where the face points)
)

HAND_LANDMARKS: Tuple[str, ...] = (
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)
HAND_INDEX: Dict[str, int] = {name: i for i, name in enumerate(HAND_LANDMARKS)}

POSE_POINT_NAMES = frozenset(POSE_LANDMARKS) | frozenset(DERIVED_POINTS)
HAND_POINT_NAMES = frozenset(HAND_LANDMARKS)


def side_of(name: str) -> str:
    """'left', 'right' or 'center' for a pose / derived point name."""
    if name.startswith("left_"):
        return "left"
    if name.startswith("right_"):
        return "right"
    return "center"


def mediapipe_name(patient_name: str, mirrored: bool = True) -> str:
    """Patient-side landmark name -> the name MediaPipe gives that point.
    On a mirrored frame (the live pipeline's default) left and right swap."""
    if not mirrored:
        return patient_name
    if patient_name.startswith("left_"):
        return "right_" + patient_name[len("left_"):]
    if patient_name.startswith("right_"):
        return "left_" + patient_name[len("right_"):]
    return patient_name
