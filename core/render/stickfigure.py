"""Server-side stick figure (OpenCV), for the camera feed the server draws itself
(/video_feed and the non-overlay WebSocket mode). Same rules as static/stickfigure.js:

    bones   light grey with a dark edge (drawn over the camera picture), tapered outlines
    joints  pink = patient's LEFT, blue = patient's RIGHT; hollow ring = held (briefly hidden)
    head    small dot (the face stays visible); spine = the calculated curve

Input is the stabilised pose in PATIENT sides (core.pose.intake.to_patient_sides), normalised
image coordinates, plus the Stage 3 state per point (1 visible, 2 held, 0 hidden).
"""
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from core.pose.derived import SKELETON_INDEX, SPINE_FRACTIONS, _up, build_skeleton, spine_point

# BGR (OpenCV) of the browser colours: #E07FA0, #2F86E0, #F2F4F7, #6B7075
COLORS = {
    "left": (160, 127, 224), "right": (224, 134, 47),
    "bone": (247, 244, 242), "edge": (40, 40, 40), "head": (117, 112, 107), "joint": (255, 255, 255),
}

# keep in step with BONES in static/stickfigure.js (tests/test_render.py checks it)
BONES: Tuple[Tuple[str, str, float, str], ...] = (
    ("neck_base", "neck_top", 0.7, "bone"), ("neck_top", "head_center", 0.5, "line"),
    ("neck_base", "left_shoulder", 0.6, "bone"), ("neck_base", "right_shoulder", 0.6, "bone"),
    ("left_shoulder", "thoracic", 0.6, "bone"), ("right_shoulder", "thoracic", 0.6, "bone"),
    ("lumbar", "left_hip", 0.6, "bone"), ("lumbar", "right_hip", 0.6, "bone"),
    ("left_hip", "right_hip", 0.5, "line"),
    ("left_shoulder", "left_elbow", 1, "bone"), ("left_elbow", "left_wrist", 0.9, "bone"),
    ("left_wrist", "left_hand", 0.7, "bone"),
    ("right_shoulder", "right_elbow", 1, "bone"), ("right_elbow", "right_wrist", 0.9, "bone"),
    ("right_wrist", "right_hand", 0.7, "bone"),
    ("left_hip", "left_knee", 1.1, "bone"), ("left_knee", "left_ankle", 1, "bone"),
    ("left_ankle", "left_heel", 0.6, "line"), ("left_heel", "left_foot_index", 0.6, "line"),
    ("left_ankle", "left_foot_index", 0.6, "line"),
    ("right_hip", "right_knee", 1.1, "bone"), ("right_knee", "right_ankle", 1, "bone"),
    ("right_ankle", "right_heel", 0.6, "line"), ("right_heel", "right_foot_index", 0.6, "line"),
    ("right_ankle", "right_foot_index", 0.6, "line"),
)
JOINTS: Tuple[Tuple[str, float], ...] = (
    ("left_shoulder", 1), ("right_shoulder", 1), ("left_elbow", 1), ("right_elbow", 1),
    ("left_wrist", 0.9), ("right_wrist", 0.9), ("left_hip", 1), ("right_hip", 1),
    ("left_knee", 1), ("right_knee", 1), ("left_ankle", 0.9), ("right_ankle", 0.9),
    ("left_hand", 0.6), ("right_hand", 0.6), ("left_foot_index", 0.6), ("right_foot_index", 0.6),
)
HAND_BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
_AA = cv2.LINE_AA


def _side(name: str) -> str:
    return "left" if name.startswith("left_") else "right" if name.startswith("right_") else "center"


def _points(pose: np.ndarray, states: np.ndarray, w: int, h: int):
    """name -> (x_px, y_px, shown, held) for the 33 landmarks + derived points + hands."""
    aspect = w / h
    metric = np.array(pose, dtype=float)
    metric[:, 0] *= aspect
    metric[:, 2] *= aspect
    vis = np.where(states == 1, 1.0, np.where(states == 2, 0.6, 0.0))
    metric[:, 3] = vis
    skel = build_skeleton(metric)
    held_src = states == 2

    def held_of(*names):
        return any(held_src[SKELETON_INDEX[n]] for n in names if SKELETON_INDEX[n] < 33)

    pts = {}
    for name, i in SKELETON_INDEX.items():
        x, y, v = skel[i, 0] / aspect, skel[i, 1], skel[i, 3]
        ok = np.isfinite(x) and np.isfinite(y) and v >= 0.5
        pts[name] = (x * w, y * h, bool(ok), False)
    for name in ("pelvis_center", "lumbar", "mid_spine", "thoracic"):
        pts[name] = pts[name][:3] + (held_of("left_hip", "right_hip", "left_shoulder", "right_shoulder"),)
    for name in ("neck_base", "neck_top"):
        pts[name] = pts[name][:3] + (held_of("left_shoulder", "right_shoulder"),)
    for name in SKELETON_INDEX:
        if SKELETON_INDEX[name] < 33:
            pts[name] = pts[name][:3] + (bool(held_src[SKELETON_INDEX[name]]),)
    for s in ("left", "right"):                           # drawing-only hand point
        a, b, wr = pts[f"{s}_index"], pts[f"{s}_pinky"], pts[f"{s}_wrist"]
        pts[f"{s}_hand"] = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, a[2] and b[2] and wr[2], a[3] or b[3] or wr[3])
    # the calculated spine curve, in pixels
    up_h, _ = _up(metric, "left_hip", "right_hip")
    up_s, _ = _up(metric, "left_shoulder", "right_shoulder")
    pel, neck = skel[SKELETON_INDEX["pelvis_center"]], skel[SKELETON_INDEX["neck_base"]]
    curve = [spine_point(pel, neck, up_h, up_s, k / 16) for k in range(17)]
    spine = [(c[0] / aspect * w, c[1] * h) for c in curve]
    return pts, spine


def _tapered(a, b, f, unit, line_w):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = float(np.hypot(dx, dy))
    if length < 1:
        return None
    nx, ny = -dy / length, dx / length
    hw = min(length * 0.085, unit * 0.1) * f + line_w * 0.6
    mx, my = a[0] + dx * 0.25, a[1] + dy * 0.25
    return np.array([[a[0], a[1]], [mx + nx * hw, my + ny * hw], [b[0], b[1]], [mx - nx * hw, my - ny * hw]],
                    dtype=np.int32)


def _dashed(img, a, b, color, thickness, dash=8):
    length = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    n = max(1, int(length // dash))
    for k in range(0, n, 2):
        p = (int(a[0] + (b[0] - a[0]) * k / n), int(a[1] + (b[1] - a[1]) * k / n))
        q = (int(a[0] + (b[0] - a[0]) * min(k + 1, n) / n), int(a[1] + (b[1] - a[1]) * min(k + 1, n) / n))
        cv2.line(img, p, q, color, thickness, _AA)


def draw_stick_figure(img: np.ndarray, pose, states: Optional[Sequence[int]] = None) -> np.ndarray:
    """Draw onto img (BGR, modified in place and returned). pose: (33, >=4) patient sides,
    normalised x, y, (z), visibility. states: Stage 3 states; None = visibility >= 0.5 decides."""
    h, w = img.shape[:2]
    pose = np.asarray(pose, dtype=float)
    if pose.shape[1] == 3:
        pose = np.concatenate([pose, np.ones((33, 1))], axis=1)
    st = np.asarray(states, dtype=int) if states is not None else np.where(pose[:, 3] >= 0.5, 1, 0)
    if not (st > 0).any():
        return img
    pts, spine = _points(pose, st, w, h)
    sw = np.hypot(pts["left_shoulder"][0] - pts["right_shoulder"][0], pts["left_shoulder"][1] - pts["right_shoulder"][1])
    unit = float(np.clip(sw, 18, 160)) if pts["left_shoulder"][2] and pts["right_shoulder"][2] else 60.0
    line_w = max(1, int(round(unit * 0.028)))
    dot_r = max(3, int(round(unit * 0.075)))

    faded = img.copy()                                    # held parts are drawn here, then blended
    for layer, held_pass in ((img, False), (faded, True)):
        for a, b, f, shape in BONES:
            pa, pb = pts[a], pts[b]
            if not (pa[2] and pb[2]) or (pa[3] or pb[3]) != held_pass:
                continue
            if held_pass:
                _dashed(layer, pa, pb, COLORS["bone"], line_w + 1)
                continue
            if shape == "bone":
                poly = _tapered(pa, pb, f, unit, line_w)
                if poly is not None:
                    cv2.polylines(layer, [poly], True, COLORS["edge"], line_w + 2, _AA)
                    cv2.polylines(layer, [poly], True, COLORS["bone"], line_w, _AA)
            else:
                cv2.line(layer, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), COLORS["edge"], line_w + 3, _AA)
                cv2.line(layer, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), COLORS["bone"], line_w + 1, _AA)
        spine_ok = pts["pelvis_center"][2] and pts["neck_base"][2]
        if spine_ok and pts["mid_spine"][3] == held_pass:
            curve = np.array(spine, dtype=np.int32).reshape(-1, 1, 2)
            if not held_pass:
                cv2.polylines(layer, [curve], False, COLORS["edge"], line_w + 4, _AA)
            cv2.polylines(layer, [curve], False, COLORS["bone"], line_w + 2, _AA)
    cv2.addWeighted(faded, 0.45, img, 0.55, 0, dst=img)

    hc = pts["head_center"]
    if hc[2]:                                             # head dot: keeps the face visible
        cv2.circle(img, (int(hc[0]), int(hc[1])), dot_r, COLORS["joint"], -1, _AA)
        cv2.circle(img, (int(hc[0]), int(hc[1])), dot_r, COLORS["head"], max(1, dot_r // 3), _AA)
    for name, f in JOINTS:
        p = pts[name]
        if not p[2]:
            continue
        r = max(2, int(round(dot_r * f)))
        color = COLORS[_side(name)]
        c = (int(p[0]), int(p[1]))
        if p[3]:                                          # held: hollow ring in the side colour
            cv2.circle(img, c, r, COLORS["joint"], -1, _AA)
            cv2.circle(img, c, r, color, max(1, r // 2), _AA)
        else:
            cv2.circle(img, c, r, color, -1, _AA)
            cv2.circle(img, c, r, COLORS["edge"], 1, _AA)
    return img


def draw_hands(img: np.ndarray, hands) -> np.ndarray:
    """hands: [(side 'left'|'right'|None, 21 x [x, y] normalised)]. Same rules as the body."""
    h, w = img.shape[:2]
    for side, pts in hands:
        xy = [(int(p[0] * w), int(p[1] * h)) for p in pts]
        span = float(np.hypot(xy[0][0] - xy[9][0], xy[0][1] - xy[9][1])) or 40.0
        lw = max(1, int(round(span * 0.045)))
        r = max(2, int(round(span * 0.07)))
        for a, b in HAND_BONES:
            cv2.line(img, xy[a], xy[b], COLORS["edge"], lw + 3, _AA)
            cv2.line(img, xy[a], xy[b], COLORS["bone"], lw + 1, _AA)
        color = COLORS.get(side or "", COLORS["head"])
        for i, c in enumerate(xy):
            rr = int(round(r * (1.3 if i == 0 else 0.8 if i in (4, 8, 12, 16, 20) else 1)))
            cv2.circle(img, c, rr, color, -1, _AA)
            cv2.circle(img, c, rr, COLORS["edge"], 1, _AA)
    return img
