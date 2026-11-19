"""Stage 4: run the browser renderer's tests (tests/js/stickfigure.test.mjs) against vectors
computed here by the Python core, so the drawing and the analysis use the same maths.
Synthetic poses only (no patient data). Skipped when Node.js is not installed."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.pose.angles import standard_angles
from core.pose.derived import SKELETON_INDEX, build_skeleton
from core.pose.intake import to_metric_xy
from core.pose.landmarks import DERIVED_POINTS, POSE_INDEX
from exercises.registry import load_registry
from routers.exercises import public_config

ROOT = Path(__file__).resolve().parent.parent
ASPECT = 16 / 9
H = 720.0


def upright():
    """Patient-side pose, normalised image coordinates (x of width, y of height), selfie view."""
    p = np.zeros((33, 4))
    p[:, 3] = 0.95
    pts = {
        "nose": (0.50, 0.20), "left_eye": (0.49, 0.185), "right_eye": (0.51, 0.185),
        "left_eye_inner": (0.495, 0.185), "right_eye_inner": (0.505, 0.185),
        "left_eye_outer": (0.485, 0.185), "right_eye_outer": (0.515, 0.185),
        "left_ear": (0.475, 0.19), "right_ear": (0.525, 0.19),
        "mouth_left": (0.493, 0.225), "mouth_right": (0.507, 0.225),
        "left_shoulder": (0.45, 0.30), "right_shoulder": (0.55, 0.30),
        "left_elbow": (0.43, 0.45), "right_elbow": (0.57, 0.45),
        "left_wrist": (0.425, 0.58), "right_wrist": (0.575, 0.58),
        "left_pinky": (0.42, 0.61), "right_pinky": (0.58, 0.61),
        "left_index": (0.425, 0.62), "right_index": (0.575, 0.62),
        "left_thumb": (0.43, 0.60), "right_thumb": (0.57, 0.60),
        "left_hip": (0.47, 0.58), "right_hip": (0.53, 0.58),
        "left_knee": (0.47, 0.75), "right_knee": (0.53, 0.75),
        "left_ankle": (0.47, 0.92), "right_ankle": (0.53, 0.92),
        "left_heel": (0.468, 0.94), "right_heel": (0.532, 0.94),
        "left_foot_index": (0.46, 0.95), "right_foot_index": (0.54, 0.95),
    }
    for n, (x, y) in pts.items():
        p[POSE_INDEX[n], :2] = (x, y)
    return p


def rotate(p, names, pivot, deg):
    q = p.copy()
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    for n in names:
        i = POSE_INDEX[n]
        dx, dy = (q[i, 0] - pivot[0]) * ASPECT, q[i, 1] - pivot[1]
        q[i, 0] = pivot[0] + (c * dx - s * dy) / ASPECT
        q[i, 1] = pivot[1] + (s * dx + c * dy)
    return q


def cases():
    out = [("upright", upright())]
    upper = [n for n in POSE_INDEX if not any(k in n for k in ("hip", "knee", "ankle", "heel", "foot"))]
    out.append(("side_bend", rotate(upright(), upper, (0.50, 0.58), 14)))
    face = [n for n in POSE_INDEX if any(k in n for k in ("eye", "ear", "nose", "mouth"))]
    out.append(("head_tilt", rotate(upright(), face, (0.50, 0.27), -20)))
    arm = ["right_elbow", "right_wrist", "right_pinky", "right_index", "right_thumb"]
    out.append(("arm_raised", rotate(upright(), arm, (0.55, 0.30), -100)))
    rng = np.random.default_rng(11)
    for k in range(8):
        p = upright()
        p[:, :2] += rng.normal(0, 0.012, (33, 2))
        out.append((f"random_{k}", p))
    return out


def build_vectors():
    joints = {}
    reg = load_registry()
    for ex in ("bicep_curl", "shoulder_rehab", "knee_flexion", "hip_rehab", "ankle_rehab"):
        for j in public_config(reg.get(ex))["angle_joints"]:
            joints[j["id"]] = j
    data = {"angle_joints": list(joints.values()), "cases": []}
    for name, p in cases():
        skel = build_skeleton(to_metric_xy(p, H * ASPECT, H))
        derived = {n: [float(skel[SKELETON_INDEX[n], 0] / ASPECT), float(skel[SKELETON_INDEX[n], 1])]
                   for n in DERIVED_POINTS}
        ang = standard_angles(skel, dims=2, min_visibility=0)
        angles = {f"{s}_{j}": float(ang[f"{s}_{j}"]) for s in ("left", "right") for j in joints}
        data["cases"].append({"name": name, "aspect": ASPECT, "rows": p.tolist(),
                              "derived": derived, "angles": angles})
    return data


@unittest.skipUnless(shutil.which("node"), "Node.js not installed")
class JsRendererTests(unittest.TestCase):
    def test_stickfigure_js(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        vec = tmp / "skeleton_vectors.json"
        vec.write_text(json.dumps(build_vectors()), encoding="utf-8")
        env = dict(os.environ, NM_VECTORS=str(vec))
        res = subprocess.run(["node", "--test", str(ROOT / "tests" / "js" / "stickfigure.test.mjs")],
                             cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(res.returncode, 0, res.stdout[-4000:] + res.stderr[-2000:])

    def test_review_alignment_js(self):
        res = subprocess.run(["node", "--test", str(ROOT / "tests" / "js" / "align.test.mjs")],
                             cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(res.returncode, 0, res.stdout[-4000:] + res.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
