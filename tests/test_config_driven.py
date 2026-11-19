"""Stage 9: the live path reads the exercise config instead of guessing from the name.
For every existing exercise (and every old name it is saved under) the result must be
exactly what the old name rules gave."""
import random
import types
import unittest
from unittest import mock

from exercises.registry import load_registry
from services import metrics
from services import mjpeg_camera as cam

REG = load_registry()
LEGACY_IDS = {"ankle_rehab", "balance", "bicep_curl", "hip_rehab", "knee_flexion",
              "shoulder_flexion", "shoulder_rehab", "squat"}
POSE = [c for c in REG.list(include_unsupported=True) if c["id"] in LEGACY_IDS]
MERGED_ONLY = {"Hand Rehab"}          # merged into Elbow Rehab; not offered for new sessions
JOINTS = ("shoulder", "elbow", "knee", "hip", "ankle")


def names(cfg):
    from tests.test_legacy_parity import OLD_NAMES     # names the old rules knew
    return [n for n in cfg["legacy_names"] if n not in MERGED_ONLY and n in OLD_NAMES]


class PrimaryAngleParityTests(unittest.TestCase):
    def test_same_rom_as_the_old_rules(self):
        rnd = random.Random(7)
        for cfg in POSE:
            for name in names(cfg):
                for _ in range(200):
                    angles = {f"{s}_{j}": (None if rnd.random() < 0.1 else rnd.uniform(0, 180))
                              for s in ("l", "r") for j in JOINTS}
                    for side in ("left", "right", "both"):
                        self.assertEqual(metrics.compute_primary_angle(angles, name, side),
                                         metrics._legacy_primary_angle(angles, name, side), (name, side))

    def test_tracked_joints_unchanged(self):
        for cfg in POSE:
            for name in names(cfg):
                for side in ("left", "right", "both"):
                    self.assertEqual(metrics.tracked_joints(name, side),
                                     metrics._legacy_tracked_joints(name, side), (name, side))

    def test_unknown_name_keeps_old_rules(self):
        a = {"l_elbow": 100.0, "r_elbow": 120.0}
        self.assertEqual(metrics.compute_primary_angle(a, "Something Else"), 70.0)


class ConnectionParityTests(unittest.TestCase):
    def legacy(self, name, side):
        with mock.patch.object(metrics, "exercise_config", return_value=None):
            return cam._get_active_connections(name, side)

    def test_same_points_as_the_old_rules(self):
        for cfg in POSE:
            for name in names(cfg):
                for side in ("left", "right", "both"):
                    new = {p for pair in cam._get_active_connections(name, side) for p in pair}
                    old = {p for pair in self.legacy(name, side) for p in pair}
                    self.assertEqual(new, old, (name, side))

    def test_hand_model_by_tracker(self):
        self.assertTrue(cam._is_hand_exercise("Hand Grip Exercise"))
        self.assertFalse(cam._is_hand_exercise("Hand Rehab"))     # old pose-only name
        self.assertFalse(cam._is_hand_exercise("Shoulder Rehab"))


def lm_list(points):
    """33 MediaPipe landmarks from {mediapipe_name: (x, y)}; others hidden."""
    from core.pose.landmarks import POSE_LANDMARKS
    return [types.SimpleNamespace(x=points.get(n, (0.5, 0.5))[0], y=points.get(n, (0.5, 0.5))[1], z=0.0,
                                  visibility=0.99 if n in points else 0.0) for n in POSE_LANDMARKS]


class ExtraAngleTests(unittest.TestCase):
    def test_trunk_joint_is_computed_from_the_config(self):
        cfg = {"id": "t", "tracker": "pose", "joints": [
            {"id": "trunk", "primary": True, "points": {"center": ["pelvis_center", "neck_base"]},
             "reference": "vertical", "plane": "image_2d", "rom": {"transform": "raw"}}],
            "required_landmarks": ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]}
        upright = {"left_hip": (0.55, 0.7), "right_hip": (0.45, 0.7),
                   "left_shoulder": (0.58, 0.4), "right_shoulder": (0.42, 0.4)}
        with mock.patch.object(metrics, "exercise_config", return_value=cfg):
            a = cam._config_extra_angles(lm_list(upright), (480, 480, 3), "x")
            self.assertAlmostEqual(a["trunk"], 0.0, places=1)
            self.assertAlmostEqual(metrics.compute_primary_angle(a, "x"), 0.0, places=1)
            leaned = dict(upright, left_shoulder=(0.68, 0.43), right_shoulder=(0.52, 0.43))
            self.assertGreater(cam._config_extra_angles(lm_list(leaned), (480, 480, 3), "x")["trunk"], 10)
            pts = {p for pair in cam._get_active_connections("x") for p in pair}
            self.assertEqual(pts, {"left_shoulder", "right_shoulder", "left_hip", "right_hip"})

    def test_fixed_joints_are_not_recomputed(self):
        for cfg in POSE:
            with mock.patch.object(metrics, "exercise_config", return_value=cfg):
                extra = cam._config_extra_angles(lm_list({}), (480, 640, 3), cfg["name"])
            prim = {j["id"] for j in cfg["joints"] if j["primary"]}
            self.assertFalse(prim & {k.split("_", 1)[-1] for k in extra}, cfg["id"])


if __name__ == "__main__":
    unittest.main()
