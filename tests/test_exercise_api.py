"""/api/exercises payload (routers/exercises.py): what the browser gets from the configs."""
import unittest

from exercises.registry import load_registry
from routers.exercises import public_config


class PublicConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = load_registry()

    def test_angle_joints_for_limb_exercises(self):
        out = public_config(self.reg.get("shoulder_rehab"))
        self.assertEqual(out["angle_joints"][0]["id"], "shoulder")
        self.assertEqual(out["angle_joints"][0]["points"]["left"], ["left_hip", "left_shoulder", "left_elbow"])
        self.assertEqual(out["angle_joints"][0]["points"]["right"], ["right_hip", "right_shoulder", "right_elbow"])

    def test_no_angle_labels_without_pose_joints(self):
        self.assertEqual(public_config(self.reg.get("balance"))["angle_joints"], [])
        self.assertEqual(public_config(self.reg.get("hand_grip"))["angle_joints"], [])   # hands model, not pose

    def test_only_browser_fields(self):
        out = public_config(self.reg.get("squat"))
        for private in ("rep_detection", "scoring", "cues", "baseline", "joints"):
            self.assertNotIn(private, out)
        self.assertFalse(out["has_baseline"])
        self.assertIn("required_landmarks", out)


if __name__ == "__main__":
    unittest.main()
