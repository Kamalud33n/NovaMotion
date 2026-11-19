"""Stage 3 recordings: raw pose stored as float32 plus MediaPipe world landmarks."""
import shutil
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from services.keypoints.recorder import KeypointRecorder
from services.keypoints.settings import KeypointConfig


def lm(x, y, z=0.0, v=0.9):
    return types.SimpleNamespace(x=x, y=y, z=z, visibility=v)


class RecorderWorldTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        cfg = KeypointConfig(enabled=True, directory=str(self.dir), min_frames=1, checkpoint_seconds=0)
        self.rec = KeypointRecorder(cfg)

    def test_pose_float32_and_world_saved(self):
        rid = self.rec.start("pose", patient_id="PAT-TEST0001", owner_id="USR-TEST", label="Squat", side="both")
        self.assertIsNotNone(rid)
        precise = 0.123456789
        for i in range(5):
            pose = [lm(precise + i * 0.01, 0.5) for _ in range(33)]
            world = [lm(0.1 * i, -0.4, 0.05) for _ in range(33)]
            self.assertTrue(self.rec.add_frame(1000.0 + i / 30, pose=pose, world=world, detected=True))
        self.rec.add_frame(1000.2, pose=None, world=None)          # nobody found: NaN row
        info = self.rec.finish(rid)
        self.assertIsNotNone(info)
        path = next(self.dir.rglob(f"{rid}.npz"))
        with np.load(path) as z:
            self.assertEqual(z["pose"].dtype, np.float32)
            self.assertIn("world", z.files)
            self.assertEqual(z["world"].shape, (6, 33, 4))
            self.assertAlmostEqual(float(z["pose"][0, 0, 0]), precise, places=6)   # float16 kept only ~3 digits
            np.testing.assert_allclose(z["world"][2, 0, :3], (0.2, -0.4, 0.05), rtol=1e-6)
            self.assertTrue(np.isnan(z["world"][5]).all())

    def test_world_is_optional(self):
        rid = self.rec.start("pose", patient_id="PAT-TEST0001", owner_id="USR-TEST", label="Squat")
        self.assertTrue(self.rec.add_frame(1.0, pose=[lm(0.5, 0.5) for _ in range(33)]))
        self.rec.finish(rid)
        with np.load(next(self.dir.rglob(f"{rid}.npz"))) as z:
            self.assertTrue(np.isnan(z["world"]).all())


if __name__ == "__main__":
    unittest.main()
