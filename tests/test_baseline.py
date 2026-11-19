"""Stage 5: normalisation, rep splitter, baseline builder, baseline storage and capture."""
import copy
import json
import shutil
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from core.analysis.baseline import BaselineError, build_baseline, rep_phase_frame, supports_baseline
from core.analysis.normalise import normalise_pose
from core.analysis.reps import segment_reps
from core.pose.intake import SIDE_SWAP
from core.pose.landmarks import POSE_INDEX as I
from exercises.registry import load_registry
from services import baselines as store
from tests.test_js_renderer import ASPECT, rotate, upright

W, H = 1280, 720
REG = load_registry()


def metric(p):
    q = np.array(p, dtype=float)
    q[..., 0] *= W / H
    return q


def arm_raise_capture(reps=3, fps=20.0, rest_s=1.0, rep_s=3.0, peak_deg=100.0):
    """Synthetic live capture: the patient's RIGHT arm is raised `reps` times. Returned in the
    live camera's mirrored MediaPipe naming (frame flipped before inference)."""
    arm = ["right_elbow", "right_wrist", "right_pinky", "right_index", "right_thumb"]
    frames, ts, t = [], [], 0.0
    def add(deg):
        nonlocal t
        frames.append(rotate(upright(), arm, (0.55, 0.30), -deg)[SIDE_SWAP])
        ts.append(t)
        t += 1 / fps
    for _ in range(int(rest_s * fps)):
        add(0)
    for _ in range(reps):
        n = int(rep_s * fps)
        for k in range(n):
            add(peak_deg * (0.5 - 0.5 * np.cos(2 * np.pi * k / n)))
        for _ in range(int(rest_s * fps)):
            add(0)
    return np.array(ts), np.array(frames)


class NormaliseTests(unittest.TestCase):
    def test_pelvis_origin_torso_one(self):
        n = normalise_pose(metric(upright()))
        pelvis = (n[I["left_hip"], :2] + n[I["right_hip"], :2]) / 2
        neck = (n[I["left_shoulder"], :2] + n[I["right_shoulder"], :2]) / 2
        np.testing.assert_allclose(pelvis, (0, 0), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(neck - pelvis)), 1.0)

    def test_size_and_position_do_not_matter(self):
        p = metric(upright())
        q = p.copy()
        q[:, :3] = q[:, :3] * 0.6 + (0.3, -0.1, 0)        # smaller person, elsewhere in the frame
        np.testing.assert_allclose(normalise_pose(p)[:, :3], normalise_pose(q)[:, :3], atol=1e-9)

    def test_hidden_hips_fall_back_to_shoulders(self):
        p = metric(upright())
        p[[I["left_hip"], I["right_hip"]], 1] += 0.5       # MediaPipe's wild guess for off-screen hips
        p[[I["left_hip"], I["right_hip"]], 3] = 0.05
        n = normalise_pose(p)
        neck = (n[I["left_shoulder"], :2] + n[I["right_shoulder"], :2]) / 2
        np.testing.assert_allclose(neck, (0, -1), atol=1e-9)   # neck sits one "torso" above the virtual pelvis

    def test_missing_frame(self):
        self.assertTrue(np.isnan(normalise_pose(np.full((2, 33, 4), np.nan))[..., :3]).all())


class RepSplitterTests(unittest.TestCase):
    def test_counts_clean_reps(self):
        t, frames = arm_raise_capture(reps=3)
        sig = np.array([100 * (0.5 - 0.5 * np.cos(2 * np.pi * (x % 4) / 4)) if (x % 4) < 3 else 0 for x in t])
        self.assertEqual(len(segment_reps(sig, t)), 3)

    def test_noise_and_gaps(self):
        t = np.arange(400) / 20.0
        sig = 60 * np.clip(np.sin(2 * np.pi * t / 5), 0, None) + np.random.default_rng(1).normal(0, 2, 400)
        sig[50:53] = np.nan
        reps = segment_reps(sig, t)
        self.assertEqual(len(reps), 4)
        for r in reps:
            self.assertLess(r["start"], r["peak"])
            self.assertLess(r["peak"], r["end"])

    def test_no_movement_no_reps(self):
        t = np.arange(100) / 20.0
        self.assertEqual(segment_reps(np.full(100, 30.0) + np.random.default_rng(2).normal(0, 1, 100), t), [])

    def test_too_short_is_dropped(self):
        t = np.arange(100) / 100.0                              # 1 s total
        sig = np.zeros(100)
        sig[40:43] = 80                                          # a 30 ms spike
        self.assertEqual(segment_reps(sig, t, min_rep_s=0.5), [])


class BuildBaselineTests(unittest.TestCase):
    def setUp(self):
        self.cfg = REG.get("shoulder_rehab")

    def test_three_reps_right_arm(self):
        t, frames = arm_raise_capture(reps=3, peak_deg=100)
        b = build_baseline(t, frames, self.cfg, "right", W, H)
        s = b["summary"]
        self.assertEqual(s["reps"], 3)
        self.assertTrue(s["ok"], s["warnings"])
        self.assertGreater(s["rom_peak_mean"], 90)            # arm at ~100 deg from hanging + body angle
        a = b["arrays"]
        self.assertEqual(a["pose_norm"].shape, (len(t), 33, 4))
        self.assertIn("angle__right_shoulder", a)
        self.assertNotIn("angle__left_shoulder", a)           # side = right only
        self.assertEqual(s["content"], "coordinates and joint angles only; no video or images")

    def test_quality_warnings(self):
        t, frames = arm_raise_capture(reps=1)
        s = build_baseline(t, frames, self.cfg, "right", W, H)["summary"]
        self.assertFalse(s["ok"])
        self.assertTrue(any("rep" in w for w in s["warnings"]))
        t, frames = arm_raise_capture(reps=3)
        frames = frames.copy()
        frames[:, [I["left_hip"], I["right_hip"]], 3] = 0.05  # hips never seen
        s = build_baseline(t, frames, self.cfg, "right", W, H)["summary"]
        self.assertTrue(any("tracked" in w for w in s["warnings"]))

    def test_unsupported_and_bad_input(self):
        self.assertFalse(supports_baseline(REG.get("balance")))
        self.assertFalse(supports_baseline(REG.get("hand_grip")))
        self.assertFalse(supports_baseline(REG.get("balloon_pop")))
        t, frames = arm_raise_capture()
        with self.assertRaises(BaselineError):
            build_baseline(t, frames, REG.get("balance"), "both", W, H)
        with self.assertRaises(BaselineError):
            build_baseline(t[:5], frames[:5], self.cfg, "right", W, H)
        with self.assertRaises(BaselineError):
            build_baseline(t, frames, self.cfg, "middle", W, H)

    def test_rep_phase_frame(self):
        reps = (np.array([10, 50]), np.array([30, 90]))
        self.assertEqual(rep_phase_frame(reps, 100, 0, 0.5), 20)
        self.assertEqual(rep_phase_frame(reps, 100, 1, 1.0), 90)
        self.assertEqual(rep_phase_frame(reps, 100, 2, 0.0), 10)        # cycles
        self.assertIsNone(rep_phase_frame((np.array([]), np.array([])), 100, 0, 0.5))


def lms(rows):
    return [types.SimpleNamespace(x=r[0], y=r[1], z=r[2], visibility=r[3]) for r in rows]


class StorageAndCaptureTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp()) / "baselines"
        self.addCleanup(shutil.rmtree, self.root.parent, True)
        self.cfg = REG.get("shoulder_rehab")
        t, frames = arm_raise_capture(reps=3)
        self.built = build_baseline(t, frames, self.cfg, "right", W, H)

    def test_save_load_and_history(self):
        self.assertIsNone(store.baseline_path(self.cfg, self.root))
        store.save_baseline(self.cfg, self.built, "USR-T1", root=self.root)
        meta, arrays = store.load_baseline(self.cfg, self.root)
        self.assertEqual(meta["recorded_by"], "USR-T1")
        self.assertEqual(meta["reps"], 3)
        np.testing.assert_array_equal(arrays["rep_start"], self.built["arrays"]["rep_start"])
        store.save_baseline(self.cfg, self.built, "USR-T2", root=self.root)       # re-record
        self.assertEqual(store.read_meta(self.cfg, self.root)["recorded_by"], "USR-T2")
        self.assertEqual(len(store.history(self.cfg, self.root)), 1)              # old one kept

    def test_restore_earlier_baseline_keeps_everything(self):
        import datetime as dt
        t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        store.save_baseline(self.cfg, self.built, "USR-T1", root=self.root, now=t0)
        store.save_baseline(self.cfg, self.built, "USR-T2", root=self.root, now=t0 + dt.timedelta(days=1))
        [old] = store.history_entries(self.cfg, self.root)
        self.assertEqual(old["recorded_by"], "USR-T1")
        store.restore_baseline(self.cfg, old["id"], root=self.root, now=t0 + dt.timedelta(days=2))
        self.assertEqual(store.read_meta(self.cfg, self.root)["recorded_by"], "USR-T1")
        [swapped] = store.history_entries(self.cfg, self.root)                     # T2 moved to history
        self.assertEqual(swapped["recorded_by"], "USR-T2")
        for bad in ("", "../x", "baseline-nope", "baseline-..\\x"):
            with self.assertRaises(ValueError):
                store.restore_baseline(self.cfg, bad, root=self.root)

    def test_explicit_config_file_wins(self):
        store.save_baseline(self.cfg, self.built, "USR-T1", root=self.root)
        cfg = copy.deepcopy(self.cfg)
        cfg["baseline"]["file"] = "baselines/shoulder_rehab/other.npz"
        self.assertIsNone(store.baseline_path(cfg, self.root))                  # named file missing
        shutil.copy(self.root / "shoulder_rehab" / "baseline.npz", self.root / "shoulder_rehab" / "other.npz")
        self.assertEqual(store.baseline_path(cfg, self.root).name, "other.npz")

    def test_capture_lifecycle(self):
        cap = store.BaselineCapture()
        t, frames = arm_raise_capture(reps=3)
        cap.add(0.0, lms(frames[0]), None, (H, W, 3))                         # not started: ignored
        self.assertEqual(cap.status()["frames"], 0)
        cap.start(self.cfg, "right")
        for ts, f in zip(t, frames):
            cap.add(ts, lms(f), None, (H, W, 3))
        cap.add(t[-1] + 0.05, None, None, (H, W, 3))                         # nobody this frame
        self.assertEqual(cap.status()["frames"], len(t) + 1)
        summary = cap.stop()
        self.assertEqual(summary["reps"], 3)
        self.assertFalse(cap.active)
        pending = cap.take_pending()
        self.assertEqual(pending["cfg"]["id"], "shoulder_rehab")
        self.assertIsNone(cap.take_pending())

    def test_capture_errors(self):
        cap = store.BaselineCapture()
        with self.assertRaises(BaselineError):
            cap.stop()                                                          # never started
        with self.assertRaises(BaselineError):
            cap.start(REG.get("balance"), "both")
        cap.start(self.cfg, "right")
        cap.add(0.0, None, None, None)
        with self.assertRaises(BaselineError):
            cap.stop()                                                          # no camera frames
        cap.start(self.cfg, "right")
        cap.discard()
        self.assertFalse(cap.active)


if __name__ == "__main__":
    unittest.main()
