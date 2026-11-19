"""Stage 2: intake, derived points, joint angles."""
import threading
import types
import unittest
import warnings

import numpy as np

from core.pose import angles as A
from core.pose.derived import N_SKELETON, SKELETON_INDEX, SPINE_IS_INTERPOLATED, build_skeleton
from core.pose.intake import SIDE_SWAP, as_pose_array, from_landmarks, to_metric_xy, to_patient_sides
from core.pose.landmarks import POSE_INDEX
from exercises.registry import load_registry
from exercises.validator import validate_config
from services import metrics
from tests._helpers import ROOT, module_literals, mutated

W, H = 384.0, 216.0
RNG = np.random.default_rng(7)


def random_pose(n=None, vis=0.9):
    shape = (33, 4) if n is None else (n, 33, 4)
    p = RNG.uniform(0.05, 0.95, shape)
    p[..., 2] = RNG.uniform(-0.3, 0.3, shape[:-1])
    p[..., 3] = vis
    return p


def skel_of(pose):
    """Pose given as patient-side, unit-scaled coordinates."""
    return build_skeleton(pose)


def put(pose, name, x, y, z=0.0, v=1.0):
    pose[POSE_INDEX[name]] = (x, y, z, v)


class IntakeTests(unittest.TestCase):
    def test_from_landmarks(self):
        lms = [types.SimpleNamespace(x=i, y=2 * i, z=0.5, visibility=0.8) for i in range(33)]
        a = from_landmarks(lms)
        self.assertEqual(a.shape, (33, 4))
        np.testing.assert_allclose(a[5], (5, 10, 0.5, 0.8))
        self.assertTrue(np.isnan(from_landmarks(None)).all())
        with self.assertRaises(ValueError):
            from_landmarks(lms[:10])

    def test_side_swap(self):
        np.testing.assert_array_equal(SIDE_SWAP[SIDE_SWAP], np.arange(33))
        p = random_pose()
        q = to_patient_sides(p)
        np.testing.assert_array_equal(q[POSE_INDEX["left_knee"]], p[POSE_INDEX["right_knee"]])
        np.testing.assert_array_equal(q[POSE_INDEX["nose"]], p[POSE_INDEX["nose"]])
        np.testing.assert_array_equal(to_patient_sides(p, mirrored=False), p)

    def test_as_pose_array(self):
        a = as_pose_array(np.zeros((5, 33, 4), np.float16))
        self.assertEqual(a.dtype, np.float64)
        b = as_pose_array(np.zeros((33, 3)))
        self.assertTrue((b[:, 3] == 1).all())
        with self.assertRaises(ValueError):
            as_pose_array(np.zeros((32, 4)))

    def test_metric_xy_is_pure(self):
        p = random_pose()
        before = p.copy()
        m = to_metric_xy(p, W, H)
        np.testing.assert_array_equal(p, before)
        np.testing.assert_allclose(m[:, 0], p[:, 0] * W / H)
        np.testing.assert_allclose(m[:, 2], p[:, 2] * W / H)
        np.testing.assert_array_equal(m[:, 1], p[:, 1])
        np.testing.assert_array_equal(m[:, 3], p[:, 3])


class DerivedTests(unittest.TestCase):
    def setUp(self):
        self.p = random_pose()
        put(self.p, "left_hip", 0.4, 0.6, v=0.9)
        put(self.p, "right_hip", 0.6, 0.6, v=0.7)
        put(self.p, "left_shoulder", 0.35, 0.3, v=0.95)
        put(self.p, "right_shoulder", 0.65, 0.3, v=0.8)

    def pt(self, s, name):
        return s[SKELETON_INDEX[name]]

    def test_shape_and_input_untouched(self):
        before = self.p.copy()
        s = build_skeleton(self.p)
        self.assertEqual(s.shape, (N_SKELETON, 4))
        self.assertEqual(N_SKELETON, 41)
        np.testing.assert_array_equal(s[:33], before)
        np.testing.assert_array_equal(self.p, before)

    def test_midpoints_and_visibility(self):
        s = build_skeleton(self.p)
        np.testing.assert_allclose(self.pt(s, "pelvis_center"), (0.5, 0.6, 0.0, 0.7))
        np.testing.assert_allclose(self.pt(s, "neck_base"), (0.5, 0.3, 0.0, 0.8))

    def test_spine_is_straight_interpolation(self):
        self.assertTrue(SPINE_IS_INTERPOLATED)
        s = build_skeleton(self.p)
        for name, t in (("lumbar", 0.25), ("mid_spine", 0.5), ("thoracic", 0.75)):
            np.testing.assert_allclose(self.pt(s, name)[:2], (0.5, 0.6 - 0.3 * t))
            self.assertAlmostEqual(self.pt(s, name)[3], 0.7)

    def test_head_uses_visible_points_only(self):
        put(self.p, "nose", 0.5, 0.1, v=0.9)
        put(self.p, "left_ear", 0.45, 0.12, v=0.9)
        put(self.p, "right_ear", 0.9, 0.9, v=0.1)       # occluded, way off
        h = self.pt(build_skeleton(self.p), "head_center")
        np.testing.assert_allclose(h, (0.475, 0.11, 0.0, 0.9))

    def test_head_when_nothing_visible(self):
        for n, x in (("nose", 0.3), ("left_ear", 0.4), ("right_ear", 0.5)):
            put(self.p, n, x, 0.1, v=0.2)
        h = self.pt(build_skeleton(self.p), "head_center")
        np.testing.assert_allclose(h, (0.4, 0.1, 0.0, 0.2))

    def test_missing_frame_stays_nan(self):
        s = build_skeleton(np.full((33, 4), np.nan))
        self.assertTrue(np.isnan(s).all())

    def test_batch_equals_per_frame(self):
        batch = random_pose(20)
        batch[3] = np.nan
        s = build_skeleton(batch)
        for i in range(20):
            np.testing.assert_array_equal(s[i], build_skeleton(batch[i]))


class SpineCurveTests(unittest.TestCase):
    """The spine is calculated from hip and shoulder orientation, not a fixed straight line."""

    @staticmethod
    def pose(hips_tilt=0.0, shoulder_shift=0.0, shoulder_tilt=0.0):
        p = random_pose()
        put(p, "left_hip", 0.44, 0.90 - hips_tilt); put(p, "right_hip", 0.56, 0.90 + hips_tilt)
        put(p, "left_shoulder", 0.40 + shoulder_shift, 0.50 - shoulder_tilt)
        put(p, "right_shoulder", 0.60 + shoulder_shift, 0.50 + shoulder_tilt)
        return p

    @staticmethod
    def spine(s):
        return np.array([s[SKELETON_INDEX[n], :2] for n in ("pelvis_center", "lumbar", "mid_spine", "thoracic", "neck_base")])

    def test_upright_is_straight(self):
        sp = self.spine(build_skeleton(self.pose()))
        np.testing.assert_allclose(sp[:, 0], 0.5)

    def test_side_bend_curves(self):
        """Shoulders shifted sideways and tilted: the spine bends instead of a straight chord."""
        sp = self.spine(build_skeleton(self.pose(shoulder_shift=0.08, shoulder_tilt=0.04)))
        chord_x = sp[0, 0] + (sp[4, 0] - sp[0, 0]) * np.array([0, .25, .5, .75, 1])
        self.assertGreater(np.abs(sp[1:4, 0] - chord_x[1:4]).max(), 0.005)
        np.testing.assert_allclose(sp[[0, 4]], [[0.5, 0.9], [0.58, 0.5]])   # still pelvis -> neck

    def test_curve_leaves_square_to_hips_and_arrives_square_to_shoulders(self):
        from core.pose.derived import _up, spine_point
        p = self.pose(hips_tilt=0.02, shoulder_shift=0.05, shoulder_tilt=-0.03)
        s = build_skeleton(p)
        pelvis, neck = s[SKELETON_INDEX["pelvis_center"]], s[SKELETON_INDEX["neck_base"]]
        uh, _ = _up(p, "left_hip", "right_hip")
        us, _ = _up(p, "left_shoulder", "right_shoulder")
        e = 1e-4
        start = spine_point(pelvis, neck, uh, us, e)[:2] - pelvis[:2]
        end = neck[:2] - spine_point(pelvis, neck, uh, us, 1 - e)[:2]
        np.testing.assert_allclose(start / np.linalg.norm(start), uh, atol=1e-3)
        np.testing.assert_allclose(end / np.linalg.norm(end), us, atol=1e-3)

    def test_batch_equals_per_frame(self):
        batch = np.stack([self.pose(shoulder_shift=k * 0.02, shoulder_tilt=k * 0.01) for k in range(5)])
        s = build_skeleton(batch)
        for i in range(5):
            np.testing.assert_allclose(s[i], build_skeleton(batch[i]))


class HeadNeckTests(unittest.TestCase):
    """Neck stays still when only the head moves; the head points carry the movement."""

    def upright(self):
        p = random_pose()
        put(p, "left_shoulder", 0.40, 0.50); put(p, "right_shoulder", 0.60, 0.50)
        put(p, "left_hip", 0.44, 0.90); put(p, "right_hip", 0.56, 0.90)
        put(p, "left_ear", 0.45, 0.36); put(p, "right_ear", 0.55, 0.36)
        put(p, "nose", 0.50, 0.38)
        for n, xy in (("left_eye", (0.47, 0.35)), ("right_eye", (0.53, 0.35)),
                      ("mouth_left", (0.48, 0.41)), ("mouth_right", (0.52, 0.41))):
            put(p, n, *xy)
        return p

    @staticmethod
    def tilt_head(p, deg):
        """Rotate the face points about the top of the neck, like tilting only the head."""
        q = p.copy()
        pivot = build_skeleton(p)[SKELETON_INDEX["neck_top"], :2]
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        for n in ("nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
                  "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right"):
            d = q[POSE_INDEX[n], :2] - pivot
            q[POSE_INDEX[n], :2] = pivot + (c * d[0] - s * d[1], s * d[0] + c * d[1])
        return q

    def pt(self, s, name):
        return s[SKELETON_INDEX[name]]

    def test_head_center_is_ear_midpoint(self):
        s = build_skeleton(self.upright())
        np.testing.assert_allclose(self.pt(s, "head_center")[:2], (0.50, 0.36))

    def test_neck_top_square_to_shoulders(self):
        s = build_skeleton(self.upright())
        np.testing.assert_allclose(self.pt(s, "neck_top")[:2], (0.50, 0.50 - 0.3 * 0.20))
        mirrored = self.upright()                               # patient left on the other side of the image
        for a, b in (("left_shoulder", "right_shoulder"),):
            mirrored[[POSE_INDEX[a], POSE_INDEX[b]]] = mirrored[[POSE_INDEX[b], POSE_INDEX[a]]]
        np.testing.assert_allclose(self.pt(build_skeleton(mirrored), "neck_top")[:2], (0.50, 0.44))

    def test_tilting_only_the_head_keeps_the_neck_still(self):
        p = self.upright()
        s0, s1 = build_skeleton(p), build_skeleton(self.tilt_head(p, 25))
        for n in ("neck_base", "neck_top"):
            np.testing.assert_allclose(self.pt(s1, n), self.pt(s0, n), err_msg=n)
        self.assertGreater(np.linalg.norm(self.pt(s1, "head_center")[:2] - self.pt(s0, "head_center")[:2]), 0.01)
        tilt = A.standard_angles(s1, min_visibility=0)
        self.assertAlmostEqual(float(tilt["head_side_tilt"]), 25.0, places=6)
        self.assertAlmostEqual(float(A.standard_angles(s0, min_visibility=0)["head_side_tilt"]), 0.0, places=6)

    def test_head_neck_angle(self):
        p = self.upright()
        straight = float(A.standard_angles(build_skeleton(p), min_visibility=0)["head_neck"])
        bent = float(A.standard_angles(build_skeleton(self.tilt_head(p, 30)), min_visibility=0)["head_neck"])
        self.assertAlmostEqual(straight, 180.0, places=6)
        self.assertAlmostEqual(bent, 150.0, places=6)

    def test_side_tilt_ignores_trunk_lean(self):
        """Lean the whole upper body (shoulders and head together): head_side_tilt stays 0."""
        p = self.upright()
        pivot = np.array([0.5, 0.9])
        c, s = np.cos(np.radians(15)), np.sin(np.radians(15))
        for n in POSE_INDEX:
            if any(k in n for k in ("shoulder", "ear", "eye", "nose", "mouth")):
                d = p[POSE_INDEX[n], :2] - pivot
                p[POSE_INDEX[n], :2] = pivot + (c * d[0] - s * d[1], s * d[0] + c * d[1])
        out = A.standard_angles(build_skeleton(p), min_visibility=0)
        self.assertAlmostEqual(float(out["head_side_tilt"]), 0.0, places=6)
        self.assertAlmostEqual(float(out["head_tilt"]), 15.0, places=6)

    def test_face_center(self):
        s = build_skeleton(self.upright())
        np.testing.assert_allclose(self.pt(s, "face_center")[:2], (0.50, 0.38))


class AngleTests(unittest.TestCase):
    def skel_with(self, **pts):
        p = random_pose()
        for name, xy in pts.items():
            put(p, name, *xy)
        return build_skeleton(p)

    def test_three_point_angles(self):
        s = self.skel_with(left_shoulder=(0, 0), left_elbow=(1, 0), left_wrist=(1, 1))
        self.assertAlmostEqual(float(A.compute_angle(s, ("left_shoulder", "left_elbow", "left_wrist"))), 90.0)
        s = self.skel_with(left_shoulder=(0, 0), left_elbow=(1, 0), left_wrist=(2, 0))
        self.assertAlmostEqual(float(A.compute_angle(s, ("left_shoulder", "left_elbow", "left_wrist"))), 180.0)

    def test_degenerate_is_nan(self):
        s = self.skel_with(left_shoulder=(1, 0), left_elbow=(1, 0), left_wrist=(2, 0))
        self.assertTrue(np.isnan(A.compute_angle(s, ("left_shoulder", "left_elbow", "left_wrist"))))

    def test_visibility_gate(self):
        p = random_pose()
        put(p, "left_elbow", 0.5, 0.5, v=0.2)
        s = build_skeleton(p)
        pts = ("left_shoulder", "left_elbow", "left_wrist")
        self.assertTrue(np.isnan(A.compute_angle(s, pts, min_visibility=0.5)))
        self.assertFalse(np.isnan(A.compute_angle(s, pts, min_visibility=0.1)))

    def test_vertical_and_horizontal_reference(self):
        lean = np.radians(30)
        s = self.skel_with(left_hip=(0.4, 1.0), right_hip=(0.6, 1.0),
                           left_shoulder=(0.4 + np.sin(lean), 1 - np.cos(lean)),
                           right_shoulder=(0.6 + np.sin(lean), 1 - np.cos(lean)))
        self.assertAlmostEqual(float(A.compute_angle(s, ("pelvis_center", "neck_base"), "vertical")), 30.0)
        self.assertAlmostEqual(float(A.compute_angle(s, ("left_hip", "right_hip"), "horizontal")), 0.0)
        s2 = self.skel_with(left_hip=(0.6, 1.0), right_hip=(0.4, 1.1))   # reversed direction, tilted
        tilt = float(A.compute_angle(s2, ("left_hip", "right_hip"), "horizontal"))
        self.assertAlmostEqual(tilt, np.degrees(np.arctan2(0.1, 0.2)))

    def test_bad_arguments(self):
        s = build_skeleton(random_pose())
        with self.assertRaises(ValueError):
            A.compute_angle(s, ("left_hip", "right_hip"))
        with self.assertRaises(ValueError):
            A.compute_angle(s, ("nose",))
        with self.assertRaises(ValueError):
            A.compute_angle(random_pose(), ("left_hip", "left_knee", "left_ankle"))

    def test_dims_3_uses_z(self):
        p = random_pose()
        put(p, "left_shoulder", 0, 0, 0)
        put(p, "left_elbow", 1, 0, 0)
        put(p, "left_wrist", 1, 0, 1)
        s = build_skeleton(p)
        pts = ("left_shoulder", "left_elbow", "left_wrist")
        self.assertAlmostEqual(float(A.compute_angle(s, pts, dims=3)), 90.0)
        self.assertTrue(np.isnan(A.compute_angle(s, pts, dims=2)))   # wrist projects onto elbow

    def test_catalogue(self):
        names = [a.name for a in A.STANDARD_ANGLES]
        self.assertEqual(len(names), 19)
        self.assertEqual(len(set(names)), 19)
        self.assertEqual(A.TRACKED_VALUE_COUNT, 60)
        out = A.standard_angles(build_skeleton(random_pose(4)))
        self.assertEqual(set(out), set(names))
        self.assertTrue(all(v.shape == (4,) for v in out.values()))


class LiveCodeParityTests(unittest.TestCase):
    """Same numbers as today's services/mjpeg_camera.py + services/metrics.py."""

    @classmethod
    def setUpClass(cls):
        cls.ns = module_literals(ROOT / "config.py", {"_frame_size", "_wh", "get_angle_2d", "get_angle"},
                                 {"np": np, "threading": threading})
        cls.reg = load_registry()

    def live_angles(self, mp_pose):
        """Today's angle dict (mjpeg_camera.py:679), keys in MediaPipe naming."""
        self.ns["_frame_size"].w, self.ns["_frame_size"].h = W, H
        lm = [types.SimpleNamespace(x=r[0], y=r[1], z=r[2], visibility=r[3]) for r in mp_pose]
        g = self.ns["get_angle_2d"]
        return {"l_elbow": g(lm[11], lm[13], lm[15]), "r_elbow": g(lm[12], lm[14], lm[16]),
                "l_knee": g(lm[23], lm[25], lm[27]), "r_knee": g(lm[24], lm[26], lm[28]),
                "l_hip": g(lm[11], lm[23], lm[25]), "r_hip": g(lm[12], lm[24], lm[26]),
                "l_shoulder": g(lm[23], lm[11], lm[13]), "r_shoulder": g(lm[24], lm[12], lm[14]),
                "l_ankle": g(lm[25], lm[27], lm[31]), "r_ankle": g(lm[26], lm[28], lm[32])}

    def new_skel(self, mp_pose):
        return build_skeleton(to_metric_xy(to_patient_sides(mp_pose), W, H))

    def test_standard_angles_match_live_angles(self):
        for _ in range(50):
            mp = random_pose()
            live = self.live_angles(mp)
            new = A.standard_angles(self.new_skel(mp), min_visibility=0)
            for key, val in live.items():
                mp_side, joint = key.split("_")
                patient = "right" if mp_side == "l" else "left"     # mirrored frame
                self.assertAlmostEqual(float(new[f"{patient}_{joint}"]), val, places=6, msg=key)

    def test_primary_rom_matches_live_signal(self):
        for cfg in self.reg.list(include_unsupported=True):
            if cfg["tracker"] != "pose" or cfg["rep_detection"]["method"] != "peak_valley":
                continue
            for _ in range(10):
                mp = random_pose()
                live = self.live_angles(mp)
                # Stage 9: joints outside the fixed live set come from the config (mjpeg_camera)
                from services import mjpeg_camera as cam
                lm = [types.SimpleNamespace(x=r[0], y=r[1], z=r[2], visibility=r[3]) for r in mp]
                live.update(cam._config_extra_angles(lm, (H, W, 3), cfg["legacy_names"][0]))
                ang = A.config_joint_angles(self.new_skel(mp), cfg)
                for patient_side in ("left", "right", "both"):
                    stored = {"left": "right", "right": "left", "both": "both"}[patient_side]
                    want = metrics.compute_primary_angle(live, cfg["legacy_names"][0], stored)
                    got = float(A.primary_rom(ang, cfg, patient_side))
                    # extra joints are rounded to 0.1 degree like the fixed live angles' display
                    self.assertAlmostEqual(got, want, places=6 if not live.keys() - set(self.live_angles(mp)) else 1,
                                           msg=f"{cfg['id']} {patient_side}")


class ConfigAngleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = load_registry()
        cls.skel = build_skeleton(random_pose())

    def test_keys_follow_sides(self):
        cfg = self.reg.get("bicep_curl")
        cfg = dict(cfg, joints=[j for j in cfg["joints"] if j["primary"]])   # its cue-only joints aside
        self.assertEqual(set(A.config_joint_angles(self.skel, cfg)), {"left_elbow", "right_elbow"})
        self.assertEqual(set(A.config_joint_angles(self.skel, cfg, "left")), {"left_elbow"})
        with self.assertRaises(ValueError):
            A.config_joint_angles(self.skel, cfg, "middle")

    def test_center_joint(self):
        def f(c):
            c["joints"][0]["points"] = {"center": ["pelvis_center", "neck_base"]}
            c["joints"][0]["reference"] = "vertical"
            c["joints"][:] = c["joints"][:1]                                # drop cue-only joints
            c["cues"][:] = [q for q in c["cues"] if q["when"].get("phase") == "rep_end"]
        cfg = mutated("bicep_curl", f)
        self.assertEqual(validate_config(cfg, "bicep_curl").errors, [])
        out = A.config_joint_angles(self.skel, cfg, "left")
        self.assertEqual(set(out), {"elbow"})
        self.assertAlmostEqual(float(out["elbow"]),
                               float(A.compute_angle(self.skel, ("pelvis_center", "neck_base"), "vertical")))

    def test_hands_and_world_need_their_input(self):
        with self.assertRaises(ValueError):
            A.config_joint_angles(self.skel, self.reg.get("hand_grip"))
        cfg = mutated("bicep_curl", lambda c: c["joints"][0].update(plane="world_3d"))
        with self.assertRaises(ValueError):
            A.config_joint_angles(self.skel, cfg)
        self.assertIn("left_elbow", A.config_joint_angles(self.skel, cfg, world_skel=self.skel))

    def test_all_nan_frame_gives_nan_without_warning(self):
        cfg = self.reg.get("knee_flexion")
        skel = build_skeleton(np.full((3, 33, 4), np.nan))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rom = A.primary_rom(A.config_joint_angles(skel, cfg), cfg)
        self.assertTrue(np.isnan(rom).all())

    def test_primaries_must_share_rom(self):
        def f(c):
            extra = dict(c["joints"][0], id="elbow2", rom={"transform": "raw"})
            c["joints"].append(extra)
        errs = validate_config(mutated("bicep_curl", f), "bicep_curl").errors
        self.assertTrue(any("same 'rom' block" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
