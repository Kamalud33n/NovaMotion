"""Stage 3: One Euro filter, visibility gate, bone-length constraint, stabiliser."""
import unittest

import numpy as np

from core.filters.bones import BONES, BoneLengthModel
from core.filters.one_euro import OneEuroFilter
from core.filters.stabilizer import HELD, HIDDEN, VISIBLE, PoseStabilizer, stabilize_series
from core.filters.visibility import VisibilityGate

RNG = np.random.default_rng(3)
FPS = 30.0


class OneEuroTests(unittest.TestCase):
    def test_first_value_passes_and_constant_stays(self):
        f = OneEuroFilter()
        self.assertEqual(float(f(0.0, 5.0)), 5.0)
        for i in range(1, 30):
            self.assertAlmostEqual(float(f(i / FPS, 5.0)), 5.0)

    def test_removes_jitter_when_still(self):
        f = OneEuroFilter(min_cutoff=1.0, beta=0.3)
        noisy = 0.5 + RNG.normal(0, 0.01, 300)
        out = np.array([float(f(i / FPS, v)) for i, v in enumerate(noisy)])
        self.assertLess(np.std(out[30:]), np.std(noisy[30:]) / 3)

    def test_follows_a_step_quickly(self):
        f = OneEuroFilter(min_cutoff=1.2, beta=0.4)
        out = [float(f(i / FPS, 0.0 if i < 30 else 1.0)) for i in range(60)]
        self.assertGreater(out[30 + 15], 0.95)          # within half a second

    def test_more_beta_less_lag(self):
        def lag(beta):
            f = OneEuroFilter(min_cutoff=0.5, beta=beta)
            ys = [float(f(i / FPS, i / FPS)) for i in range(60)]     # ramp, 1 unit / s
            return (59 / FPS) - ys[-1]
        self.assertLess(lag(5.0), lag(0.0))

    def test_vector_nan_and_reset(self):
        f = OneEuroFilter()
        f(0.0, [0.0, 0.0])
        y = f(1 / FPS, [1.0, np.nan])
        self.assertTrue(0 < y[0] < 1)
        self.assertTrue(np.isnan(y[1]))
        self.assertEqual(f(2 / FPS, [1.0, 7.0])[1], 7.0)        # restarted value snaps
        f.reset(np.array([True, False]))
        self.assertEqual(f(3 / FPS, [9.0, 7.0])[0], 9.0)

    def test_same_timestamp_and_bad_params(self):
        f = OneEuroFilter()
        f(0.0, 1.0)
        self.assertEqual(float(f(0.0, 9.0)), 1.0)
        with self.assertRaises(ValueError):
            OneEuroFilter(min_cutoff=0)


class VisibilityGateTests(unittest.TestCase):
    def test_hysteresis(self):
        g = VisibilityGate(1, v_on=0.6, v_off=0.4)
        seq = [0.5, 0.65, 0.5, 0.42, 0.35, 0.5, 0.61]
        self.assertEqual([bool(g.update([v])[0]) for v in seq], [False, True, True, True, False, False, True])

    def test_nan_is_not_visible(self):
        self.assertFalse(VisibilityGate(1).update([np.nan])[0])
        with self.assertRaises(ValueError):
            VisibilityGate(1, v_on=0.3, v_off=0.5)


class BoneLengthTests(unittest.TestCase):
    def setUp(self):
        self.bone = BONES[0]                                   # left shoulder -> left elbow
        self.vis = np.ones(33, dtype=bool)

    def pts(self, length):
        p = np.zeros((33, 3))
        p[self.bone[1]] = (length, 0, 0)
        for parent, child in BONES[1:]:                        # keep other bones at length 1
            if parent != self.bone[1]:
                p[child] = p[parent] + (0, 1, 0)
        return p

    def learn(self, model):
        for _ in range(20):
            self.assertFalse(model.check(self.pts(1.0), self.vis)[self.bone[1]])

    def test_flags_stretch_and_shrink_in_3d(self):
        m = BoneLengthModel(tolerance=0.3)
        self.learn(m)
        self.assertTrue(m.check(self.pts(1.5), self.vis)[self.bone[1]])
        self.assertTrue(m.check(self.pts(0.5), self.vis)[self.bone[1]])
        self.assertFalse(m.check(self.pts(1.2), self.vis)[self.bone[1]])

    def test_2d_allows_foreshortening(self):
        m = BoneLengthModel(tolerance=0.3, allow_shorter=True)
        self.learn(m)
        self.assertFalse(m.check(self.pts(0.3), self.vis)[self.bone[1]])
        self.assertTrue(m.check(self.pts(1.6), self.vis)[self.bone[1]])

    def test_no_judgement_before_enough_samples(self):
        m = BoneLengthModel(min_samples=15)
        self.assertFalse(m.check(self.pts(5.0), self.vis).any())
        self.assertIsNone(m.reference(self.bone))


def standing_pose(vis=0.9):
    """Synthetic pose with body-sized bones (~0.1-0.5 units), so 0.005 jitter is ~1-5 %."""
    p = np.zeros((33, 4))
    p[:, 0] = np.linspace(0.0, 3.0, 33)
    p[:, 1] = np.linspace(0.0, 6.0, 33)
    p[:, 3] = vis
    return p


class StabilizerTests(unittest.TestCase):
    def test_visible_points_are_smoothed(self):
        st = PoseStabilizer()
        base = standing_pose()
        outs = []
        for i in range(90):
            noisy = base.copy()
            noisy[:, :2] += RNG.normal(0, 0.005, (33, 2))
            out, state = st.update(i / FPS, noisy)
            outs.append(out[:, :2])
            self.assertTrue((state == VISIBLE).all())
        jit = np.std(np.array(outs)[30:] - base[:, :2], axis=0).mean()
        self.assertLess(jit, 0.005 / 2)

    def test_hold_then_hide(self):
        st = PoseStabilizer(hold_s=0.5)
        p = standing_pose()
        for i in range(10):
            last, _ = st.update(i / FPS, p)
        q = p.copy()
        q[15, :2] = (0.99, 0.99)                               # wrist jumps while invisible
        q[15, 3] = 0.1
        out, state = st.update(10 / FPS, q)
        self.assertEqual(state[15], HELD)
        np.testing.assert_allclose(out[15, :2], last[15, :2])  # last good position, not the guess
        out, state = st.update(10 / FPS + 0.6, q)
        self.assertEqual(state[15], HIDDEN)
        np.testing.assert_allclose(out[15, :2], (0.99, 0.99))  # raw guess, flagged hidden

    def test_held_arm_stays_attached_when_body_moves(self):
        from core.pose.landmarks import POSE_INDEX as I
        st = PoseStabilizer(hold_s=0.5, smooth=False)
        p = standing_pose()
        for i in range(5):
            st.update(i / FPS, p)
        offset = p[I["left_elbow"], :2] - p[I["left_shoulder"], :2]
        q = p.copy()
        q[:, :2] += (0.4, 0.1)                                 # whole body steps sideways...
        for n in ("left_elbow", "left_wrist"):                 # ...while the left arm is lost
            q[I[n], 3] = 0.1
        out, state = st.update(5 / FPS, q)
        self.assertEqual(state[I["left_elbow"]], HELD)
        np.testing.assert_allclose(out[I["left_elbow"], :2] - out[I["left_shoulder"], :2], offset)
        np.testing.assert_allclose(out[I["left_wrist"], :2] - out[I["left_elbow"], :2],
                                   p[I["left_wrist"], :2] - p[I["left_elbow"], :2])

    def test_nobody_found_holds_briefly(self):
        st = PoseStabilizer(hold_s=0.5)
        for i in range(5):
            st.update(i / FPS, standing_pose())
        _, state = st.lost(5 / FPS)
        self.assertTrue((state == HELD).all())
        _, state = st.lost(5 / FPS + 1.0)
        self.assertTrue((state == HIDDEN).all())

    def test_stretched_limb_is_held_with_world_landmarks(self):
        st = PoseStabilizer()
        p = standing_pose()
        w = np.zeros((33, 4))
        w[:, 1] = np.arange(33) * 0.1
        for i in range(30):
            st.update(i / FPS, p, w)
        w2 = w.copy()
        child = BONES[0][1]
        w2[child, 1] += 0.5                                    # upper arm suddenly 6x longer
        _, state = st.update(30 / FPS, p, w2)
        self.assertEqual(state[child], HELD)

    def test_series_matches_frame_by_frame(self):
        frames = np.stack([standing_pose() + RNG.normal(0, 0.003, (33, 4)) * [1, 1, 0, 0] for _ in range(20)])
        frames[7] = np.nan                                     # a missing frame
        t = np.arange(20) / FPS
        out, state = stabilize_series(frames, t)
        st = PoseStabilizer()
        for i in range(20):
            o, s = st.update(t[i], frames[i])
            np.testing.assert_allclose(out[i], o)
            np.testing.assert_array_equal(state[i], s)
        self.assertTrue((state[7] == HELD).all())

    def test_smooth_off_passes_positions_through(self):
        st = PoseStabilizer(smooth=False)
        p = standing_pose()
        for i in range(5):
            q = p + RNG.normal(0, 0.01, (33, 4)) * [1, 1, 0, 0]
            out, state = st.update(i / FPS, q)
            np.testing.assert_allclose(out, q)

    def test_shape_check(self):
        with self.assertRaises(ValueError):
            PoseStabilizer().update(0.0, np.zeros((32, 4)))


if __name__ == "__main__":
    unittest.main()
