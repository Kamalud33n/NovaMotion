import math
import types
import unittest

from core.pose.landmarks import POSE_LANDMARKS
from services.live_cues import LiveCues, phase_for

IDX = {n: i for i, n in enumerate(POSE_LANDMARKS)}


def body(lean_deg=0.0, shoulder_drop=0.0, hips_visible=True):
    """33 MediaPipe-like landmarks (x, y in 0..1, frame 640x480), standing, trunk leaning
    sideways by lean_deg around the hips; shoulder_drop lowers one shoulder (image units)."""
    pts = {n: (0.5, 0.5) for n in POSE_LANDMARKS}
    hip_y, trunk = 0.65, 0.30
    dx = math.sin(math.radians(lean_deg)) * trunk * 480 / 640
    dy = math.cos(math.radians(lean_deg)) * trunk
    for side, sx in (("left", 0.06), ("right", -0.06)):
        pts[f"{side}_hip"] = (0.5 + sx, hip_y)
        pts[f"{side}_knee"] = (0.5 + sx, 0.80)
        pts[f"{side}_ankle"] = (0.5 + sx, 0.95)
        drop = shoulder_drop if side == "left" else 0.0
        pts[f"{side}_shoulder"] = (0.5 + sx * 1.6 + dx, hip_y - dy + drop)
        pts[f"{side}_elbow"] = (0.5 + sx * 2.2 + dx, hip_y - dy + 0.15)
        pts[f"{side}_wrist"] = (0.5 + sx * 2.4 + dx, hip_y - dy + 0.28)
    pts["nose"] = (0.5 + dx * 1.2, hip_y - dy - 0.10)
    out = []
    for n in POSE_LANDMARKS:
        x, y = pts[n]
        vis = 0.0 if (not hips_visible and n.endswith("_hip")) else 0.99
        out.append(types.SimpleNamespace(x=x, y=y, z=0.0, visibility=vis))
    return out


def run(lc, exercise, frames, fps=20.0, **kw):
    fired = []
    for i in range(frames):
        t = i / fps
        got = lc.update(t, body(**kw), (480, 640, 3), exercise, "both",
                        {"rom_pct": 50.0, "stability": 95.0, "smoothness": 95.0, "balance": 95.0})
        fired += [(round(t, 2), c["message"]) for c in got]
    return fired


class LiveCueTests(unittest.TestCase):
    def test_upright_gives_no_cue(self):
        self.assertEqual(run(LiveCues(), "Shoulder Rehab", 60, lean_deg=3), [])

    def test_lean_fires_once_after_hold_then_cools_down(self):
        lc = LiveCues()
        fired = run(lc, "Shoulder Rehab", 200, lean_deg=25)          # 10 s of leaning
        self.assertEqual([m for _, m in fired], ["Keep your back straight"] * 2)
        self.assertAlmostEqual(fired[0][0], 1.0, places=1)            # for_s = 1.0
        self.assertAlmostEqual(fired[1][0] - fired[0][0], 8.0, places=1)   # cooldown_s = 8
        self.assertEqual([c["n"] for c in lc.snapshot()], [1, 2])

    def test_old_exercise_names_use_the_same_cues(self):
        self.assertEqual(len(run(LiveCues(), "Arm Raise", 40, lean_deg=25)), 1)

    def test_hidden_hips_mean_no_trunk_cue(self):
        self.assertEqual(run(LiveCues(), "Shoulder Rehab", 60, lean_deg=25, hips_visible=False), [])

    def test_squat_chest_up(self):
        self.assertEqual(run(LiveCues(), "Squat", 60, lean_deg=30), [])          # normal forward lean
        self.assertEqual([m for _, m in run(LiveCues(), "Squat", 60, lean_deg=60)], ["Keep your chest up"])

    def test_exercise_without_live_cues_and_reset(self):
        lc = LiveCues()
        self.assertEqual(run(lc, "Balance Exercise", 60, lean_deg=30), [])
        run(lc, "Shoulder Rehab", 40, lean_deg=25)
        lc.reset()
        self.assertEqual(lc.snapshot(), [])

    def test_no_person_resets_the_hold_timer(self):
        lc = LiveCues()
        for i in range(15):                                   # 0.75 s of leaning
            lc.update(i / 20, body(lean_deg=25), (480, 640, 3), "Shoulder Rehab", "both", {})
        lc.update(0.8, None, (480, 640, 3), "Shoulder Rehab", "both", {})   # nobody this frame
        got = [lc.update(0.85 + i / 20, body(lean_deg=25), (480, 640, 3), "Shoulder Rehab", "both", {})
               for i in range(10)]                            # 0.5 s more: not 1 s continuous yet
        self.assertEqual(sum(len(g) for g in got), 0)

    def test_phase(self):
        self.assertEqual(phase_for(None), "any")
        self.assertEqual(phase_for(90), "peak")
        self.assertEqual(phase_for(5), "valley")
        self.assertEqual(phase_for(50), "moving")


if __name__ == "__main__":
    unittest.main()
