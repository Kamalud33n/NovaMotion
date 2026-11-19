import itertools
import unittest

from core.analysis.cues import (CueEngine, DEFAULT_REP_END_CUES, GOOD_REP, condition_met,
                                rep_end_feedback)
from exercises.registry import load_registry


def legacy_feedback(done, range_pct, stab, smooth):
    """The hard-coded rules services/metrics.py used before Stage 7."""
    if not done:
        return f"Wrong rep - reached only {range_pct:.0f}% of target"
    if range_pct < 90:
        return "Raise higher"
    if stab < 70:
        return "Keep body steady"
    if smooth < 70:
        return "Move smoother"
    return "Good rep"


class RepEndParityTests(unittest.TestCase):
    def test_every_exercise_gives_the_old_message(self):
        reg = load_registry()
        values = [0, 45.5, 69.9, 70, 89.9, 90, 100, 130]
        from tests.test_legacy_parity import LEGACY_IDS
        for cfg in reg.list(include_unsupported=True):
            if cfg["category"] == "game" or cfg["id"] not in LEGACY_IDS:
                continue
            for done, r, st, sm in itertools.product([True, False], values, values, values):
                got = rep_end_feedback(cfg, {"rom_pct": r, "stability": st, "smoothness": sm}, done, r)
                old = legacy_feedback(done, r, st, sm)
                # same rule fires as in the old code; the wording is the exercise's own
                from core.analysis.cues import rep_end_cues
                by_msg = {c["message"]: c["when"]["metric"] for c in rep_end_cues(cfg)}
                old_metric = {"Raise higher": "rom_pct", "Keep body steady": "stability",
                              "Move smoother": "smoothness"}.get(old)
                if old_metric is None:
                    self.assertEqual(got, old, (cfg["id"], done, r, st, sm))      # "Good rep" / "Wrong rep ..."
                else:
                    self.assertEqual(by_msg.get(got), old_metric, (cfg["id"], done, r, st, sm))

    def test_config_without_cues_uses_defaults(self):
        self.assertEqual(rep_end_feedback({"cues": []}, {"rom_pct": 50, "stability": 90, "smoothness": 90}),
                         "Raise higher")
        self.assertEqual(rep_end_feedback(None, {"rom_pct": 95, "stability": 90, "smoothness": 90}), GOOD_REP)

    def test_config_order_is_priority(self):
        cfg = {"cues": [DEFAULT_REP_END_CUES[2], DEFAULT_REP_END_CUES[0]]}
        self.assertEqual(rep_end_feedback(cfg, {"rom_pct": 50, "smoothness": 10}), "Move smoother")

    def test_ops_and_missing_values(self):
        self.assertTrue(condition_met({"metric": "x", "op": "inside", "value": [10, 20]}, {"x": 10}))
        self.assertTrue(condition_met({"metric": "x", "op": "outside", "value": [10, 20]}, {"x": 21}))
        self.assertTrue(condition_met({"metric": "x", "op": ">=", "value": 5}, {"x": 5}))
        self.assertFalse(condition_met({"metric": "x", "op": "<", "value": 5}, {"x": None}))
        self.assertFalse(condition_met({"metric": "x", "op": "<", "value": 5}, {"x": float("nan")}))
        self.assertFalse(condition_met({"metric": "x", "op": "<", "value": 5}, {}))


class LiveRepPathTests(unittest.TestCase):
    def test_metrics_state_uses_config_messages(self):
        # services/metrics.py -> rep_end_feedback: a fallen-back attempt and a full rep
        from services.metrics import MetricsState
        m = MetricsState()
        for v in [0, 0, 0, 20, 40, 60, 70, 72, 60, 30, 5, 0, 0, 0, 30, 60, 95, 100, 95, 60, 20, 0, 0]:
            m.update_rep_count(float(v), 100)
        got = [(d["done"], d["feedback"]) for d in m.get_rep_scoring()["rep_details"]]
        self.assertEqual(got, [(False, "Wrong rep - reached only 70% of target"), (True, "Good rep")])


class ContinuousCueTests(unittest.TestCase):
    CFG = {"cues": [
        {"id": "lean_a", "group": "posture", "message": "Stand tall", "cooldown_s": 5,
         "when": {"metric": "angle:trunk", "op": ">", "value": 15, "for_s": 1.0}},
        {"id": "lean_b", "group": "posture", "message": "Do not lean", "cooldown_s": 0,
         "when": {"metric": "angle:trunk", "op": ">", "value": 10}},
        {"id": "at_top", "message": "Hold it", "cooldown_s": 0,
         "when": {"metric": "rom_pct", "op": ">=", "value": 95, "phase": "peak"}},
        DEFAULT_REP_END_CUES[0],
    ]}

    def run_frames(self, eng, frames):
        out = []
        for t, m, ph in frames:
            out += [(t, c["id"]) for c in eng.update(t, m, ph)]
        return out

    def test_rep_end_cues_are_not_continuous(self):
        self.assertNotIn("raise_higher", [c["id"] for c in CueEngine(self.CFG).cues])

    def test_for_s_cooldown_and_group(self):
        eng = CueEngine(self.CFG)
        frames = [(t / 10, {"angle:trunk": 20}, "moving") for t in range(0, 80)]
        fired = self.run_frames(eng, frames)
        ids = [i for _, i in fired]
        # lean_b (no for_s) fires first; lean_a takes the group from t=1.0 and then cools down 5 s
        self.assertEqual(fired[0], (0.0, "lean_b"))
        self.assertIn((1.0, "lean_a"), fired)
        self.assertIn((6.0, "lean_a"), fired)
        self.assertEqual(ids.count("lean_a"), 2)
        self.assertNotIn((1.0, "lean_b"), fired)         # one cue per group per frame

    def test_condition_must_hold_continuously(self):
        eng = CueEngine(self.CFG)
        frames = [(0.0, {"angle:trunk": 20}, "any"), (0.5, {"angle:trunk": 5}, "any"),
                  (0.9, {"angle:trunk": 20}, "any"), (1.5, {"angle:trunk": 20}, "any"),
                  (1.95, {"angle:trunk": 20}, "any")]
        self.assertNotIn("lean_a", [i for t, i in self.run_frames(eng, frames) if t < 1.9])

    def test_phase_filter(self):
        eng = CueEngine(self.CFG)
        self.assertEqual(eng.update(0, {"rom_pct": 99}, "moving"), [])
        self.assertEqual([c["id"] for c in eng.update(0.1, {"rom_pct": 99}, "peak")], ["at_top"])


if __name__ == "__main__":
    unittest.main()
