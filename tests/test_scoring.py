"""Stage 6: DTW match scoring, config-driven live scoring with a baseline, DB migration."""
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sqlalchemy import Column, Float, Integer, String, create_engine, inspect, text
from sqlalchemy.orm import declarative_base

from core.analysis.dtw import active_part, build_template, dtw_distance, match_score, resample
from db.migrations import runner
from exercises.registry import load_registry
from services import baselines as store
from services import metrics

REG = load_registry()


def rep_curve(peak=110.0, n=60, rest=5.0):
    t = np.linspace(0, 1, n)
    return rest + (peak - rest) * np.sin(np.pi * t) ** 2


class DtwTests(unittest.TestCase):
    def test_identical_is_zero(self):
        a = rep_curve()
        self.assertAlmostEqual(dtw_distance(a, a), 0.0)

    def test_speed_is_not_penalised_but_shape_is(self):
        tpl = resample(active_part(rep_curve()), 60)
        slow, _ = match_score(rep_curve(n=150), tpl, 11)
        low, _ = match_score(rep_curve(peak=80), tpl, 11)
        self.assertGreater(slow, 95)
        self.assertLess(low, slow - 10)

    def test_score_bounds_and_scale(self):
        tpl = resample(active_part(rep_curve()), 60)
        far, gap = match_score(rep_curve(peak=20), tpl, 11)
        self.assertEqual(far, 0.0)                      # gap > 3 tolerances
        self.assertGreater(gap, 33)
        same, gap0 = match_score(rep_curve(), tpl, 11)
        self.assertEqual((same, gap0), (100.0, 0.0))

    def test_too_short_or_no_template(self):
        tpl = resample(active_part(rep_curve()), 60)
        self.assertEqual(match_score([1.0, 2.0], tpl, 10), (None, None))
        self.assertEqual(match_score(rep_curve(), None, 10), (None, None))

    def test_template_from_baseline_reps(self):
        rom = np.concatenate([np.full(10, 5.0), rep_curve(), np.full(10, 5.0), rep_curve(peak=100), np.full(10, 5.0)])
        tpl = build_template(rom, [8, 78], [72, 142])
        self.assertEqual(tpl.shape, (60,))
        self.assertTrue(100 < np.max(tpl) < 110)        # average of the two peaks' shapes
        self.assertIsNone(build_template(rom, [], []))


class LiveScoringWithBaselineTests(unittest.TestCase):
    """MetricsState adds the baseline match to each finished rep, with the config weights."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.old_dir = store.BASELINE_DIR
        store.BASELINE_DIR = self.tmp / "baselines"
        self.addCleanup(setattr, store, "BASELINE_DIR", self.old_dir)
        cfg = REG.get("bicep_curl")
        rom = np.concatenate([np.full(10, 5.0), rep_curve(peak=95), np.full(10, 5.0), rep_curve(peak=95), np.full(10, 5.0)])
        built = {"arrays": {"t": np.arange(len(rom)) / 20.0, "rom": rom,
                            "rep_start": np.array([8, 78]), "rep_end": np.array([72, 142]),
                            "rep_peak": np.array([40, 110])},
                 "summary": {"exercise_id": "bicep_curl", "reps": 2}}
        store.save_baseline(cfg, built, "USR-TEST")

    def run_rep(self, peak):
        m = metrics.MetricsState()
        m.set_exercise_state("Elbow Rehab", 90, "both")
        for v in [0.0] * 4 + list(rep_curve(peak=peak, n=40)) + [0.0] * 4:
            m.update_rep_count(float(v), 90)
        return m.get_rep_scoring()

    def test_matching_rep_scores_high_and_counts_in_the_score(self):
        out = self.run_rep(95)
        d = out["rep_details"][0]
        self.assertIsNotNone(d["match"])
        self.assertGreater(d["match"], 85)
        self.assertEqual(out["rep_last_match"], d["match"])
        rng = min(100.0, d["rom"] / 90 * 100)
        want = (0.42 * rng + 0.14 * d["stability"] + 0.14 * d["smoothness"] + 0.30 * d["match"]) / 1.0
        self.assertAlmostEqual(d["score"], round(want, 1), places=6)

    def test_smaller_rep_matches_less(self):
        good = self.run_rep(95)["rep_details"][0]["match"]
        small = self.run_rep(75)["rep_details"][0]["match"]
        self.assertLess(small, good)

    def test_no_baseline_for_other_exercise(self):
        m = metrics.MetricsState()
        m.set_exercise_state("Knee Rehab", 90, "both")
        for v in [0.0] * 4 + list(rep_curve(peak=95, n=40)) + [0.0] * 4:
            m.update_rep_count(float(v), 90)
        self.assertIsNone(m.get_rep_scoring()["rep_details"][0]["match"])

    def test_template_cache_follows_re_recording(self):
        cfg = REG.get("bicep_curl")
        first = store.template_for(cfg)["peak"]
        rom = np.concatenate([np.full(10, 5.0), rep_curve(peak=60), np.full(10, 5.0)])
        import time
        time.sleep(0.02)
        store.save_baseline(cfg, {"arrays": {"rom": rom, "rep_start": np.array([8]), "rep_end": np.array([72]),
                                             "rep_peak": np.array([40]), "t": np.arange(len(rom)) / 20.0},
                                  "summary": {"reps": 1}}, "USR-TEST")
        self.assertLess(store.template_for(cfg)["peak"], first)


class MigrationTests(unittest.TestCase):
    def test_m0002_adds_dtw_score_and_keeps_rows(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        engine = create_engine(f"sqlite:///{(tmp / 'old.db').as_posix()}")
        self.addCleanup(engine.dispose)
        base = declarative_base()

        class OldExerciseResult(base):                   # the table as it was before Stage 6
            __tablename__ = "exercise_results"
            id = Column(Integer, primary_key=True)
            session_id = Column(String(50))
            accuracy = Column(Float)
        base.metadata.create_all(engine)
        with engine.begin() as c:
            c.execute(text("INSERT INTO exercise_results (session_id, accuracy) VALUES ('SES-OLD', 77.5)"))

        applied = runner.upgrade(engine)
        self.assertIn("m0002_rep_match_score", applied)
        cols = {c["name"] for c in inspect(engine).get_columns("exercise_results")}
        self.assertIn("dtw_score", cols)
        with engine.connect() as c:
            row = c.execute(text("SELECT session_id, accuracy, dtw_score FROM exercise_results")).one()
        self.assertEqual(tuple(row), ("SES-OLD", 77.5, None))     # old data untouched, new column NULL
        self.assertEqual(runner.upgrade(engine), [])              # idempotent

    def test_model_has_the_column(self):
        import ast
        from tests._helpers import ROOT
        src = (ROOT / "db" / "models.py").read_text(encoding="utf-8")
        self.assertIn("dtw_score", src)
        ast.parse(src)


if __name__ == "__main__":
    unittest.main()
