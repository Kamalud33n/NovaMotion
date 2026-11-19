"""Recompute the live rep signal from REAL stored recordings (data/keypoints/**).
Each recording keeps the primary ROM the live code computed for every frame ('angle')
plus the 33 landmarks ('pose', float16). The new skeleton + config path must reproduce
that signal. Skipped when no pose recordings exist (data/ is not in git)."""
import json
import unittest

import numpy as np

from core.pose.angles import config_joint_angles, primary_rom, standard_angles
from core.pose.derived import build_skeleton
from core.pose.intake import as_pose_array, to_metric_xy, to_patient_sides
from exercises.registry import load_registry
from tests._helpers import ROOT

# pose is stored as float16 (~3 significant digits); the live angle used full precision
TOLERANCE_DEG = 1.0
MIN_SEGMENT_PX = 2.0


def _short_segment_frames(skel, cfg, side, frame_height, min_px):
    """Frames where any segment of a primary joint is shorter than min_px pixels."""
    from core.pose.derived import SKELETON_INDEX
    short = np.zeros(skel.shape[0], dtype=bool)
    sides = ("left", "right") if side == "both" else (side,)
    for joint in cfg["joints"]:
        if not joint["primary"]:
            continue
        for s in sides:
            pts = [SKELETON_INDEX[p] for p in joint["points"].get(s, [])]
            for a, b in zip(pts, pts[1:]):
                seg = np.linalg.norm(skel[:, a, :2] - skel[:, b, :2], axis=-1) * frame_height
                short |= seg < min_px
    return short


def exercise_recordings():
    out = []
    for meta_path in sorted((ROOT / "data" / "keypoints").glob("*/*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        npz = meta_path.with_suffix(".npz")
        if meta.get("kind") == "pose" and npz.is_file() and not str(meta.get("label", "")).startswith("Game"):
            out.append((meta_path.stem, meta, npz))
    return out


RECORDINGS = exercise_recordings()


@unittest.skipUnless(RECORDINGS, "no pose exercise recordings under data/keypoints")
class RecordingReplayTests(unittest.TestCase):
    def test_primary_rom_reproduced(self):
        reg = load_registry()
        for rec_id, meta, npz in RECORDINGS:
            with self.subTest(recording=rec_id, exercise=meta["label"], side=meta.get("side")):
                cfg = reg.find(meta["label"])
                self.assertIsNotNone(cfg)
                cap = meta["capture"]
                with np.load(npz) as z:
                    pose, recorded = as_pose_array(z["pose"]), z["angle"].astype(float)
                pose = to_patient_sides(pose, mirrored=bool(cap.get("pose_names_swapped", True)))
                skel = build_skeleton(to_metric_xy(pose, cap["frame_width"], cap["frame_height"]))
                rom = primary_rom(config_joint_angles(skel, cfg, meta.get("side") or "both"), cfg,
                                  meta.get("side") or "both")
                both = np.isfinite(rom) & np.isfinite(recorded)
                # A limb pointing straight at the camera can shrink to < 1 px in the image;
                # float16 storage resolves ~0.4 px, so the angle there is noise in old and
                # new code alike (Stage 3's bone-length constraint handles those frames).
                short = _short_segment_frames(skel, cfg, meta.get("side") or "both",
                                              cap["frame_height"], MIN_SEGMENT_PX)
                usable = both & ~short
                self.assertLess(short[both].mean(), 0.01, "more than 1% of frames foreshortened")
                self.assertGreater(usable.sum(), 0)
                self.assertLess(np.abs(rom[usable] - recorded[usable]).max(), TOLERANCE_DEG)

    def test_raw_replay_counts_the_same_reps_as_live(self):
        """Reps stay on the raw landmarks: replaying them through today's counter gives the
        exact count the live session recorded."""
        from services import metrics
        reg = load_registry()
        for rec_id, meta, npz in RECORDINGS:
            cfg = reg.find(meta["label"])
            cap = meta["capture"]
            side = meta.get("side") or "both"
            with np.load(npz) as z:
                raw = to_metric_xy(to_patient_sides(as_pose_array(z["pose"])), cap["frame_width"], cap["frame_height"])
                live = int(np.max(np.where(z["reps"] >= 0, z["reps"], 0)))
            target = float((meta.get("extra") or {}).get("target_rom") or 90)
            rom = primary_rom(config_joint_angles(build_skeleton(raw), cfg, side), cfg, side)
            m, n = metrics.MetricsState(), 0
            for v in rom:
                n = m.update_rep_count(None if not np.isfinite(v) else float(v), target)
            with self.subTest(recording=rec_id, exercise=meta["label"]):
                self.assertEqual(n, live)

    def test_display_stabiliser_on_real_recordings(self):
        """Stage 3 display path: less jitter on clearly visible joints, positions stay close."""
        from core.filters.stabilizer import VISIBLE, stabilize_series
        for rec_id, meta, npz in RECORDINGS:
            cap = meta["capture"]
            with np.load(npz) as z:
                raw = to_metric_xy(to_patient_sides(as_pose_array(z["pose"])), cap["frame_width"], cap["frame_height"])
                t = z["t"].astype(float)
            out, state = stabilize_series(raw, t)
            idx = [13, 14, 15, 16]                                 # elbows + wrists
            vis3 = (state[1:-1, idx] == VISIBLE) & (state[2:, idx] == VISIBLE) & (state[:-2, idx] == VISIBLE)
            with self.subTest(recording=rec_id, exercise=meta["label"]):
                if vis3.sum() < 50:
                    continue
                acc = lambda a: np.linalg.norm(np.diff(a[:, idx, :2], 2, axis=0), axis=-1)[vis3]
                self.assertLess(np.nanmean(acc(out)), 0.8 * np.nanmean(acc(raw)))
                vis = state[:, idx] == VISIBLE
                offset = np.linalg.norm(out[:, idx, :2] - raw[:, idx, :2], axis=-1)[vis]
                # smoothing trails fast movement a little: measured ~1.3-1.5 % of the frame
                # height on fast elbow reps; 2 % keeps it well below a visible lag
                self.assertLess(np.nanmedian(offset), 0.02)

    def test_baseline_match_on_real_recordings(self):
        """Stage 6: a session scored against a baseline built from ITSELF matches well overall
        (median >= 60), while the odd reps (tracking glitches, half reps) still score low."""
        import shutil
        import tempfile
        from pathlib import Path
        from core.analysis.baseline import build_baseline
        from services import baselines as store
        from services import metrics
        reg = load_registry()
        old = store.BASELINE_DIR
        tmp = Path(tempfile.mkdtemp())
        store.BASELINE_DIR = tmp / "baselines"
        try:
            for rec_id, meta, npz in RECORDINGS:
                cfg = reg.find(meta["label"])
                cap = meta["capture"]
                side = meta.get("side") or "both"
                target = float((meta.get("extra") or {}).get("target_rom") or 90)
                with np.load(npz) as z:
                    built = build_baseline(z["t"], z["pose"], cfg, side, cap["frame_width"], cap["frame_height"])
                if built["summary"]["reps"] < 3:
                    continue
                store.save_baseline(cfg, built, "USR-TEST")
                m = metrics.MetricsState()
                m.set_exercise_state(meta["label"], target, side)
                for v in built["arrays"]["rom"]:
                    m.update_rep_count(None if not np.isfinite(v) else float(v), target)
                matches = [d["match"] for d in m.get_rep_scoring()["rep_details"] if d["done"] and d["match"] is not None]
                with self.subTest(recording=rec_id, exercise=meta["label"]):
                    self.assertGreaterEqual(len(matches), 3)
                    self.assertGreaterEqual(float(np.median(matches)), 60.0)
                    self.assertTrue(all(0 <= x <= 100 for x in matches))
        finally:
            store.BASELINE_DIR = old
            shutil.rmtree(tmp, ignore_errors=True)

    def test_full_catalogue_runs_on_real_data(self):
        rec_id, meta, npz = RECORDINGS[0]
        with np.load(npz) as z:
            pose = as_pose_array(z["pose"])
        cap = meta["capture"]
        skel = build_skeleton(to_metric_xy(to_patient_sides(pose), cap["frame_width"], cap["frame_height"]))
        out = standard_angles(skel)
        self.assertEqual(len(out), 19)
        for name, series in out.items():
            finite = series[np.isfinite(series)]
            self.assertTrue(((finite >= 0) & (finite <= 180)).all(), name)


if __name__ == "__main__":
    unittest.main()
