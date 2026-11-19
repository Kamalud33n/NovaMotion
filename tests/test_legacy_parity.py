"""The configs must describe exactly what the hardcoded code does today (Stage 1 is a
no-behaviour-change step). These tests compare each config with services/metrics.py,
services/mjpeg_camera.py, templates/session.html and game/registry.py."""
import ast
import re
import unittest

from core.pose.landmarks import HAND_INDEX, POSE_INDEX, mediapipe_name, side_of
from core.pose.rom import angle_to_rom
from exercises.registry import load_registry
from services import metrics
from tests._helpers import ROOT, module_literals

# exercise names saved before the clinical renaming (the old name rules only knew these)
OLD_NAMES = {"Shoulder Rehab", "Arm Raise", "Shoulder Flexion", "Elbow Rehab", "Hand Rehab", "Knee Flexion",
             "Knee Rehab", "Leg Rehab", "Hip Rehab", "Ankle Rehab", "Squat", "Balance Exercise",
             "Hand Grip Exercise"}

# exercises that existed before Stage 9 (the ones the old hard-coded rules covered)
LEGACY_IDS = {"ankle_rehab", "balance", "bicep_curl", "hand_grip", "hip_rehab", "knee_flexion",
              "shoulder_flexion", "shoulder_rehab", "squat"}


class LandmarkTableTests(unittest.TestCase):
    def setUp(self):
        self.cfg_ns = module_literals(ROOT / "config.py", {"KEY_LANDMARKS", "HAND_LANDMARKS"})

    def test_pose_indices_match_config_py(self):
        self.assertEqual(len(POSE_INDEX), 33)
        for name, idx in self.cfg_ns["KEY_LANDMARKS"].items():
            self.assertEqual(POSE_INDEX[name], idx, name)

    def test_hand_indices_match_config_py(self):
        self.assertEqual(HAND_INDEX, self.cfg_ns["HAND_LANDMARKS"])

    def test_mirrored_side_mapping(self):
        self.assertEqual(mediapipe_name("left_knee"), "right_knee")
        self.assertEqual(mediapipe_name("right_wrist"), "left_wrist")
        self.assertEqual(mediapipe_name("nose"), "nose")
        self.assertEqual(mediapipe_name("left_knee", mirrored=False), "left_knee")
        self.assertEqual(side_of("pelvis_center"), "center")


class RomTests(unittest.TestCase):
    def test_transforms(self):
        self.assertEqual(angle_to_rom(30, "raw"), 30)
        self.assertEqual(angle_to_rom(30, "inverted"), 150)
        self.assertEqual(angle_to_rom(60, "abs_offset", 90), 30)
        self.assertEqual(angle_to_rom(200, "raw"), 180)
        self.assertIsNone(angle_to_rom(None, "raw"))
        with self.assertRaises(ValueError):
            angle_to_rom(10, "sideways")


class ExerciseParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = load_registry()
        # the exercises the old hard-coded rules covered (Stage 9 ones exist only as configs)
        cls.exercises = [c for c in cls.reg.list(include_unsupported=True)
                         if c["category"] != "game" and c["id"] in LEGACY_IDS]

    def test_dropdown_matches_configs(self):
        # The session page builds its dropdown from the registry (routers/pages.py); render
        # just that <select> and check every non-game exercise is offered once, by name.
        from jinja2 import Environment, FileSystemLoader
        from exercises.registry import grouped_exercises
        html = (ROOT / "templates" / "session.html").read_text(encoding="utf-8")
        block = re.search(r'<select id="exerciseType".*?</select>', html, re.S).group(0)
        out = Environment(loader=FileSystemLoader(str(ROOT / "templates"))).from_string(block).render(
            exercise_groups=grouped_exercises())
        options = re.findall(r'<option value="([^"]+)"', out)
        self.assertEqual(len(options), len(set(options)))
        self.assertEqual(set(options), {c["name"] for c in self.reg.list() if c["category"] != "game"})
        for c in self.exercises:
            self.assertEqual(c["name"], c["legacy_names"][0])   # saved sessions keep the same name

    def test_tracked_joints_match(self):
        for cfg in self.exercises:
            for name in cfg["legacy_names"]:
                got = set(metrics.tracked_joints(name, "both"))
                if cfg["tracker"] == "hands":
                    want = {j["id"] for j in cfg["joints"]}
                else:
                    want = {f"{p}_{j['id']}" for j in cfg["joints"] if j["primary"] for p in ("l", "r")}
                self.assertEqual(got, want, name)

    def test_rom_transform_matches(self):
        for cfg in self.exercises:
            prim = [j for j in cfg["joints"] if j["primary"]]
            if not prim:
                continue
            rom = prim[0]["rom"]
            for name in [n for n in cfg["legacy_names"] if n in OLD_NAMES]:
                for a in range(0, 181, 15):
                    self.assertAlmostEqual(metrics.angle_to_rom(float(a), name),
                                           angle_to_rom(float(a), rom["transform"], rom.get("offset", 0.0)),
                                           msg=f"{name} @ {a}")

    def test_primary_signal_matches(self):
        """compute_primary_angle with side 'both' == mean of the config's primary joints."""
        for cfg in self.exercises:
            for name in cfg["legacy_names"]:
                if cfg["rep_detection"]["method"] == "none":
                    self.assertIsNone(metrics.compute_primary_angle({"l_knee": 90.0}, name, "both"))
                    continue
                angles = {f"{p}_{j}": 10.0 for p in "lr" for j in ("shoulder", "elbow", "knee", "hip", "ankle")}
                prim = [j for j in cfg["joints"] if j["primary"]]
                raws = []
                for k, j in enumerate(cfg["joints"]):
                    if cfg["tracker"] == "hands":
                        angles[j["id"]] = 40.0 + 20 * k
                        if j["primary"]:
                            raws.append(angles[j["id"]])
                    else:
                        angles[f"l_{j['id']}"], angles[f"r_{j['id']}"] = 100.0, 60.0
                        raws.append(80.0)
                rom = prim[0]["rom"]
                want = angle_to_rom(sum(raws) / len(raws), rom["transform"], rom.get("offset", 0.0))
                self.assertAlmostEqual(metrics.compute_primary_angle(angles, name, "both"), want, msg=name)

    def test_rep_thresholds_match(self):
        """Drive the real rep counter with probes just around the config's thresholds."""
        for cfg in self.exercises:
            rd = cfg["rep_detection"]
            if rd["method"] != "peak_valley":
                continue
            target = 100.0
            peak, valley = rd["peak_pct"] * target, rd["valley_pct"] * target
            m = metrics.MetricsState()

            def feed(v, n=rd["smoothing_window"]):
                r = 0
                for _ in range(n):
                    r = m.update_rep_count(v, target)
                return r
            self.assertEqual(feed(0.0), 0)
            self.assertEqual(feed(peak - 1), 0, cfg["id"])
            self.assertEqual(feed(peak + 1), 1, cfg["id"])
            feed(valley + 1)
            self.assertEqual(feed(peak + 1), 1, f"{cfg['id']}: must not re-arm above valley")
            feed(valley - 1)
            self.assertEqual(feed(peak + 1), 2, cfg["id"])

    def test_window_and_weight_constants_match(self):
        for cfg in self.exercises:
            rd = cfg["rep_detection"]
            if rd["method"] != "peak_valley":
                continue
            self.assertEqual(rd["attempt_start_pct"], metrics._WIN_START_FRAC)
            self.assertEqual(rd["attempt_rest_pct"], metrics._WIN_REST_FRAC)
            self.assertEqual(rd["incomplete_min_pct"], metrics._INCOMPLETE_FRAC)
            # Stage 6: the baseline match has a weight; WITHOUT a baseline it drops out and the
            # other three, rescaled, must be exactly the pre-Stage-6 formula (0.6 / 0.2 / 0.2)
            w = cfg["scoring"]["weights"]
            rest = w["range"] + w["stability"] + w["smoothness"]
            for got, want in ((w["range"] / rest, metrics._REP_W_RANGE), (w["stability"] / rest, metrics._REP_W_STAB),
                              (w["smoothness"] / rest, metrics._REP_W_SMOOTH)):
                self.assertAlmostEqual(got, want, places=9, msg=cfg["id"])
            self.assertGreater(w["dtw"], 0, cfg["id"])

    def test_live_scores_unchanged_without_baseline(self):
        """A full rep scored by the config-driven counter equals the old fixed-weight formula."""
        m = metrics.MetricsState()
        m.set_exercise_state("Elbow Rehab", 90, "both")
        for v in [0, 0, 0, 10, 30, 60, 80, 95, 90, 70, 40, 20, 0, 0, 0]:
            m.update_rep_count(float(v), 90)
        d = m.get_rep_scoring()["rep_details"][0]
        rng = min(100.0, d["rom"] / 90 * 100)
        old = 0.6 * rng + 0.2 * d["stability"] + 0.2 * d["smoothness"]
        self.assertAlmostEqual(d["score"], round(old, 1), places=6)
        self.assertIsNone(d["match"])

    def test_counter_reads_the_exercise_config(self):
        """Changing a config threshold changes live counting (no hardcoded thresholds left)."""
        import copy
        real = metrics._config_for
        cfg = copy.deepcopy(real("Elbow Rehab"))
        cfg["rep_detection"]["peak_pct"] = 0.95                # rep needs 95 % of target now
        try:
            metrics._config_for = lambda name: cfg
            m = metrics.MetricsState()
            m.set_exercise_state("Elbow Rehab", 100, "both")
            for v in [0, 0, 0, 88, 88, 88, 0, 0, 0]:            # 88 % passes 80 % but not 95 %
                m.update_rep_count(float(v), 100)
            self.assertEqual(m.get_rep_count(), 0)
        finally:
            metrics._config_for = real
        m = metrics.MetricsState()
        m.set_exercise_state("Elbow Rehab", 100, "both")
        for v in [0, 0, 0, 88, 88, 88, 0, 0, 0]:
            m.update_rep_count(float(v), 100)
        self.assertEqual(m.get_rep_count(), 1)

    def test_required_landmarks_match_drawn_joints(self):
        # Stage 9: the drawn joints come from the config, so import the real module
        # (it loads MediaPipe but touches no database).
        from services import mjpeg_camera as cam
        ns = {"_get_active_connections": cam._get_active_connections,
              "_VISIBILITY_THRESHOLD": cam._VISIBILITY_THRESHOLD}
        for cfg in self.exercises:
            self.assertEqual(cfg["visibility"]["min_visibility"], ns["_VISIBILITY_THRESHOLD"])
            if cfg["tracker"] != "pose":
                continue
            # Only the live name: merged old names (e.g. "Hand Rehab") are kept so saved
            # sessions resolve, but they are no longer offered for a new session.
            name = cfg["legacy_names"][0]
            pts = {p for pair in ns["_get_active_connections"](name, "both") for p in pair}
            self.assertEqual(pts, set(cfg["required_landmarks"]), name)

    def test_feedback_rules_match(self):
        # The old code's rules: ROM < 90 % of target, then stability < 70, then smoothness < 70.
        # The wording is per exercise now ("Raise your arm higher", "Go a little deeper"...).
        want = [("rom_pct", "<", 90), ("stability", "<", 70), ("smoothness", "<", 70)]
        for cfg in self.exercises:
            if cfg["id"] not in LEGACY_IDS or cfg["rep_detection"]["method"] != "peak_valley":
                continue
            got = [(c["when"]["metric"], c["when"]["op"], c["when"]["value"])
                   for c in cfg["cues"] if c["when"].get("phase") == "rep_end"]
            self.assertEqual(got, want, cfg["id"])


class GameParityTests(unittest.TestCase):
    def test_games_match_game_registry(self):
        tree = ast.parse((ROOT / "game" / "registry.py").read_text(encoding="utf-8"))
        games = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "GAMES")
        reg = load_registry()
        code_ids = set()
        for key, val in zip(games.keys, games.values):
            gid = key.value
            code_ids.add(gid)
            entry = {k.value: v.value for k, v in zip(val.keys, val.values) if isinstance(v, ast.Constant)}
            cfg = reg.get(gid)
            self.assertIsNotNone(cfg, gid)
            self.assertEqual(cfg["name"], entry["label"])
            self.assertEqual(cfg["description"], entry["description"].replace("—", "-"))
            self.assertEqual(cfg["game"], {"engine": gid, "target_metric": entry["target_metric"],
                                           "target_label": entry["target_label"],
                                           "target_default": entry["target_default"]})
        self.assertEqual(code_ids, {c["id"] for c in reg.list(category="game", include_unsupported=True)})


if __name__ == "__main__":
    unittest.main()
