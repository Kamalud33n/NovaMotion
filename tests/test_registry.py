import json
import shutil
import tempfile
import unittest
from pathlib import Path

from exercises.registry import ExerciseConfigError, Registry, load_registry
from tests._helpers import EX_DIR, load_config, mutated

EXPECTED_IDS = {
    "ankle_rehab", "balance", "hand_grip", "hip_rehab", "sit_to_stand", "seated_knee_extension",
    "knee_flexion", "shoulder_flexion", "shoulder_rehab", "squat",
    "bicep_curl", "lateral_raise", "side_bend",             # Stage 9: added as JSON only
    "balloon_pop", "rehab_runner",
}


class ShippedRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = load_registry()

    def test_all_configs_load(self):
        self.assertEqual(set(self.reg.ids()), EXPECTED_IDS)

    def test_find_by_legacy_name_is_case_insensitive(self):
        self.assertEqual(self.reg.find("knee flexion")["id"], "knee_flexion")
        self.assertEqual(self.reg.find("  Knee   Flexion ")["id"], "knee_flexion")
        self.assertEqual(self.reg.find("squat")["id"], "squat")

    def test_merged_exercises_keep_old_session_names(self):
        # Identical configs were merged; sessions saved under the old names still resolve.
        self.assertEqual(self.reg.find("Arm Raise")["id"], "shoulder_rehab")
        self.assertEqual(self.reg.find("Hand Rehab")["id"], "bicep_curl")
        self.assertEqual(self.reg.find("Elbow Rehab")["id"], "bicep_curl")
        self.assertEqual(self.reg.find("Lateral Raise")["id"], "lateral_raise")
        self.assertEqual(self.reg.find("Knee Rehab")["id"], "knee_flexion")
        self.assertEqual(self.reg.find("Leg Rehab")["id"], "knee_flexion")

    def test_find_game_by_stored_session_name(self):
        self.assertEqual(self.reg.find("Game: Balloon Pop")["id"], "balloon_pop")
        self.assertEqual(self.reg.find("Game: rehab_runner")["id"], "rehab_runner")

    def test_unknown_name(self):
        self.assertIsNone(self.reg.find("Moonwalk"))
        self.assertIsNone(self.reg.find(""))

    def test_category_filter(self):
        self.assertEqual({c["id"] for c in self.reg.list(category="game")}, {"balloon_pop", "rehab_runner"})

    def test_experimental_configs_carry_a_note(self):
        for cfg in self.reg.list(include_unsupported=True):
            if cfg["support"] != "supported":
                self.assertTrue(cfg.get("support_note"), cfg["id"])

    def test_every_config_states_it_is_not_clinically_validated(self):
        for cfg in self.reg.list(include_unsupported=True):
            self.assertTrue(any("not clinically validated" in s.lower() for s in cfg.get("limitations", [])), cfg["id"])

    def test_no_config_claims_dense_keypoints(self):
        for path in EX_DIR.rglob("*.json"):
            self.assertNotIn("113", path.read_text(encoding="utf-8"), path.name)


class TempDirRegistryTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)

    def write(self, cfg, name=None):
        (self.dir / f"{name or cfg['id']}.json").write_text(json.dumps(cfg), encoding="utf-8")

    def test_adding_an_exercise_is_one_file(self):
        def make_curl(c):
            c.update(id="bicep_curl", name="Bicep Curl", legacy_names=[])
        self.write(load_config("bicep_curl"))
        self.write(mutated("bicep_curl", make_curl))
        reg = load_registry(self.dir)
        self.assertEqual(reg.find("Bicep Curl")["id"], "bicep_curl")

    def test_unsupported_hidden_by_default(self):
        def f(c):
            c.update(support="unsupported", support_note="Lying down is not tracked.", start_position="supine")
        self.write(mutated("bicep_curl", f))
        reg = load_registry(self.dir)
        self.assertEqual(reg.list(), [])
        self.assertEqual(len(reg.list(include_unsupported=True)), 1)

    def test_invalid_file_stops_loading_and_names_the_file(self):
        self.write(mutated("bicep_curl", lambda c: c.update(camera_view="top")))
        with self.assertRaises(ExerciseConfigError) as cm:
            load_registry(self.dir)
        self.assertIn("bicep_curl.json", str(cm.exception))

    def test_broken_json_reported(self):
        (self.dir / "broken.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(ExerciseConfigError) as cm:
            load_registry(self.dir)
        self.assertIn("cannot read JSON", str(cm.exception))

    def test_schema_file_is_not_a_config(self):
        shutil.copy(EX_DIR / "_schema.json", self.dir / "_schema.json")
        self.assertEqual(len(load_registry(self.dir)), 0)

    def test_duplicate_legacy_name_rejected(self):
        a = load_config("knee_flexion")
        b = mutated("squat", lambda c: c["legacy_names"].append("Knee Rehab"))
        with self.assertRaises(ExerciseConfigError):
            Registry([a, b])


if __name__ == "__main__":
    unittest.main()
