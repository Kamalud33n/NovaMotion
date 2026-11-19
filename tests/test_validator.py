import unittest

from exercises.validator import SchemaError, check_structure, validate_config
from tests._helpers import load_config, mutated


def errors(cfg, stem=None):
    return validate_config(cfg, stem if stem is not None else cfg.get("id")).errors


class ValidConfigTests(unittest.TestCase):
    def test_reference_config_is_valid(self):
        res = validate_config(load_config("bicep_curl"), "bicep_curl")
        self.assertEqual(res.errors, [])


class StructureTests(unittest.TestCase):
    def assertError(self, cfg, fragment):
        errs = errors(cfg)
        self.assertTrue(any(fragment in e for e in errs), f"{fragment!r} not in {errs}")

    def test_unknown_field(self):
        self.assertError(mutated("bicep_curl", lambda c: c.update(colour="red")), "unknown field 'colour'")

    def test_missing_required(self):
        self.assertError(mutated("bicep_curl", lambda c: c.pop("session")), "missing required field 'session'")

    def test_bool_is_not_integer(self):
        self.assertError(mutated("bicep_curl", lambda c: c["session"].update(target_reps=True)), "expected integer")

    def test_enum(self):
        self.assertError(mutated("bicep_curl", lambda c: c.update(camera_view="top")), "is not one of")

    def test_pattern(self):
        self.assertError(mutated("bicep_curl", lambda c: c.update(id="Elbow Rehab")), "does not match")

    def test_range(self):
        self.assertError(mutated("bicep_curl", lambda c: c["visibility"].update(min_visibility=1.5)), "maximum")

    def test_schema_keywords_must_be_implemented(self):
        with self.assertRaises(SchemaError):
            check_structure({}, {"type": "object", "oneOf": []})


class SemanticTests(unittest.TestCase):
    def assertError(self, cfg, fragment, stem=None):
        errs = errors(cfg, stem)
        self.assertTrue(any(fragment in e for e in errs), f"{fragment!r} not in {errs}")

    def test_id_must_match_file_name(self):
        self.assertError(load_config("bicep_curl"), "must equal the file name", stem="other")

    def test_unknown_landmark(self):
        cfg = mutated("bicep_curl", lambda c: c["joints"][0]["points"].update(left=["left_shoulder", "left_elbo", "left_wrist"]))
        self.assertError(cfg, "unknown pose point 'left_elbo'")

    def test_point_on_wrong_side(self):
        cfg = mutated("bicep_curl", lambda c: c["joints"][0]["points"].update(left=["left_shoulder", "right_elbow", "left_wrist"]))
        self.assertError(cfg, "belongs to the other side")

    def test_derived_points_allowed(self):
        cfg = mutated("bicep_curl", lambda c: c["joints"][0]["points"].update(left=["neck_base", "left_shoulder", "left_elbow"]))
        self.assertEqual(errors(cfg), [])

    def test_missing_side_for_allowed_sides(self):
        cfg = mutated("bicep_curl", lambda c: c["joints"][0]["points"].pop("right"))
        self.assertError(cfg, "missing 'right'")

    def test_two_point_joint_needs_reference(self):
        cfg = mutated("bicep_curl", lambda c: c["joints"][0]["points"].update(
            left=["left_shoulder", "left_elbow"], right=["right_shoulder", "right_elbow"]))
        self.assertError(cfg, "needs 'reference'")

    def test_supine_cannot_be_supported(self):
        self.assertError(mutated("bicep_curl", lambda c: c.update(start_position="supine")), "cannot be 'supported'")

    def test_unreliable_tag_cannot_be_supported(self):
        cfg = mutated("bicep_curl", lambda c: c["movement_tags"].append("forearm_rotation"))
        self.assertError(cfg, "cannot be 'supported'")

    def test_unsupported_needs_note(self):
        cfg = mutated("bicep_curl", lambda c: c.update(support="unsupported"))
        self.assertError(cfg, "support_note")

    def test_valley_below_peak(self):
        cfg = mutated("bicep_curl", lambda c: c["rep_detection"].update(valley_pct=0.9))
        self.assertError(cfg, "valley_pct must be below peak_pct")

    def test_weights_sum_to_one(self):
        cfg = mutated("bicep_curl", lambda c: c["scoring"]["weights"].update(dtw=0.5))
        self.assertError(cfg, "must sum to 1.0")

    def test_dtw_without_baseline_is_warning(self):
        def f(c):
            c["scoring"]["weights"] = {"range": 0.5, "stability": 0.15, "smoothness": 0.15, "dtw": 0.2}
        res = validate_config(mutated("bicep_curl", f), "bicep_curl")
        self.assertEqual(res.errors, [])
        self.assertTrue(any("baseline" in w for w in res.warnings))

    def test_cue_angle_metric_needs_joint(self):
        cfg = mutated("bicep_curl", lambda c: c["cues"][0]["when"].update(metric="angle:knee"))
        self.assertError(cfg, "no joint 'knee'")

    def test_cue_range_value(self):
        cfg = mutated("bicep_curl", lambda c: c["cues"][0]["when"].update(op="inside"))
        self.assertError(cfg, "use [min, max]")

    def test_game_needs_engine_method(self):
        cfg = mutated("bicep_curl", lambda c: c.update(category="game"))
        self.assertError(cfg, "/game: required")

    def test_rom_pct_cue_needs_reps(self):
        self.assertError(mutated("bicep_curl", lambda c: c.update(rep_detection={"method": "none"})), "rom_pct needs")

    def test_baseline_path_is_per_exercise(self):
        cfg = mutated("bicep_curl", lambda c: c["baseline"].update(file="baselines/squat/ref.npz"))
        self.assertError(cfg, "must live under baselines/bicep_curl/")

    def test_baseline_path_traversal_rejected(self):
        cfg = mutated("bicep_curl", lambda c: c["baseline"].update(file="baselines/elbow_rehab/../../x.npz"))
        self.assertError(cfg, "does not match")

    def test_hands_tracker_uses_hand_names(self):
        cfg = mutated("hand_grip", lambda c: c["required_landmarks"].append("left_wrist"))
        self.assertError(cfg, "unknown hands point 'left_wrist'")


if __name__ == "__main__":
    unittest.main()
