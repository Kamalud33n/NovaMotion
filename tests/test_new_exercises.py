"""Stage 9 proof: Bicep Curl, Lateral Raise and Side Bend exist only as JSON files
(exercises/*.json). Nothing in the code names them, yet the live path measures and
counts them: synthetic body movement -> live angles (services/mjpeg_camera) ->
primary ROM (services/metrics) -> rep counter -> rep feedback -> live posture cues."""
import math
import pathlib
import types
import unittest

from core.pose.landmarks import POSE_LANDMARKS
from exercises.registry import load_registry
from services import metrics
from services import mjpeg_camera as cam
from services.live_cues import LiveCues

ROOT = pathlib.Path(__file__).resolve().parents[1]
NEW = {"bicep_curl": "Bicep Curl", "lateral_raise": "Lateral Raise", "side_bend": "Side Bend"}
W, H = 640, 480


def body(arm_raise=0.0, elbow_bend=0.0, trunk_lean=0.0, upper_arm_out=0.0):
    """MediaPipe landmarks of a person facing the camera (mirrored frame, so MediaPipe 'left'
    is the patient's right). Angles in degrees: arm_raise = shoulder abduction of both arms,
    elbow_bend = forearm bend, trunk_lean = sideways lean, upper_arm_out = upper arm away from body."""
    k = H / W                                              # x units per y unit
    pts = {n: (0.5, 0.5) for n in POSE_LANDMARKS}
    hip_y, trunk = 0.70, 0.30
    lx = math.sin(math.radians(trunk_lean)) * trunk * k
    ly = math.cos(math.radians(trunk_lean)) * trunk
    for side, sx in (("left", 1), ("right", -1)):
        hx = 0.5 + sx * 0.05
        pts[f"{side}_hip"] = (hx, hip_y)
        pts[f"{side}_knee"] = (hx, 0.83)
        pts[f"{side}_ankle"] = (hx, 0.96)
        pts[f"{side}_foot_index"] = (hx + sx * 0.02, 0.98)
        sh = (0.5 + sx * 0.08 + lx, hip_y - ly)
        pts[f"{side}_shoulder"] = sh
        up = math.radians(arm_raise + upper_arm_out)       # 0 = arm hanging down
        el = (sh[0] + sx * math.sin(up) * 0.15 * k, sh[1] + math.cos(up) * 0.15)
        pts[f"{side}_elbow"] = el
        fa = up + sx * 0 + math.radians(elbow_bend)        # forearm turns forward/up with the bend
        pts[f"{side}_wrist"] = (el[0] + sx * math.sin(fa) * 0.13 * k, el[1] + math.cos(fa) * 0.13)
    pts["nose"] = (0.5 + lx * 1.2, hip_y - ly - 0.1)
    return [types.SimpleNamespace(x=pts[n][0], y=pts[n][1], z=0.0, visibility=0.99) for n in POSE_LANDMARKS]


def live_angles(lm, exercise):
    """The live angle dict, built the way services/mjpeg_camera.process_frame builds it."""
    from config import get_angle_2d, set_frame_size
    set_frame_size(W, H)
    a = {"l_elbow": get_angle_2d(lm[11], lm[13], lm[15]), "r_elbow": get_angle_2d(lm[12], lm[14], lm[16]),
         "l_knee": get_angle_2d(lm[23], lm[25], lm[27]), "r_knee": get_angle_2d(lm[24], lm[26], lm[28]),
         "l_hip": get_angle_2d(lm[11], lm[23], lm[25]), "r_hip": get_angle_2d(lm[12], lm[24], lm[26]),
         "l_shoulder": get_angle_2d(lm[23], lm[11], lm[13]), "r_shoulder": get_angle_2d(lm[24], lm[12], lm[14]),
         "l_ankle": get_angle_2d(lm[25], lm[27], lm[31]), "r_ankle": get_angle_2d(lm[26], lm[28], lm[32])}
    a.update(cam._config_extra_angles(lm, (H, W, 3), exercise))
    return a


def wave(reps, peak, frames_per_rep=40, rest=10):
    out = []
    for _ in range(reps):
        out += [0.0] * rest
        out += [peak * math.sin(math.pi * i / frames_per_rep) for i in range(frames_per_rep + 1)]
    return out + [0.0] * rest


def run(exercise, frames, side="both"):
    cfg = load_registry().find(exercise)
    target = cfg["targets"]["rom_deg"]["default"]
    m = metrics.MetricsState()
    m.set_exercise_state(exercise, target, side)
    roms = []
    for lm in frames:
        rom = metrics.compute_primary_angle(live_angles(lm, exercise), exercise, side)
        roms.append(rom)
        m.update_rep_count(rom, target)
    return m, roms


class NoCodeMentionsTests(unittest.TestCase):
    def test_new_exercises_are_config_only(self):
        files = [p for d in ("services", "routers", "core", "static", "templates")
                 for p in (ROOT / d).rglob("*") if p.suffix in (".py", ".js", ".html")]
        for eid, name in NEW.items():
            for p in files:
                text = p.read_text(encoding="utf-8", errors="ignore")
                self.assertNotIn(eid, text, f"{eid} named in {p}")          # config id
                self.assertNotIn(name, text, f"{name} named in {p}")        # display / saved name

    def test_offered_and_grouped(self):
        from exercises.registry import grouped_exercises
        groups = {label: [c["id"] for c in cfgs] for label, cfgs in grouped_exercises()}
        self.assertIn("bicep_curl", groups["Elbow"])
        self.assertIn("lateral_raise", groups["Shoulder"])
        self.assertIn("side_bend", groups["Trunk"])


class LivePathTests(unittest.TestCase):
    def test_bicep_curl_counts_reps(self):
        frames = [body(elbow_bend=v) for v in wave(4, 120)]
        m, roms = run("Bicep Curl", frames)
        self.assertEqual(m.get_rep_count(), 4)
        self.assertAlmostEqual(max(r for r in roms if r is not None), 120, delta=3)

    def test_lateral_raise_counts_reps(self):
        frames = [body(arm_raise=v) for v in wave(3, 95)]
        m, roms = run("Lateral Raise", frames)
        self.assertEqual(m.get_rep_count(), 3)
        # shoulders sit wider than the hips, so the hip-shoulder-elbow angle reads a few degrees more
        self.assertAlmostEqual(max(r for r in roms if r is not None), 95, delta=10)

    def test_side_bend_counts_both_directions(self):
        seq = wave(2, 30) + [-v for v in wave(2, 30)]       # two bends right, two left
        m, roms = run("Side Bend", [body(trunk_lean=v) for v in seq])
        self.assertEqual(m.get_rep_count(), 4)
        self.assertAlmostEqual(max(r for r in roms if r is not None), 30, delta=2)

    def test_too_small_side_bend_is_a_wrong_attempt(self):
        m, _ = run("Side Bend", [body(trunk_lean=v) for v in wave(1, 12)])
        details = m.get_rep_scoring()["rep_details"]
        self.assertEqual(m.get_rep_count(), 0)
        self.assertEqual([d["done"] for d in details], [False])
        self.assertTrue(details[0]["feedback"].startswith("Wrong rep"))

    def test_config_wording_reaches_the_patient(self):
        m, _ = run("Bicep Curl", [body(elbow_bend=v) for v in wave(1, 95)])   # 86% of 110: counted, short
        self.assertEqual([d["feedback"] for d in m.get_rep_scoring()["rep_details"]], ["Bend your elbow further"])

    def test_live_posture_cues(self):
        lc = LiveCues()
        fired = []
        for i in range(40):
            fired += lc.update(i / 20, body(elbow_bend=60, upper_arm_out=50), (H, W, 3), "Bicep Curl", "both", {})
        self.assertEqual([c["message"] for c in fired], ["Keep your elbow by your side"])
        lc = LiveCues()
        fired = []
        for i in range(40):
            fired += lc.update(i / 20, body(arm_raise=60, trunk_lean=25), (H, W, 3), "Lateral Raise", "both", {})
        self.assertEqual([c["message"] for c in fired], ["Keep your back straight"])

    def test_drawn_and_required_points(self):
        pts = {p for pair in cam._get_active_connections("Side Bend") for p in pair}
        self.assertEqual(pts, {"left_shoulder", "right_shoulder", "left_hip", "right_hip"})
        self.assertEqual(metrics.tracked_joints("Side Bend"), {"trunk": "Trunk lean"})
        self.assertFalse(cam._is_hand_exercise("Lateral Raise"))


if __name__ == "__main__":
    unittest.main()


class ClinicalNamingTests(unittest.TestCase):
    """Names say the movement and the main muscle; old saved names still find their exercise."""
    OLD = {"Shoulder Rehab": "shoulder_rehab", "Arm Raise": "shoulder_rehab", "Shoulder Flexion": "shoulder_flexion",
           "Lateral Raise": "lateral_raise", "Bicep Curl": "bicep_curl", "Elbow Rehab": "bicep_curl",
           "Hand Rehab": "bicep_curl", "Knee Flexion": "knee_flexion", "Knee Rehab": "knee_flexion",
           "Leg Rehab": "knee_flexion", "Hip Rehab": "hip_rehab", "Ankle Rehab": "ankle_rehab", "Squat": "squat",
           "Balance Exercise": "balance", "Hand Grip Exercise": "hand_grip", "Side Bend": "side_bend"}

    def test_old_names_still_resolve(self):
        reg = load_registry()
        for name, eid in self.OLD.items():
            self.assertEqual(reg.find(name)["id"], eid, name)

    def test_offered_exercises_name_their_muscles(self):
        for c in load_registry().list():
            if c["category"] == "game":
                continue
            self.assertTrue(c.get("muscles"), c["id"])
            self.assertIn("(", c["name"], c["id"])                  # "<movement> (<main muscle>)"

    def test_generic_shoulder_rehab_is_retired_not_deleted(self):
        reg = load_registry()
        self.assertNotIn("shoulder_rehab", [c["id"] for c in reg.list()])
        self.assertEqual(reg.find("Shoulder Rehab")["support"], "unsupported")


class SitToStandTests(unittest.TestCase):
    def test_counts_stand_ups(self):
        cfg = load_registry().find("Sit to Stand")
        target = cfg["targets"]["rom_deg"]["default"]
        m = metrics.MetricsState()
        m.set_exercise_state(cfg["name"], target, "both")
        knee = []                                          # 95 deg seated -> 175 standing -> seated
        for _ in range(3):
            knee += [95.0] * 10 + [95 + 80 * math.sin(math.pi / 2 * i / 20) for i in range(21)] + \
                    [175.0] * 5 + [175 - 80 * math.sin(math.pi / 2 * i / 20) for i in range(21)]
        knee += [95.0] * 10
        for a in knee:
            m.update_rep_count(metrics.compute_primary_angle({"l_knee": a, "r_knee": a}, cfg["name"], "both"), target)
        self.assertEqual(m.get_rep_count(), 3)

    def test_seated_reads_near_zero(self):
        self.assertAlmostEqual(metrics.compute_primary_angle({"l_knee": 92.0, "r_knee": 88.0},
                                                             "Sit-to-Stand (Quadriceps & Glutes)"), 0.0)


class SessionPanelConfigTests(unittest.TestCase):
    """The session panel shows only what each exercise needs (side choice, target name, range)."""
    def test_every_offered_exercise_describes_its_panel(self):
        for c in load_registry().list():
            if c["category"] == "game":
                continue
            prim = [j for j in c["joints"] if j["primary"]]
            if c["tracker"] == "pose" and all("center" in j["points"] for j in prim):   # (hand model: pick the hand)
                self.assertEqual(c["sides"], ["both"], c["id"])           # no left/right to choose
            if c.get("targets"):
                self.assertTrue(c["targets"].get("label"), c["id"])
                rd = c["targets"]["rom_deg"]
                self.assertTrue(rd["min"] <= rd["default"] <= rd["max"], c["id"])

    def test_one_limb_at_a_time_exercises_have_no_both(self):
        reg = load_registry()
        for eid in ("knee_flexion", "hip_rehab", "hand_grip"):
            self.assertNotIn("both", reg.get(eid)["sides"], eid)
        for eid in ("squat", "sit_to_stand", "side_bend", "balance"):
            self.assertEqual(reg.get(eid)["sides"], ["both"], eid)

    def test_api_exposes_target_label(self):
        from routers.exercises import public_config
        self.assertEqual(public_config(load_registry().get("knee_flexion"))["target_label"], "Knee bend")


class SeatedKneeExtensionTests(unittest.TestCase):
    def test_counts_lifts_one_leg(self):
        cfg = load_registry().find("Seated Knee Extension")
        self.assertEqual(cfg["sides"], ["left", "right"])
        target = cfg["targets"]["rom_deg"]["default"]
        m = metrics.MetricsState()
        m.set_exercise_state(cfg["name"], target, "right")     # stored mirrored: MediaPipe-left key
        for _ in range(4):                                       # knee 90 (seated) -> 172 -> 90
            seq = [90.0] * 10 + [90 + 82 * math.sin(math.pi * i / 40) for i in range(41)]
            for a in seq:
                rom = metrics.compute_primary_angle({"l_knee": a, "r_knee": 90.0}, cfg["name"], m.get_exercise_state()[2])
                m.update_rep_count(rom, target)
        self.assertEqual(m.get_rep_count(), 4)

    def test_lean_back_cue(self):
        lc = LiveCues()
        fired = []
        for i in range(40):
            fired += lc.update(i / 20, body(trunk_lean=35), (H, W, 3), "Seated Knee Extension", "both", {})
        self.assertEqual([c["message"] for c in fired], ["Sit up tall"])


class GameInfoTests(unittest.TestCase):
    def test_games_list_their_muscles(self):
        for c in load_registry().list(category="game"):
            self.assertTrue(c.get("muscles"), c["id"])

    def test_runner_options(self):
        from game.registry import list_games
        from game.rehab_runner.worker import RehabRunnerEngine
        runner = next(g for g in list_games() if g["id"] == "rehab_runner")
        keys = {f["key"]: [o["value"] for o in f["options"]] for f in runner["config_schema"]}
        self.assertEqual(keys, {"obstacles": ["both", "side", "crouch", "none"], "spacing": ["normal", "wide"],
                                "knee_lift": ["off", "low", "medium", "high"],
                                "step_size": ["small", "medium", "large"]})
        eng = RehabRunnerEngine()
        eng.configure({"obstacles": "none", "spacing": "nonsense", "knee_lift": "high", "step_size": "large"})
        self.assertEqual(eng.options, {"obstacles": "none", "spacing": "normal", "knee_lift": "high",
                                       "step_size": "large"})

    def test_runner_page_honours_the_options(self):
        js = (ROOT / "static" / "games" / "runner.js").read_text(encoding="utf-8")
        self.assertIn("if (allowed === 'none') return;", js)
        self.assertIn("if (allowed === 'side') type = 'BLOCK';", js)
        self.assertIn("if (allowed === 'crouch') type = 'CROUCH';", js)
        # camera-style view: the patient's own camera canvas is the background, no cartoon avatar
        self.assertIn("document.getElementById('poseStream')", js)
        self.assertIn("patientView: false", js)
        self.assertNotIn("drawGamePlayer", js)
        self.assertNotIn("NMStick.draw", js)                       # no skeleton on the game screen
        sjs = (ROOT / "static" / "session.js").read_text(encoding="utf-8")
        i = sjs.index("window.NMLivePose = { rows, w, h, t: now };")
        self.assertIn("if (plainCamera) return;", sjs[i:i + 200])   # joints still published, not drawn


class CurrentNameTests(unittest.TestCase):
    """Reports, progress, profile and review show today's name, also for old sessions."""
    def test_display_name(self):
        from exercises.registry import display_name, exercise_key
        self.assertEqual(display_name("Knee Rehab"), "Standing Knee Flexion (Hamstrings)")
        self.assertEqual(display_name("Elbow Rehab"), "Elbow Flexion (Biceps)")
        self.assertEqual(display_name("Lateral Raise"), "Shoulder Abduction (Middle Deltoid)")
        self.assertEqual(display_name("Arm Raise"), "Shoulder Rehab")          # retired, still named
        self.assertEqual(display_name("Something Else"), "Something Else")
        self.assertEqual(exercise_key("Leg Rehab"), exercise_key("Standing Knee Flexion (Hamstrings)"))

    def test_progress_groups_old_and_new_names(self):
        import datetime
        from services.progress import build_progress
        t0 = datetime.datetime(2026, 11, 1)
        ss = [types.SimpleNamespace(id=f"S{i}", exercise_type=n, start_time=t0 + datetime.timedelta(days=i),
                                    session_data={}, accuracy_percentage=70.0 + i, average_rom=80.0,
                                    stability_score=0, balance_score=0, movement_smoothness=0, completed_reps=8)
              for i, n in enumerate(["Knee Rehab", "Knee Flexion", "Standing Knee Flexion (Hamstrings)"])]
        out = build_progress(ss)
        self.assertEqual([(g["label"], g["sessions"]) for g in out["exercises"]],
                         [("Standing Knee Flexion (Hamstrings)", 3)])


class RunnerTrackTests(unittest.TestCase):
    """The page draws the lanes from the server's own numbers, so the track sits where the
    server decides the patient's lane (bug: track and standing spot were apart)."""
    def test_drawn_lane_centres_match_server_lanes(self):
        from game.rehab_runner.worker import RehabRunnerEngine, lateral_to_norm
        eng = RehabRunnerEngine()
        eng.aspect = 16 / 9
        base = {"cx": 0.62 * eng.aspect, "torso": 0.24}          # patient stood right of centre
        for size in ("small", "medium", "large"):              # every side-step size setting
            eng.configure({"step_size": size})
            tr = eng._track(base)
            self.assertAlmostEqual(tr["cx"], 0.62, places=4)    # centre lane under them
            for k in (-1, 0, 1):                                # a body at drawn lane centre k ...
                x_canvas = tr["cx"] + k * tr["lane_w"]
                lateral = (x_canvas * eng.aspect - base["cx"]) / base["torso"]
                self.assertAlmostEqual(lateral_to_norm(lateral, eng.lat_range), k, places=2)  # ... is lane k
        eng.flip = True                                         # mirrored input: still the picture's x
        self.assertAlmostEqual(eng._track(base)["cx"], 1 - 0.62, places=4)

    def test_default_lanes_are_about_body_width(self):
        """Lanes were ~0.45 torso apart (narrower than the body). Default now ~0.65 torso
        (shoulders are ~0.6-0.7 torso wide), so a lane fits the person standing in it."""
        from game.rehab_runner.worker import RehabRunnerEngine, STEP_SIZES
        eng = RehabRunnerEngine()
        self.assertGreaterEqual(eng.lat_range, 0.6)
        self.assertLess(STEP_SIZES["small"], STEP_SIZES["medium"])
        self.assertLess(STEP_SIZES["medium"], STEP_SIZES["large"])

    def test_page_uses_the_server_track(self):
        js = (ROOT / "static" / "games" / "runner.js").read_text(encoding="utf-8")
        self.assertIn("gameLiveStatus.track", js)
        self.assertNotIn("GG.cx0", js)


class GameTimeRuleTests(unittest.TestCase):
    """With a time set the game runs for the whole time; reaching the target does not end it.
    Without a time, reaching the target ends the session."""
    def state(self, target, duration):
        from services.game_state import GameState
        g = GameState()
        g._target_steps, g._duration_seconds, g._target_metric = target, duration, "steps"
        return g

    def test_time_set_runs_until_time_is_up(self):
        g = self.state(30, 60)
        g._check_progress_locked({"calibrated": True, "steps": 0}, 1000.0)        # clock starts
        g._check_progress_locked({"calibrated": True, "steps": 30}, 1020.0)       # target met at 20 s
        self.assertFalse(g._finished)
        self.assertIsNotNone(g._target_reached_at)
        g._check_progress_locked({"calibrated": True, "steps": 41}, 1059.0)
        self.assertFalse(g._finished)
        g._check_progress_locked({"calibrated": True, "steps": 44}, 1060.0)       # time up
        self.assertEqual((g._finished, g._finish_reason), (True, "time"))

    def test_no_time_ends_at_target(self):
        g = self.state(30, None)
        g._check_progress_locked({"calibrated": True, "steps": 0}, 1000.0)
        g._check_progress_locked({"calibrated": True, "steps": 30}, 1020.0)
        self.assertEqual((g._finished, g._finish_reason), (True, "target"))

    def test_time_only(self):
        g = self.state(None, 60)
        g._check_progress_locked({"calibrated": True, "steps": 0}, 1000.0)
        g._check_progress_locked({"calibrated": True, "steps": 500}, 1059.9)
        self.assertFalse(g._finished)
        g._check_progress_locked({"calibrated": True, "steps": 500}, 1060.0)
        self.assertEqual(g._finish_reason, "time")


class ExerciseTimeRuleTests(unittest.TestCase):
    """Exercise sessions also run for the whole time set: the rep target is celebrated, the
    session ends only when the time is up (or Stop is pressed)."""
    def test_session_page_rules(self):
        js = (ROOT / "static" / "session.js").read_text(encoding="utf-8")
        i = js.index("repCount >= repGoal && !goalReachedAt")
        block = js[i:i + 500]
        self.assertIn("Keep going until the time is up", block)
        self.assertNotIn("stopSession()", block)                   # reaching the target does not stop it
        j = js.index("if (countdownLeft <= 0) {")
        self.assertIn("stopSession('time');", js[j:j + 600])        # time up always stops it
        self.assertNotIn("_overtimeToastShown", js)                 # no "keep going after time" any more

    def test_timed_game_has_no_step_target(self):
        """Game with a time set (e.g. 2 min): no 'x / 30 steps', just the count in that time."""
        js = (ROOT / "static" / "session.js").read_text(encoding="utf-8")
        self.assertIn("(targetStepsRaw > 0 && !(gameDurationTotal > 0)) ? targetStepsRaw : null", js)
        self.assertIn("grp.style.display = sec > 0 ? 'none' : ''", js)
        core = (ROOT / "static" / "games" / "core.js").read_text(encoding="utf-8")
        self.assertNotIn("'∞'", core)
        html = (ROOT / "templates" / "session.html").read_text(encoding="utf-8")
        self.assertIn('id="gameTargetGroup">', html)                 # visible for the default "No Limit"

    def test_timed_session_has_no_rep_target(self):
        """With a time set, reps are not counted against a target: the result is how many
        reps were done in that time (live counter, result card, saved session, reports)."""
        js = (ROOT / "static" / "session.js").read_text(encoding="utf-8")
        i = js.index("function exerciseRepGoal()")
        self.assertIn("if (countdownTotal > 0) return 0;", js[i:i + 200])
        self.assertNotIn("parseInt(document.getElementById('targetReps').value)",
                         js.replace(js[i:i + 200], ""))             # nothing else reads the target
        self.assertIn("total_reps:          targetReps", js)        # saved as 0 = no target
        ex = (ROOT / "static" / "session_extras.js").read_text(encoding="utf-8")
        self.assertIn("$('repsGroup').style.display = 'none'", ex)
        rb = (ROOT / "services" / "report_builder.py").read_text(encoding="utf-8")
        self.assertIn('f"{s.completed_reps} in {_clock(s.duration_seconds or 0)}"', rb)
        self.assertIn("for s in sessions if s.total_reps)", rb)     # completion % only where a target existed
        rv = (ROOT / "static" / "review" / "review.js").read_text(encoding="utf-8")
        self.assertIn("r.total_reps ?", rv)


class PlanVsDoneTests(unittest.TestCase):
    """The time set for a session is the plan: results show time set vs done, how it ended,
    the target and when it was met, and the pace (result card, review, reports, PDF)."""
    def blocks(self, plan):
        from tests._helpers import module_literals
        ns = module_literals(ROOT / "services" / "report_builder.py", {"_clock", "_plan_blocks"},
                             {"Spacer": lambda *a: None})
        st = {"metric_row": lambda items: dict(items)}
        return [b for b in ns["_plan_blocks"](plan, st) if b]

    def test_pdf_rows(self):
        rows = self.blocks({"planned_seconds": 120, "done_seconds": 120, "ended_by": "time", "unit": "reps",
                            "target": 10, "count": 12, "target_met": True, "target_met_at_s": 84, "per_min": 6.0})
        self.assertEqual(rows[0], {"Time Set": "02:00", "Time Done": "02:00", "Ended": "Time up"})
        self.assertEqual(rows[1], {"Target": "12 / 10 reps", "Target Met": "Yes (at 01:24)", "Pace": "6.0 reps/min"})

    def test_stopped_early_and_no_limit(self):
        rows = self.blocks({"planned_seconds": None, "done_seconds": 45, "ended_by": "manual", "unit": "steps",
                            "target": 30, "count": 18, "target_met": False, "target_met_at_s": None, "per_min": 24.0})
        self.assertEqual(rows[0]["Time Set"], "No limit")
        self.assertEqual(rows[0]["Ended"], "Stopped early")
        self.assertEqual(rows[1]["Target Met"], "No")

    def test_old_sessions_have_no_rows(self):
        self.assertEqual(self.blocks(None), [])

    def test_session_page_saves_and_shows_the_plan(self):
        js = (ROOT / "static" / "session.js").read_text(encoding="utf-8")
        self.assertIn("stopSession('time')", js)                   # the timer says why it ended
        self.assertIn("plan: sessionPlan", js)                     # exercise save
        self.assertIn("plan:             sessionPlan", js)         # game save
        self.assertEqual(js.count("renderPlanStrip(sessionPlan)"), 2)
