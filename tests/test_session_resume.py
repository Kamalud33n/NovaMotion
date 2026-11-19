"""A running session survives a page refresh (static/session_resume.js): the page does not
stop the camera/recording on unload while a session runs, keeps what it needs in
sessionStorage and picks the session up again; the clocks run from the real start time."""
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class SessionResumeTests(unittest.TestCase):
    def setUp(self):
        self.js = (ROOT / "static" / "session.js").read_text(encoding="utf-8")
        self.res = (ROOT / "static" / "session_resume.js").read_text(encoding="utf-8")

    def test_unload_keeps_a_running_session(self):
        i = self.js.index("window.addEventListener('beforeunload'")
        block = self.js[i:i + 500]
        self.assertLess(block.index("if (sessionActive) { window.NMResume?.save(); return; }"),
                        block.index("/api/camera/stop"))

    def test_clocks_use_the_real_start_time(self):
        i = self.js.index("function startExerciseClocks()")
        block = self.js[i:i + 1200]
        self.assertIn("Date.now() - sessionStartTime", block)
        self.assertNotIn("elapsedSec++", block)
        self.assertNotIn("countdownLeft--", block)

    def test_snapshot_cleared_when_the_session_ends(self):
        self.assertIn("window.NMResume?.clear();\n    saveSession();", self.js)
        i = self.js.index("async function finishGameSession(reason)")
        self.assertIn("window.NMResume?.clear();", self.js[i:i + 200])

    def test_resume_module(self):
        self.assertIn("sessionStorage", self.res)            # this tab only, no video, just numbers
        self.assertNotIn("localStorage", self.res)
        self.assertIn("handlePoseData(await r.json(), true)", self.res)   # server rep count first
        self.assertIn("startExerciseClocks();", self.res)
        self.assertIn("gamePollInterval = setInterval(pollGameStatus, 1000)", self.res)
        html = (ROOT / "templates" / "session.html").read_text(encoding="utf-8")
        self.assertIn("/static/session_resume.js", html)
        runner = (ROOT / "static" / "games" / "runner.js").read_text(encoding="utf-8")
        self.assertIn("restoreState(st)", runner)
        self.assertIn("step_size: cfg.step_size", runner)


if __name__ == "__main__":
    unittest.main()
