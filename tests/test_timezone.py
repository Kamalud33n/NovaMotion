"""Session times are stored in UTC and shown in the viewer's own time zone (the country the
clinic is in), on the pages, the dashboard's "today" and the PDF reports."""
import datetime
import pathlib
import types
import unittest

from services import timeutil as T

ROOT = pathlib.Path(__file__).resolve().parents[1]
IST = T.zone_from_name("Asia/Kolkata")          # UTC+5:30
NY = T.zone_from_name("America/New_York")       # UTC-5 in November


class TimeUtilTests(unittest.TestCase):
    def test_browser_time_is_stored_as_utc(self):
        aware = datetime.datetime.fromisoformat("2026-11-18T04:54:00+00:00")     # toISOString()
        self.assertEqual(T.to_utc_naive(aware), datetime.datetime(2026, 11, 18, 4, 54))
        ist = datetime.datetime(2026, 11, 18, 10, 24, tzinfo=IST)
        self.assertEqual(T.to_utc_naive(ist), datetime.datetime(2026, 11, 18, 4, 54))

    def test_sent_marked_as_utc(self):
        self.assertEqual(T.iso_utc(datetime.datetime(2026, 11, 18, 4, 54)), "2026-11-18T04:54:00Z")
        self.assertIsNone(T.iso_utc(None))

    def test_shown_in_the_viewers_zone(self):
        stored = datetime.datetime(2026, 11, 18, 4, 54)
        self.assertEqual(T.to_local(stored, IST).strftime("%Y-%m-%d %H:%M"), "2026-11-18 10:24")
        self.assertEqual(T.to_local(stored, NY).strftime("%Y-%m-%d %H:%M"), "2026-11-17 23:54")   # previous day there

    def test_local_day_bounds(self):
        # 18 Nov in India starts at 17 Nov 18:30 UTC
        self.assertEqual(T.local_day_start_utc(datetime.date(2026, 11, 18), IST), datetime.datetime(2026, 11, 17, 18, 30))

    def test_viewer_zone_from_cookie(self):
        req = types.SimpleNamespace(cookies={"nm_tz": "Asia/Kolkata"})
        self.assertEqual(str(T.viewer_zone(req)), "Asia/Kolkata")
        enc = types.SimpleNamespace(cookies={"nm_tz": "America%2FNew_York"})      # as the browser stores it
        self.assertEqual(str(T.viewer_zone(enc)), "America/New_York")
        bad = types.SimpleNamespace(cookies={"nm_tz": "Not/AZone"})
        self.assertIsNotNone(T.viewer_zone(bad))                 # falls back, never crashes


class WiringTests(unittest.TestCase):
    def test_no_raw_session_time_formatting_left(self):
        for f in ["services/report_builder.py", "routers/dashboard.py", "routers/sessions.py",
                  "services/progress.py", "services/helpers.py", "routers/export.py"]:
            src = (ROOT / f).read_text(encoding="utf-8")
            self.assertNotIn("start_time.strftime(", src.replace("_loc(s.start_time).strftime(", ""), f)
            self.assertNotIn("start_time.isoformat()", src, f)

    def test_browser_sends_its_zone(self):
        js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn("nm_tz=", js)
        self.assertIn("resolvedOptions().timeZone", js)


if __name__ == "__main__":
    unittest.main()
