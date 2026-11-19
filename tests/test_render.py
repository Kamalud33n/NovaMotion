"""Stage 4: server-side stick figure (core/render/stickfigure.py) follows the same rules as
the browser renderer (static/stickfigure.js)."""
import re
import unittest

import numpy as np

from core.pose.landmarks import POSE_INDEX
from core.render import stickfigure as R
from tests._helpers import ROOT
from tests.test_js_renderer import upright

W, H = 1280, 720
BG = (60, 60, 60)


def canvas():
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = BG
    return img


def px(pose, name):
    x, y = pose[POSE_INDEX[name], :2]
    return int(x * W), int(y * H)


def close(a, b, tol=40):
    return all(abs(int(u) - int(v)) <= tol for u, v in zip(a, b))


class ServerRendererTests(unittest.TestCase):
    def test_colour_rule_left_pink_right_blue(self):
        p = upright()
        img = R.draw_stick_figure(canvas(), p)
        for j in ("shoulder", "elbow", "knee"):
            lx, ly = px(p, f"left_{j}")
            rx, ry = px(p, f"right_{j}")
            self.assertTrue(close(img[ly, lx], R.COLORS["left"]), f"left_{j}: {img[ly, lx]}")
            self.assertTrue(close(img[ry, rx], R.COLORS["right"]), f"right_{j}: {img[ry, rx]}")

    def test_hidden_not_drawn_held_hollow(self):
        p = upright()
        states = np.ones(33, int)
        states[POSE_INDEX["left_wrist"]] = 0
        states[POSE_INDEX["right_elbow"]] = 2
        img = R.draw_stick_figure(canvas(), p, states)
        wx, wy = px(p, "left_wrist")
        self.assertTrue(close(img[wy, wx], BG, 5), f"hidden wrist drawn: {img[wy, wx]}")
        ex, ey = px(p, "right_elbow")
        self.assertTrue(close(img[ey, ex], R.COLORS["joint"], 20), f"held elbow not hollow: {img[ey, ex]}")

    def test_face_stays_visible(self):
        """Head is a small dot, not an oval over the face: the nose area stays unpainted."""
        p = upright()
        img = R.draw_stick_figure(canvas(), p)
        nx, ny = px(p, "mouth_left")
        self.assertTrue(close(img[ny, nx], BG, 5))

    def test_nothing_visible_draws_nothing(self):
        img = R.draw_stick_figure(canvas(), upright(), np.zeros(33, int))
        self.assertTrue((img == np.array(BG, np.uint8)).all())

    def test_hands_follow_the_colour_rule(self):
        hand = [[0.30 + 0.01 * (i % 5), 0.50 - 0.02 * (i // 4)] for i in range(21)]
        img = R.draw_hands(canvas(), [("left", hand), ("right", [[x + 0.3, y] for x, y in hand])])
        x0, y0 = int(hand[0][0] * W), int(hand[0][1] * H)
        self.assertTrue(close(img[y0, x0], R.COLORS["left"]))
        self.assertTrue(close(img[y0, x0 + int(0.3 * W)], R.COLORS["right"]))

    def test_bones_match_the_browser_renderer(self):
        js = (ROOT / "static" / "stickfigure.js").read_text(encoding="utf-8")
        block = js[js.index("const BONES = ["): js.index("];", js.index("const BONES = ["))]
        js_bones = {(a, b, float(f), s) for a, b, f, s in
                    re.findall(r"\['(\w+)', '(\w+)', ([\d.]+), '(\w+)'\]", block)}
        self.assertEqual(js_bones, {(a, b, float(f), s) for a, b, f, s in R.BONES})
        jblock = js[js.index("const JOINTS = ["): js.index("];", js.index("const JOINTS = ["))]
        js_joints = {(n, float(f)) for n, f in re.findall(r"\['(\w+)', ([\d.]+)\]", jblock)}
        self.assertEqual(js_joints, {(n, float(f)) for n, f in R.JOINTS})

    def test_colours_match_the_browser_renderer(self):
        js = (ROOT / "static" / "stickfigure.js").read_text(encoding="utf-8")
        for name in ("left", "right"):
            hexcol = re.search(rf"{name}: '#([0-9A-Fa-f]{{6}})'", js).group(1)
            r, g, b = (int(hexcol[i:i + 2], 16) for i in (0, 2, 4))
            self.assertEqual(R.COLORS[name], (b, g, r), name)


if __name__ == "__main__":
    unittest.main()
