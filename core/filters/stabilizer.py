"""Pose stabiliser: visibility gate -> bone-length check -> One Euro smoothing -> hold.

Per frame and per landmark the result has a state:
    VISIBLE (1)  seen clearly this frame; position smoothed
    HELD    (2)  not seen (low visibility, bad bone length, or nobody found) but was seen
                 within `hold_s` seconds: the last good position is kept
    HIDDEN  (0)  not seen for longer: position is MediaPipe's raw guess (do not trust / draw)

    st = PoseStabilizer()
    pose_out, state = st.update(t, pose, world=None)   # pose (33, 4) x, y, z, visibility
    pose_out, state = stabilize_series(pose, t)        # a whole recording (N, 33, 4)

Coordinates must use one unit on x and y (intake.to_metric_xy) so the smoothing and bone
lengths are not distorted by the frame's aspect ratio. world: MediaPipe world landmarks
(metres) for the bone check; without them the 2D check (stretch only) is used.
Pure apart from the filter state it carries between frames; nothing here sees an image.

USE FOR DISPLAY AND TRACKING QUALITY, NOT FOR REP COUNTING (yet). Tested on the real
recordings: holding the last good position lowers real peaks (MediaPipe's low-confidence
guess at full elbow flexion was right), and any smoothing flips reps whose peak sits right
at the 80 % threshold. Reps / angles / scores keep using the raw landmarks, which reproduce
the live counts exactly; rep detection that tolerates smoothing is Stage 6 work.
"""
from typing import Optional, Tuple

import numpy as np

from core.filters.bones import BoneLengthModel
from core.filters.one_euro import OneEuroFilter
from core.filters.visibility import VisibilityGate

HIDDEN, VISIBLE, HELD = 0, 1, 2
N_POSE = 33


def _limb_chain():
    """(joint, parent) pairs in order, parents first: a held joint stays attached to its parent."""
    from core.pose.landmarks import POSE_INDEX as I
    pairs = []
    for s in ("left", "right"):
        pairs += [(f"{s}_elbow", f"{s}_shoulder"), (f"{s}_knee", f"{s}_hip")]
    for s in ("left", "right"):
        pairs += [(f"{s}_wrist", f"{s}_elbow"), (f"{s}_ankle", f"{s}_knee")]
    for s in ("left", "right"):
        pairs += [(f"{s}_{h}", f"{s}_wrist") for h in ("pinky", "index", "thumb")]
        pairs += [(f"{s}_{f}", f"{s}_ankle") for f in ("heel", "foot_index")]
    return tuple((I[j], I[p]) for j, p in pairs)


LIMB_CHAIN = _limb_chain()


class PoseStabilizer:
    # defaults tuned on the real recordings: ~35 % less jitter, < 1 degree median angle change
    def __init__(self, min_cutoff: float = 1.0, beta: float = 10.0, d_cutoff: float = 1.0,
                 v_on: float = 0.6, v_off: float = 0.4, hold_s: float = 0.5,
                 bone_tolerance: float = 0.3, smooth: bool = True):
        """smooth=False: gate + bone check + hold only (the live view, whose browser already
        smooths with lag compensation; smoothing twice would double the lag)."""
        self.hold_s = hold_s
        self.smooth = smooth
        self.gate = VisibilityGate(N_POSE, v_on, v_off)
        self.filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.bones_world = BoneLengthModel(tolerance=bone_tolerance)
        self.bones_image = BoneLengthModel(tolerance=bone_tolerance, allow_shorter=True)
        self._last = np.full((N_POSE, 3), np.nan)
        self._last_t = np.full(N_POSE, -np.inf)
        self._offset = np.full((N_POSE, 3), np.nan)    # last good position relative to the parent joint

    def reset(self) -> None:
        self.gate.reset()
        self.filter.reset()
        self.bones_world.reset()
        self.bones_image.reset()
        self._last[:] = np.nan
        self._last_t[:] = -np.inf
        self._offset[:] = np.nan

    def update(self, t: float, pose, world=None) -> Tuple[np.ndarray, np.ndarray]:
        pose = np.asarray(pose, dtype=float)
        if pose.shape != (N_POSE, 4):
            raise ValueError(f"expected ({N_POSE}, 4), got {pose.shape}")
        visible = self.gate.update(pose[:, 3]) & np.isfinite(pose[:, :3]).all(axis=1)

        if world is not None:
            w = np.asarray(world, dtype=float)
            bad = self.bones_world.check(w[:, :3], visible)
        else:
            bad = self.bones_image.check(pose[:, :2], visible)
        visible &= ~bad

        xin = np.where(visible[:, None], pose[:, :3], np.nan)   # NaN restarts a joint's filter
        smooth = self.filter(t, xin) if self.smooth else xin

        held = ~visible & (t - self._last_t <= self.hold_s) & np.isfinite(self._last).all(axis=1)
        out = pose.copy()
        out[visible, :3] = smooth[visible]
        out[held, :3] = self._last[held]
        # a held limb joint follows its parent (elbow follows shoulder, wrist follows elbow, ...)
        # so a briefly hidden arm stays attached when the body moves
        for j, par in LIMB_CHAIN:
            if held[j] and (visible[par] or held[par]) and np.isfinite(self._offset[j]).all():
                out[j, :3] = out[par, :3] + self._offset[j]
        state = np.where(visible, VISIBLE, np.where(held, HELD, HIDDEN)).astype(np.uint8)

        self._last[visible] = smooth[visible]
        self._last[held] = out[held, :3]
        self._last_t[visible] = t
        for j, par in LIMB_CHAIN:
            if visible[j] and visible[par]:
                self._offset[j] = out[j, :3] - out[par, :3]
        return out, state

    def lost(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Nobody found this frame: held joints stay for hold_s, the rest become hidden."""
        return self.update(t, np.full((N_POSE, 4), np.nan))


def stabilize_series(pose, t, world=None, **params) -> Tuple[np.ndarray, np.ndarray]:
    """Run a fresh stabiliser over a recording. pose (N, 33, 4), t (N,) seconds,
    world (N, 33, >=3) or None. Returns (pose_out (N, 33, 4), state (N, 33))."""
    pose = np.asarray(pose, dtype=float)
    t = np.asarray(t, dtype=float)
    st = PoseStabilizer(**params)
    out = np.empty_like(pose)
    state = np.zeros(pose.shape[:2], dtype=np.uint8)
    for i in range(len(pose)):
        w = None if world is None else world[i]
        if w is not None and not np.isfinite(np.asarray(w, dtype=float)[:, :3]).all():
            w = None
        out[i], state[i] = st.update(t[i], pose[i], w)
    return out, state
