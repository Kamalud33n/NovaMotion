"""Bone-length constraint: a person's bones do not change length.

The model learns each bone's length from frames where both ends are clearly visible (a
running median over the last `window` samples) and then flags frames where a bone is
implausibly long or short. The flagged (distal) joint is treated as unreliable for that
frame, so the stabiliser holds its last good position instead of drawing a stretched limb.

  * world landmarks (metres, 3D): lengths are stable, so both too long and too short are
    flagged (tolerance either way).
  * image landmarks (2D): a limb pointing at the camera legitimately looks SHORTER, so only
    stretching is flagged.
"""
import collections
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.pose.landmarks import POSE_INDEX

# (parent, child): the child is the joint blamed when the bone length is wrong
BONES: Tuple[Tuple[int, int], ...] = tuple(
    (POSE_INDEX[f"{s}_{a}"], POSE_INDEX[f"{s}_{b}"])
    for s in ("left", "right")
    for a, b in (("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle"),
                 ("wrist", "index"), ("wrist", "pinky"), ("wrist", "thumb"),
                 ("ankle", "heel"), ("ankle", "foot_index"))
)
_PARENTS = np.array([p for p, _ in BONES])
_CHILDREN = np.array([c for _, c in BONES])


class BoneLengthModel:
    REFRESH = 5        # recompute a bone's median after this many new samples (lengths change slowly)

    def __init__(self, tolerance: float = 0.3, window: int = 90, min_samples: int = 15,
                 allow_shorter: bool = False):
        self.tolerance, self.min_samples, self.allow_shorter = tolerance, min_samples, allow_shorter
        self._samples: Dict[Tuple[int, int], "collections.deque"] = {
            b: collections.deque(maxlen=window) for b in BONES}
        self._ref: Dict[Tuple[int, int], Optional[float]] = {b: None for b in BONES}
        self._new: Dict[Tuple[int, int], int] = {b: 0 for b in BONES}

    def reset(self) -> None:
        for b, d in self._samples.items():
            d.clear()
            self._ref[b], self._new[b] = None, 0

    def _add(self, bone: Tuple[int, int], length: float) -> None:
        self._samples[bone].append(length)
        self._new[bone] += 1
        if self._ref[bone] is None or self._new[bone] >= self.REFRESH:
            d = self._samples[bone]
            self._ref[bone] = float(np.median(d)) if len(d) >= self.min_samples else None
            self._new[bone] = 0

    def reference(self, bone: Tuple[int, int]) -> Optional[float]:
        return self._ref[bone]

    def check(self, points: np.ndarray, visible: np.ndarray) -> np.ndarray:
        """points: (33, >=2) coordinates in one unit; visible: (33,) mask.
        Returns a (33,) mask of joints whose bone length is implausible this frame, and
        learns from the bones that pass."""
        bad = np.zeros(len(visible), dtype=bool)
        both = visible[_PARENTS] & visible[_CHILDREN]
        if not both.any():
            return bad
        d = points[_CHILDREN] - points[_PARENTS]
        lengths = np.sqrt((d * d).sum(axis=1)).tolist()       # all bones at once
        for k in np.flatnonzero(both).tolist():
            bone = BONES[k]
            p, c = bone
            length = lengths[k]
            if not np.isfinite(length) or length <= 0:
                bad[c] = True
                continue
            ref = self.reference(bone)
            if ref is not None:
                ratio = length / ref
                too_long = ratio > 1 + self.tolerance
                too_short = (not self.allow_shorter) and ratio < 1 - self.tolerance
                if too_long or too_short:
                    bad[c] = True
                    continue
            self._add(bone, length)
        return bad

    def learned(self) -> List[Tuple[Tuple[int, int], float]]:
        return [(b, r) for b in BONES if (r := self.reference(b)) is not None]
