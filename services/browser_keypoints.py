"""
Pose / hand keypoints detected in the clinic PC's browser (MediaPipe Tasks Vision,
see static/pose_browser.js) instead of on this server.

The browser runs the model on the MIRRORED frame, exactly like the server path does
after cv2.flip(), and sends only the landmarks over /ws/camera as a JSON text message.

Body exercises and games:

    {"t": "kp", "w": 480, "h": 270,
     "lm": [[x, y, z, visibility], ... 33] | null,
     "wl": [[x, y, z, visibility], ... 33] | null}

Hand exercises:

    {"t": "kp", "w": 640, "h": 360,
     "hands": [{"label": "Left" | "Right", "score": 0.97, "lm": [[x, y, z], ... 21]}, ...]}

This module validates the message and wraps it in objects shaped like the legacy
`mp.solutions` results (results.pose_landmarks.landmark[i].x, results.multi_hand_landmarks,
results.multi_handedness[i].classification[0].label, ...), so the rest of the pipeline
(angles, reps, focus lock, games, recording) runs unchanged whichever side ran the model.
"""
import json
import math
from typing import Any, List, Optional, Tuple

POSE_POINTS = 33
HAND_POINTS = 21
MAX_HANDS = 2
HAND_LABELS = ("Left", "Right")
_MAX_SIDE_PX = 4096


class Landmark:
    __slots__ = ("x", "y", "z", "visibility")

    def __init__(self, x: float, y: float, z: float, visibility: float):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


class LandmarkList:
    """Same shape as MediaPipe's NormalizedLandmarkList / LandmarkList."""
    __slots__ = ("landmark",)

    def __init__(self, landmark: List[Landmark]):
        self.landmark = landmark


class PoseResults:
    """Same shape as the legacy `mp.solutions.pose.Pose().process()` result."""
    __slots__ = ("pose_landmarks", "pose_world_landmarks")

    def __init__(self, pose_landmarks: Optional[LandmarkList],
                 pose_world_landmarks: Optional[LandmarkList]):
        self.pose_landmarks = pose_landmarks
        self.pose_world_landmarks = pose_world_landmarks


class Classification:
    __slots__ = ("label", "score", "index")

    def __init__(self, label: str, score: float):
        self.label = label
        self.score = score
        self.index = HAND_LABELS.index(label)


class Handedness:
    """Same shape as one entry of the legacy `multi_handedness` list."""
    __slots__ = ("classification",)

    def __init__(self, classification: Classification):
        self.classification = [classification]


class HandResults:
    """Same shape as the legacy `mp.solutions.hands.Hands().process()` result:
    both lists are None when no hand was found, like the legacy API."""
    __slots__ = ("multi_hand_landmarks", "multi_handedness")

    def __init__(self, hands: List[Tuple[LandmarkList, Handedness]]):
        self.multi_hand_landmarks = [h[0] for h in hands] or None
        self.multi_handedness = [h[1] for h in hands] or None


class KeypointFrame:
    """One browser frame: its size and what was found in it.
    `results` = pose (None: no person, or a hand frame); `hands` = hand results
    (None: the browser did not run the hand model for this frame)."""
    __slots__ = ("width", "height", "results", "hands")

    def __init__(self, width: int, height: int, results: Optional[PoseResults],
                 hands: Optional[HandResults] = None):
        self.width = width
        self.height = height
        self.results = results
        self.hands = hands

    @property
    def shape(self) -> Tuple[int, int, int]:
        """Like a BGR frame's numpy shape, for code that only needs the size."""
        return (self.height, self.width, 3)


def _finite(v: Any) -> float:
    f = float(v)
    if not math.isfinite(f):
        raise ValueError("non-finite coordinate")
    return f


def _landmarks(rows: Any) -> Optional[LandmarkList]:
    if rows is None:
        return None
    if not isinstance(rows, list) or len(rows) != POSE_POINTS:
        raise ValueError("expected 33 landmarks")
    out = []
    for r in rows:
        if not isinstance(r, list) or len(r) != 4:
            raise ValueError("landmark must be [x, y, z, visibility]")
        out.append(Landmark(_finite(r[0]), _finite(r[1]), _finite(r[2]), _finite(r[3])))
    return LandmarkList(out)


def _hand(item: Any) -> Tuple[LandmarkList, Handedness]:
    if not isinstance(item, dict):
        raise ValueError("hand must be an object")
    label = item.get("label")
    if label not in HAND_LABELS:
        raise ValueError("hand label must be Left or Right")
    rows = item.get("lm")
    if not isinstance(rows, list) or len(rows) != HAND_POINTS:
        raise ValueError("expected 21 hand landmarks")
    pts = []
    for r in rows:
        if not isinstance(r, list) or len(r) != 3:
            raise ValueError("hand landmark must be [x, y, z]")
        pts.append(Landmark(_finite(r[0]), _finite(r[1]), _finite(r[2]), 0.0))
    score = min(1.0, max(0.0, _finite(item.get("score", 1.0))))
    return LandmarkList(pts), Handedness(Classification(label, score))


def _hands(items: Any) -> HandResults:
    if not isinstance(items, list) or len(items) > MAX_HANDS:
        raise ValueError(f"hands must be a list of at most {MAX_HANDS}")
    return HandResults([_hand(it) for it in items])


def parse(text: str) -> KeypointFrame:
    """Parse one keypoint message; raises ValueError if it is malformed (never
    another error type, so a bad message can never close the camera socket)."""
    try:
        return _parse(text)
    except ValueError:
        raise
    except (TypeError, KeyError, OverflowError) as e:
        raise ValueError("malformed keypoint message") from e


def _parse(text: str) -> KeypointFrame:
    try:
        msg = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError("not JSON") from e
    if not isinstance(msg, dict) or msg.get("t") != "kp":
        raise ValueError("not a keypoint message")
    w, h = int(msg.get("w") or 0), int(msg.get("h") or 0)
    if not (0 < w <= _MAX_SIDE_PX and 0 < h <= _MAX_SIDE_PX):
        raise ValueError("bad frame size")
    if "hands" in msg:
        return KeypointFrame(w, h, None, _hands(msg["hands"]))
    lm = _landmarks(msg.get("lm"))
    wl = _landmarks(msg.get("wl")) if lm is not None else None
    return KeypointFrame(w, h, PoseResults(lm, wl) if lm is not None else None)
