"""Live (continuous) cues, Stage 7: run the exercise config's non-rep_end cues on every
camera frame and keep the ones that fired, numbered, so the browser can show each once.

    ctx.live_cues.update(t, landmarks, frame_shape, exercise_name, side, values)
    ctx.pose_data["live_cues"] = ctx.live_cues.snapshot()     # [{"n", "id", "message", "severity", "t"}]

Metrics a cue can use (exercises/_schema.json): rom_pct, stability, smoothness, balance and
angle:<joint id> for any joint the config declares (non-primary joints such as a trunk-lean
"trunk" joint can exist only for cues). Angles use the patient's own sides; for a left/right
joint with side "both" the larger of the two angles is used (the worse side for a
"too much" cue). Coordinates only; nothing here is stored except the cue text and time.
Cues are coaching prompts from simple thresholds, not a clinical assessment.
"""
import collections
import threading
from typing import Any, Deque, Dict, List, Optional, Sequence

import numpy as np

from core.analysis.cues import CueEngine
from core.pose.angles import config_joint_angles
from core.pose.derived import build_skeleton
from core.pose.intake import from_landmarks, to_metric_xy, to_patient_sides

_KEEP = 20                      # fired cues kept for the browser to pick up
PEAK_PCT = 80.0                 # rom_pct at/above this is the "peak" phase
REST_PCT = 15.0                 # rom_pct at/below this is the "valley" (rest) phase


def phase_for(rom_pct: Optional[float]) -> str:
    if rom_pct is None or rom_pct != rom_pct:
        return "any"
    if rom_pct >= PEAK_PCT:
        return "peak"
    if rom_pct <= REST_PCT:
        return "valley"
    return "moving"


def joint_metrics(skel: np.ndarray, cfg: Dict[str, Any], side: str) -> Dict[str, Optional[float]]:
    """{"angle:<joint id>": degrees} for every joint of a pose config (one frame)."""
    out: Dict[str, Optional[float]] = {}
    try:
        angles = config_joint_angles(skel, cfg, side, min_visibility=0.5)
    except ValueError:
        return out
    for joint in cfg.get("joints", []):
        jid = joint["id"]
        if jid in angles:
            vals = [float(angles[jid])]
        else:
            vals = [float(angles[k]) for k in (f"left_{jid}", f"right_{jid}") if k in angles]
        vals = [v for v in vals if v == v]
        out[f"angle:{jid}"] = max(vals) if vals else None
    return out


class LiveCues:
    def __init__(self):
        self._lock = threading.Lock()
        self._cfg_id: Optional[str] = None
        self._engine: Optional[CueEngine] = None
        self._cfg: Optional[Dict[str, Any]] = None
        self._n = 0
        self._recent: Deque[Dict[str, Any]] = collections.deque(maxlen=_KEEP)

    def reset(self) -> None:
        """New session: forget timers and cooldowns (the numbering keeps counting up)."""
        with self._lock:
            if self._engine is not None:
                self._engine.reset()
            self._recent.clear()

    def _engine_for(self, exercise_name: str) -> Optional[CueEngine]:
        from exercises.registry import get_registry
        cfg = get_registry().find(exercise_name or "")
        cid = cfg["id"] if cfg else None
        if cid != self._cfg_id:
            self._cfg_id, self._cfg = cid, cfg
            self._engine = CueEngine(cfg) if cfg and cfg.get("tracker") == "pose" else None
        return self._engine

    def update(self, t: float, landmarks: Optional[Sequence[Any]], frame_shape, exercise_name: str,
               side: str, values: Dict[str, Optional[float]]) -> List[Dict[str, Any]]:
        """Evaluate one frame. values: rom_pct / stability / smoothness / balance of this
        frame. Returns the cues that fired now (also kept for snapshot())."""
        with self._lock:
            eng = self._engine_for(exercise_name)
            if eng is None or not eng.cues:
                return []
            metrics = dict(values)
            if landmarks is not None and frame_shape is not None:
                h, w = frame_shape[0], frame_shape[1]
                pose = to_patient_sides(from_landmarks(landmarks), True)   # live frames are mirrored
                skel = build_skeleton(to_metric_xy(pose, w, h))
                metrics.update(joint_metrics(skel, self._cfg, side if side in ("left", "right") else "both"))
            fired = eng.update(t, metrics, phase_for(metrics.get("rom_pct")))
            for c in fired:
                self._n += 1
                self._recent.append(dict(c, n=self._n))
            return fired

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._recent)
