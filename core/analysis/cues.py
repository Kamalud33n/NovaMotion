"""Config-driven cues (Stage 7): the "cues" list of an exercise config decides what the
patient is told, instead of text hard-coded in services/metrics.py.

    rep_end_feedback(cfg, metrics, done, range_pct)   -> the one message for a finished attempt
    CueEngine(cfg).update(t, metrics, phase)          -> messages that fire this frame (continuous)

A cue (exercises/_schema.json):
    {"id", "group"?, "when": {"metric", "op", "value", "phase"?, "for_s"?},
     "message", "cooldown_s", "severity"?}

metric: rom_pct (% of target ROM), stability, smoothness, balance, or angle:<joint id>.
op: < <= > >= on a number, inside / outside on [min, max].
Within one group the list order is priority and only the first matching cue fires.
for_s: the condition must hold that long before the cue fires (continuous cues only).
cooldown_s: the same cue does not fire again within that many seconds.

Cues are coaching prompts from simple thresholds, not a clinical assessment.
"""
from typing import Any, Dict, Iterable, List, Optional

GOOD_REP = "Good rep"

# Used when a config has no rep_end cues: the exact rules metrics.py had before Stage 7.
DEFAULT_REP_END_CUES: List[Dict[str, Any]] = [
    {"id": "raise_higher", "group": "rep_feedback", "message": "Raise higher", "cooldown_s": 0,
     "when": {"metric": "rom_pct", "op": "<", "value": 90, "phase": "rep_end"}},
    {"id": "keep_steady", "group": "rep_feedback", "message": "Keep body steady", "cooldown_s": 0,
     "when": {"metric": "stability", "op": "<", "value": 70, "phase": "rep_end"}},
    {"id": "move_smoother", "group": "rep_feedback", "message": "Move smoother", "cooldown_s": 0,
     "when": {"metric": "smoothness", "op": "<", "value": 70, "phase": "rep_end"}},
]


def wrong_rep_message(range_pct: float) -> str:
    return f"Wrong rep - reached only {range_pct:.0f}% of target"


def condition_met(when: Dict[str, Any], metrics: Dict[str, Optional[float]]) -> bool:
    """True when the cue's condition holds. A metric that is missing or None never matches."""
    v = metrics.get(when["metric"])
    if v is None:
        return False
    v = float(v)
    if v != v:                                   # NaN
        return False
    op, ref = when["op"], when["value"]
    if op in ("inside", "outside"):
        lo, hi = float(ref[0]), float(ref[1])
        inside = lo <= v <= hi
        return inside if op == "inside" else not inside
    ref = float(ref)
    return {"<": v < ref, "<=": v <= ref, ">": v > ref, ">=": v >= ref}[op]


def _phase(cue: Dict[str, Any]) -> str:
    return cue["when"].get("phase", "any")


def rep_end_cues(cfg: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cues = [c for c in (cfg or {}).get("cues", []) if _phase(c) == "rep_end"]
    return cues or DEFAULT_REP_END_CUES


def rep_end_feedback(cfg: Optional[Dict[str, Any]], metrics: Dict[str, Optional[float]],
                     done: bool = True, range_pct: Optional[float] = None) -> str:
    """Message for one finished attempt. Wrong attempts (fell back before the target) keep their
    own message; otherwise the first matching rep_end cue in config order, else "Good rep"."""
    if not done:
        return wrong_rep_message(range_pct if range_pct is not None else float(metrics.get("rom_pct") or 0))
    for cue in rep_end_cues(cfg):
        if condition_met(cue["when"], metrics):
            return cue["message"]
    return GOOD_REP


class CueEngine:
    """Continuous cues (phase any / moving / peak / valley), evaluated every frame.

    update(t, metrics, phase) returns the cues that fire now, as
    [{"id", "message", "severity", "t"}]. A cue fires once its condition has held for for_s
    seconds, then not again for cooldown_s; within a group only the first cue (list order)
    that is ready fires, and only one cue per group per frame."""

    def __init__(self, cfg: Optional[Dict[str, Any]]):
        self.cues = [c for c in (cfg or {}).get("cues", []) if _phase(c) != "rep_end"]
        self.reset()

    def reset(self) -> None:
        self._since: Dict[str, Optional[float]] = {c["id"]: None for c in self.cues}
        self._last: Dict[str, float] = {}

    def update(self, t: float, metrics: Dict[str, Optional[float]], phase: str = "any") -> List[Dict[str, Any]]:
        fired: List[Dict[str, Any]] = []
        used_groups = set()
        for cue in self.cues:
            cid, when = cue["id"], cue["when"]
            want = when.get("phase", "any")
            ok = (want == "any" or want == phase) and condition_met(when, metrics)
            if not ok:
                self._since[cid] = None
                continue
            if self._since[cid] is None:
                self._since[cid] = t
            if t - self._since[cid] < float(when.get("for_s", 0)):
                continue
            last = self._last.get(cid)
            if last is not None and t - last < float(cue.get("cooldown_s", 0)):
                continue
            group = cue.get("group") or cid
            if group in used_groups:
                continue
            used_groups.add(group)
            self._last[cid] = t
            fired.append({"id": cid, "message": cue["message"], "severity": cue.get("severity", "info"),
                          "t": round(t, 2)})
        return fired


def messages(cfg: Optional[Dict[str, Any]]) -> Iterable[str]:
    """Every message an exercise can show (for docs and tests)."""
    return [c["message"] for c in (cfg or {}).get("cues", [])]
