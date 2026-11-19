"""Build a therapist baseline from captured frames (pure; saving is services/baselines.py).

Input: raw MediaPipe frames as captured live (frame flipped before inference, so names are
mirrored), the frame size and the exercise config. Output arrays (coordinates and angles only):

    t           seconds from the first frame
    pose_norm   (N, 33, 4) display pose, patient sides, normalised (pelvis origin, torso = 1),
                Stage 3 stabilised (for the Me vs Baseline replay)
    states      (N, 33) Stage 3 state per point (1 visible, 2 held, 0 hidden)
    rom         (N,) primary range of motion from the RAW landmarks (same as live analysis)
    angle__<k>  (N,) raw angle of each config joint, e.g. angle__right_shoulder
    rep_start / rep_peak / rep_end   frame indices of each rep (core.analysis.reps)

plus a summary with quality checks shown to the therapist before saving.
"""
from typing import Any, Dict, Optional

import numpy as np

from core.analysis.normalise import normalise_pose
from core.analysis.reps import segment_reps
from core.filters.stabilizer import VISIBLE, stabilize_series
from core.pose.angles import config_joint_angles, primary_rom
from core.pose.derived import build_skeleton
from core.pose.intake import as_pose_array, to_metric_xy, to_patient_sides
from core.pose.landmarks import POSE_INDEX

SCHEMA_VERSION = 1
MIN_REPS = 2
MIN_COVERAGE = 0.8
MAX_SECONDS = 180.0


class BaselineError(ValueError):
    pass


def supports_baseline(cfg: Dict[str, Any]) -> bool:
    """Pose exercises with peak/valley reps; not games, balance or the hand model."""
    return (cfg.get("tracker") == "pose" and cfg.get("category") != "game"
            and cfg.get("rep_detection", {}).get("method") == "peak_valley")


def _required(cfg: Dict[str, Any], side: str):
    names = cfg.get("required_landmarks", [])
    if side in ("left", "right"):
        other = "right_" if side == "left" else "left_"
        names = [n for n in names if not n.startswith(other)]
    return [POSE_INDEX[n] for n in names if n in POSE_INDEX]


def build_baseline(t, pose, cfg: Dict[str, Any], side: str, frame_width: float, frame_height: float,
                   world=None, mirrored: bool = True) -> Dict[str, Any]:
    if not supports_baseline(cfg):
        raise BaselineError(f"{cfg.get('id')}: a baseline needs a pose exercise with reps")
    if side not in ("left", "right", "both"):
        raise BaselineError("side must be left, right or both")
    t = np.asarray(t, dtype=float)
    pose = as_pose_array(pose)
    if len(t) != len(pose) or len(t) < 10:
        raise BaselineError("not enough frames (need at least 10)")
    t = t - t[0]

    patient = to_patient_sides(pose, mirrored)
    metric = to_metric_xy(patient, frame_width, frame_height)
    w = None
    if world is not None:
        w = to_patient_sides(as_pose_array(world), mirrored)

    # analysis: raw landmarks, exactly like the live rep counter
    skel = build_skeleton(metric)
    angles = config_joint_angles(skel, cfg, side)
    rom = primary_rom(angles, cfg, side)
    reps = segment_reps(rom, t)

    # display: Stage 3 stabiliser, then normalised for comparison
    disp, states = stabilize_series(metric, t, w)
    pose_norm = normalise_pose(disp)

    req = _required(cfg, side)
    coverage = float(np.mean(states[:, req] == VISIBLE)) if req else 1.0
    duration = float(t[-1]) if len(t) else 0.0
    warnings = []
    if len(reps) < MIN_REPS:
        warnings.append(f"Only {len(reps)} rep(s) found; record at least {MIN_REPS} slow, full reps.")
    if coverage < MIN_COVERAGE:
        warnings.append(f"The body parts this exercise needs were tracked {coverage:.0%} of the time; "
                        "step back so they stay in view.")
    if duration > MAX_SECONDS:
        warnings.append(f"Recording is {duration:.0f} s long; keep a baseline under {MAX_SECONDS:.0f} s.")

    arrays = {
        "t": t.astype(np.float32),
        "pose_norm": pose_norm.astype(np.float32),
        "states": states.astype(np.uint8),
        "rom": rom.astype(np.float32),
        "rep_start": np.array([r["start"] for r in reps], dtype=np.int32),
        "rep_peak": np.array([r["peak"] for r in reps], dtype=np.int32),
        "rep_end": np.array([r["end"] for r in reps], dtype=np.int32),
    }
    for key, series in angles.items():
        arrays[f"angle__{key}"] = np.asarray(series, dtype=np.float32)

    peaks = [r["peak_value"] for r in reps]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "exercise_id": cfg["id"],
        "side": side,
        "frames": int(len(t)),
        "duration_s": round(duration, 1),
        "fps": round(len(t) / duration, 1) if duration > 0 else None,
        "reps": len(reps),
        "rom_peak_mean": round(float(np.mean(peaks)), 1) if peaks else None,
        "rom_peak_range": [round(min(peaks), 1), round(max(peaks), 1)] if peaks else None,
        "rep_duration_mean_s": round(float(np.mean([r["end_t"] - r["start_t"] for r in reps])), 2) if reps else None,
        "tracking_coverage": round(coverage, 3),
        "warnings": warnings,
        "ok": not warnings,
        "content": "coordinates and joint angles only; no video or images",
    }
    return {"arrays": arrays, "summary": summary}


def rep_phase_frame(baseline_reps, baseline_len: int, rep_index: int, phase: float) -> Optional[int]:
    """Frame of the baseline at the same point of a rep: rep_index (0-based, cycles through the
    baseline's reps) at phase 0..1. None when the baseline has no reps."""
    starts, ends = baseline_reps
    if not len(starts):
        return None
    k = rep_index % len(starts)
    f = starts[k] + (ends[k] - starts[k]) * min(1.0, max(0.0, phase))
    return int(min(baseline_len - 1, max(0, round(f))))
