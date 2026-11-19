"""Generic peak/valley rep splitter (exercise-agnostic).

Works on any 1-D movement signal (e.g. the primary ROM from core.pose.angles.primary_rom).
Thresholds are fractions of the signal's own range (robust 5th..95th percentile), so it works
for any joint and any person:

    a rep starts at the last frame at/below the valley threshold,
    peaks above the peak threshold,
    and ends when the signal is back at/below the valley threshold.

Used to cut the therapist's baseline into reps (Stage 5): a few clean, full reps. NOT for
patient sessions as-is: on real patient recordings the range-relative thresholds also count
partial attempts below the target (e.g. 16 movements vs 6 target-reaching reps), so patient
reps stay target-based (exercise config thresholds, Stage 6).
"""
from typing import Dict, List

import numpy as np


def _median3(x: np.ndarray) -> np.ndarray:
    out = x.copy()
    for i in range(1, len(x) - 1):
        w = x[i - 1:i + 2]
        w = w[np.isfinite(w)]
        if len(w):
            out[i] = float(np.median(w))
    return out


def segment_reps(signal, t, peak_frac: float = 0.6, valley_frac: float = 0.3,
                 min_rep_s: float = 0.5, min_range: float = 5.0) -> List[Dict[str, float]]:
    """[{start, peak, end (frame indices), start_t, end_t, peak_value}] in order.
    min_range: signal units (degrees) the movement must span, else no reps."""
    x = np.asarray(signal, dtype=float)
    t = np.asarray(t, dtype=float)
    if len(x) < 3 or not np.isfinite(x).any():
        return []
    x = _median3(x)
    lo, hi = np.nanpercentile(x, 5), np.nanpercentile(x, 95)
    if hi - lo < min_range:
        return []
    peak_th, valley_th = lo + peak_frac * (hi - lo), lo + valley_frac * (hi - lo)
    reps, armed, in_rep = [], False, False
    start = peak = None
    last_valley = None
    for i, v in enumerate(x):
        if not np.isfinite(v):
            continue
        if v <= valley_th:
            if in_rep:
                if t[i] - t[start] >= min_rep_s:
                    reps.append({"start": int(start), "peak": int(peak), "end": int(i),
                                 "start_t": float(t[start]), "end_t": float(t[i]),
                                 "peak_value": float(x[peak])})
                in_rep = False
            armed, last_valley = True, i
        elif in_rep:
            if v > x[peak]:
                peak = i
        elif armed and v >= peak_th:
            in_rep, start, peak = True, last_valley, i
    return reps
