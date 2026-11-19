"""Rep-vs-baseline shape matching with Dynamic Time Warping (Stage 6).

DTW lines two movement curves up in time before comparing them, so a patient who moves
slower or faster than the therapist is not penalised for speed, only for shape and size.

    template = build_template(rom, rep_start, rep_end)       # from a therapist baseline
    score, gap = match_score(rep_curve, template, tol_deg)   # 0-100, mean gap in degrees

What is compared (both curves cut by the same rule, see active_part): the rise, the peak and
the early descent of the rep. The live rep window closes on the way down, so the late descent
is not part of the comparison.

Score: gap 0 -> 100, gap = 1 tolerance -> ~67, gap >= 3 tolerances -> 0, where the tolerance
is the exercise config's targets.tolerance_pct x the baseline's peak (degrees).
Not clinically validated: the score says how close the movement curve is to the baseline,
nothing more.
"""
from typing import Optional, Sequence, Tuple

import numpy as np

N_POINTS = 60
START_FRAC = 0.15        # the active part starts where the curve has risen 15 % of its range
END_FRAC = 0.70          # ...and ends where it has fallen back to 70 % of its range after the peak
BAND = 0.2               # Sakoe-Chiba band: warping limited to 20 % of the length


def resample(curve, n: int = N_POINTS) -> np.ndarray:
    c = np.asarray(curve, dtype=float)
    c = c[np.isfinite(c)]
    if len(c) == 0:
        return np.full(n, np.nan)
    if len(c) == 1:
        return np.full(n, c[0])
    return np.interp(np.linspace(0, len(c) - 1, n), np.arange(len(c)), c)


def active_part(curve, start_frac: float = START_FRAC, end_frac: float = END_FRAC) -> np.ndarray:
    """The rise, peak and early descent of one rep (the same cut for patient and baseline)."""
    c = np.asarray(curve, dtype=float)
    ok = np.isfinite(c)
    if ok.sum() < 3:
        return c[ok]
    c = c[ok]
    lo, peak_i = float(np.min(c)), int(np.argmax(c))
    rng = float(c[peak_i]) - lo
    if rng <= 1e-9:
        return c
    rise = np.flatnonzero(c[:peak_i + 1] >= lo + start_frac * rng)
    start = int(rise[0]) if len(rise) else 0
    fall = np.flatnonzero(c[peak_i:] <= lo + end_frac * rng)
    end = peak_i + int(fall[0]) if len(fall) else len(c) - 1
    return c[start:end + 1]


def dtw_distance(a, b, band: float = BAND) -> float:
    """Mean absolute difference along the best DTW alignment (same units as the curves)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float("nan")
    w = max(int(band * max(n, m)), abs(n - m))
    cost = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1))
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - w), min(m, i + w)
        for j in range(lo, hi + 1):
            d = abs(a[i - 1] - b[j - 1])
            choices = (cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1])
            k = int(np.argmin(choices))
            prev = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[k]
            cost[i, j] = d + choices[k]
            steps[i, j] = steps[prev] + 1
    return float(cost[n, m] / steps[n, m])


def build_template(rom, rep_start: Sequence[int], rep_end: Sequence[int], n: int = N_POINTS) -> Optional[np.ndarray]:
    """Average shape of the baseline's reps (active part, resampled to n points), or None."""
    rom = np.asarray(rom, dtype=float)
    curves = []
    for s, e in zip(rep_start, rep_end):
        part = active_part(rom[int(s):int(e) + 1])
        if len(part) >= 3:
            curves.append(resample(part, n))
    return np.mean(curves, axis=0) if curves else None


def match_score(curve, template, tol_deg: float) -> Tuple[Optional[float], Optional[float]]:
    """(score 0-100, mean gap in degrees) of one rep against the template; (None, None) when
    the rep is too short to compare."""
    part = active_part(curve)
    if template is None or len(part) < 3 or tol_deg <= 0:
        return None, None
    gap = dtw_distance(resample(part, len(template)), template)
    if not np.isfinite(gap):
        return None, None
    score = 100.0 * max(0.0, 1.0 - gap / (3.0 * tol_deg))
    return round(score, 1), round(gap, 2)
