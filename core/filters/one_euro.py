"""One Euro filter (Casiez, Roussel & Vogel, CHI 2012), vectorised.

An adaptive low-pass filter: strong smoothing when a point is still (removes jitter),
little smoothing when it moves fast (low lag). One filter instance handles any number of
values at once (e.g. 33 landmarks x 3 coordinates).

    f = OneEuroFilter(min_cutoff=1.0, beta=0.3)
    y = f(t, x)                 # t in seconds, x array; first call returns x unchanged
    f.reset(mask)               # restart chosen values (e.g. a joint that re-appeared)

Parameters: min_cutoff (Hz) lower = steadier when still; beta higher = less lag in fast
movement; d_cutoff (Hz) smoothing of the speed estimate.
"""
from typing import Optional

import numpy as np


def _alpha(cutoff, dt):
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.3, d_cutoff: float = 1.0):
        if min_cutoff <= 0 or d_cutoff <= 0 or beta < 0:
            raise ValueError("min_cutoff and d_cutoff must be > 0, beta >= 0")
        self.min_cutoff, self.beta, self.d_cutoff = float(min_cutoff), float(beta), float(d_cutoff)
        self._x: Optional[np.ndarray] = None
        self._dx: Optional[np.ndarray] = None
        self._t: Optional[float] = None

    def reset(self, mask: Optional[np.ndarray] = None) -> None:
        """Forget the history of all values, or only where mask is True."""
        if mask is None or self._x is None:
            self._x = self._dx = self._t = None
            return
        self._x = np.where(mask, np.nan, self._x)

    def __call__(self, t: float, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._x is None or self._t is None or self._x.shape != x.shape:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), float(t)
            return x.copy()
        dt = float(t) - self._t
        if dt <= 0:                                   # same / older timestamp: nothing new to learn
            return np.where(np.isnan(self._x), x, self._x)
        fresh = np.isnan(self._x) | np.isnan(x)       # restarted or missing values pass straight through
        prev = np.where(fresh, x, self._x)
        dx = (x - prev) / dt
        dx_hat = self._dx + _alpha(self.d_cutoff, dt) * (dx - self._dx)
        dx_hat = np.where(fresh, 0.0, dx_hat)
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        y = prev + _alpha(cutoff, dt) * (x - prev)
        y = np.where(fresh, x, y)
        self._x, self._dx, self._t = y, np.nan_to_num(dx_hat), float(t)
        return y.copy()
