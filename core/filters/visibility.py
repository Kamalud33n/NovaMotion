"""Visibility gating with hysteresis.

MediaPipe reports a visibility (0..1) per landmark. A single threshold makes a joint blink
on and off when the value hovers around it, so a landmark becomes visible at >= v_on and
stays visible until it drops below v_off (v_off < v_on).
"""
import numpy as np


class VisibilityGate:
    def __init__(self, n: int = 33, v_on: float = 0.6, v_off: float = 0.4):
        if not 0 <= v_off <= v_on <= 1:
            raise ValueError("need 0 <= v_off <= v_on <= 1")
        self.v_on, self.v_off = v_on, v_off
        self.visible = np.zeros(n, dtype=bool)

    def reset(self) -> None:
        self.visible[:] = False

    def update(self, vis) -> np.ndarray:
        """vis: visibility per landmark (NaN = missing). Returns the visible mask."""
        v = np.nan_to_num(np.asarray(vis, dtype=float), nan=0.0)
        self.visible = np.where(self.visible, v >= self.v_off, v >= self.v_on)
        return self.visible.copy()
