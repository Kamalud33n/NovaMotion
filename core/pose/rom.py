"""Raw joint angle -> range of motion (degrees moved away from neutral), as declared
by an exercise config's joint "rom" block. Mirrors services/metrics.angle_to_rom."""
from typing import Optional

import numpy as np


def angle_to_rom(angle: Optional[float], transform: str, offset: float = 0.0) -> Optional[float]:
    """raw:        ROM = angle               (e.g. shoulder hip-shoulder-elbow)
    inverted:   ROM = 180 - angle         (joint straight ~180, shrinks when flexed)
    abs_offset: ROM = |angle - offset|    (e.g. ankle, neutral ~90)
    Result is clamped to 0..180."""
    if angle is None:
        return None
    if transform == "raw":
        rom = angle
    elif transform == "inverted":
        rom = 180.0 - angle
    elif transform == "abs_offset":
        rom = abs(angle - offset)
    else:
        raise ValueError(f"unknown rom transform: {transform!r}")
    return max(0.0, min(180.0, rom))


def angle_to_rom_array(angle: np.ndarray, transform: str, offset: float = 0.0) -> np.ndarray:
    """Vectorised angle_to_rom; NaN stays NaN."""
    a = np.asarray(angle, dtype=float)
    if transform == "raw":
        rom = a
    elif transform == "inverted":
        rom = 180.0 - a
    elif transform == "abs_offset":
        rom = np.abs(a - offset)
    else:
        raise ValueError(f"unknown rom transform: {transform!r}")
    return np.clip(rom, 0.0, 180.0)
