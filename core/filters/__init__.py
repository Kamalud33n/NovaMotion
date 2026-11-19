"""Smoothing and occlusion handling (Stage 3).

    one_euro    adaptive low-pass filter (steady when still, low lag when moving)
    visibility  visibility gate with hysteresis (no blinking joints)
    bones       bone-length constraint (rejects stretched / shrunk limbs)
    stabilizer  all of the above + hold-last-good-position per landmark
"""
