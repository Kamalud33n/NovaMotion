"""Landmark intake, derived points and joint angles (pure functions).

    intake   MediaPipe / recordings -> (..., 33, 4) arrays; patient sides; aspect ratio
    derived  33 landmarks -> 39-point skeleton (pelvis, spine x3, neck, head)
    angles   standard 17-angle catalogue + exercise-config joint angles + primary ROM
    rom      joint angle -> range of motion
"""
