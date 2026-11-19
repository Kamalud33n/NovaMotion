"""NovaMotion movement core: pure, exercise-agnostic building blocks.

    core.pose      landmark names, derived points, joint angles      (Stage 2)
    core.filters   One Euro filter, visibility gating, bone lengths  (Stage 3)
    core.analysis  rep detection, DTW scoring, cue engine            (Stages 6-7)

Everything here is driven by exercise configs (exercises/*.json); nothing in core
may branch on an exercise name. Input is MediaPipe Pose (33 landmarks) plus a small
set of derived points - this is an approximation, not a dense body model.
"""
