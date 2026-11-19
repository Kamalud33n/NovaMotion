"""Stage 6: per-rep match against the therapist baseline (DTW), 0-100, NULL when the session
had no baseline (all sessions before Stage 6). Additive: nothing is dropped or rewritten."""
DESCRIPTION = "exercise_results.dtw_score: per-rep match with the baseline (0-100, nullable)"


def upgrade(ops) -> None:
    if ops.has_table("exercise_results"):
        ops.add_column("exercise_results", "dtw_score", "FLOAT NULL")
