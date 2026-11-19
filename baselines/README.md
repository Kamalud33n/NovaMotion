# Baselines

One folder per exercise id: `baselines/<exercise_id>/<name>.npz` (+ `.json` meta).
A therapist records the reference movement once (Stage 5). Only the joint-angle and
normalised-coordinate time series are stored. No video or images are ever saved here.

An exercise config points at its baseline with `"baseline": {"file": "baselines/<id>/<name>.npz"}`.
Until one is recorded, `file` is `null` and DTW scoring is skipped.
