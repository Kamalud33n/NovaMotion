# Exercises

One JSON file per exercise, validated against `_schema.json` by `validator.py`.
Games live in `games/`; their logic stays in `game/<id>/worker.py` (only settings are config).

## Add an exercise (no code changes)
1. Copy a similar file, e.g. `elbow_rehab.json`, to `<new_id>.json`, and set `"id": "<new_id>"`.
2. Edit the joints (3 landmark names = angle at the middle one; 2 names + `reference` = the
   segment's tilt against vertical/horizontal), the rep thresholds, targets and cues.
   Non-primary joints can exist just for cues (e.g. `angle:trunk` for "Keep your back straight").
3. Run `python -m exercises.validate`, then restart the app. It appears in the session list,
   the Exercises page, reports and progress automatically.
4. Record a baseline on the session page (Baseline → Record baseline). No config edit needed.

Examples added this way (Stage 9, JSON only): `bicep_curl.json` (elbow + an "elbow by your side"
cue), `lateral_raise.json` (shoulder abduction + back-straight cue), `side_bend.json` (a centre
2-point trunk joint as the primary signal + a hips-level cue). `tests/test_new_exercises.py`
checks that no code names them and that the live path counts their reps.

If an exercise cannot be described with these fields, it is a gap. Report it rather than adding code for one exercise.

## Conventions
- `left_*` / `right_*` are the patient's real side. The pipeline handles the mirrored camera.
- Point names are the 33 MediaPipe Pose landmarks plus derived points
  (`pelvis_center`, `lumbar`, `mid_spine`, `thoracic`, `neck_base`, `neck_top`, `head_center`, `face_center`). See `core/pose/landmarks.py`.
- This is an approximation built from 33 landmarks, not a dense body model.

## Known limits (enforced by the validator)
Supine/lying exercises, forearm rotation, hip rotation and hand/finger therapy are not reliable
with 33 pose landmarks. Configs tagged with them can only be `experimental` or `unsupported`,
and need a `support_note` that the UI shows. The spine line is interpolated (straight), so back rounding
is not measured. Nothing here is clinically validated; validation is separate work.
