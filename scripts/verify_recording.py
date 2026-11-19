"""Sanity-check a saved keypoint recording (.npz + .json) from a real session.

Standalone: needs only numpy. Run from the project root:

    python scripts/verify_recording.py                     # newest recording under data/keypoints
    python scripts/verify_recording.py data/keypoints/PAT-XXXX/REC-XXXXXXXXXXXX.npz
    python scripts/verify_recording.py --dir /path/to/keypoints --all

Prints one PASS / WARN / FAIL line per check and a short summary. Exit code 1 if any
recording has a FAIL (WARN never fails). The thresholds are heuristics, not ML rules:
they exist to catch a broken pipeline (flipped data, empty landmarks, frozen counters).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

DEFAULT_DIR = "data/keypoints"


class Report:
    def __init__(self):
        self.fails = 0
        self.warns = 0

    def ok(self, msg):
        print(f"  PASS  {msg}")

    def warn(self, msg):
        self.warns += 1
        print(f"  WARN  {msg}")

    def fail(self, msg):
        self.fails += 1
        print(f"  FAIL  {msg}")


def _pct(x, total):
    return 100.0 * x / total if total else 0.0


def _check_pop_sides(r: "Report", arrays, events) -> None:
    """The event `side` is the patient's real side; pose left_*/right_* names are the opposite
    (frame is flipped before inference). Check that against the raised wrist at each pop."""
    t = arrays["t"]
    pose = arrays["pose"].astype(np.float32)
    same = opposite = 0
    for e in events:
        side = e.get("side")
        if e.get("type") != "pop" or side not in ("left", "right"):
            continue
        i = int(np.argmin(np.abs(t - float(e.get("t", np.nan)))))
        ly, ry = pose[i, 15, 1], pose[i, 16, 1]          # y grows downwards: smaller = higher
        if not (np.isfinite(ly) and np.isfinite(ry)) or abs(ly - ry) < 0.08:
            continue
        raised = "left" if ly < ry else "right"
        same += raised == side
        opposite += raised != side
    total = same + opposite
    if total < 3:
        print("  info  too few clear pops to check left/right naming")
    elif opposite / total >= 0.8:
        r.ok(f"pop side = patient's real side; pose wrist names are the opposite ({opposite}/{total}), "
             "as pose_names_swapped=true says")
    elif same / total >= 0.8:
        r.warn(f"pose wrist names MATCH the patient side in {same}/{total} pops: pose_names_swapped may be wrong here")
    else:
        r.warn(f"pop side vs raised wrist is inconsistent ({same} same / {opposite} opposite)")


def verify(npz_path: Path) -> Report:
    r = Report()
    print(f"\n== {npz_path}")
    json_path = npz_path.with_suffix(".json")
    if not json_path.is_file():
        r.fail("meta .json is missing next to the .npz")
        return r
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as data:
        arrays = {k: data[k] for k in data.files}

    # ---- structure ------------------------------------------------------------
    kind = meta.get("kind")
    n = int(len(arrays.get("t", [])))
    print(f"  kind={kind} label={meta.get('label')!r} side={meta.get('side')} "
          f"mode={(meta.get('extra') or {}).get('mode')} frames={n} "
          f"duration={meta.get('duration_seconds')}s fps={meta.get('avg_fps')}")
    print(f"  end_reason={meta.get('end_reason')} truncated={meta.get('truncated')} "
          f"session_id={meta.get('session_id')}")
    for name in ("t", "detected", "focus", "reps", "angle", "pose" if kind == "pose" else "hands"):
        if name not in arrays:
            r.fail(f"array '{name}' missing")
    if r.fails:
        return r
    if n != meta.get("frame_count"):
        r.fail(f"frame_count in meta ({meta.get('frame_count')}) != rows in file ({n})")
    declared = meta.get("arrays", {})
    bad = [k for k, v in declared.items() if k in arrays and list(arrays[k].shape) != v.get("shape")]
    r.ok("array shapes match meta") if not bad else r.fail(f"shape mismatch vs meta: {bad}")
    if n < 30:
        r.warn(f"only {n} frames: too short to judge anything else")
        return r

    # ---- time -----------------------------------------------------------------
    t = arrays["t"]
    if np.isnan(t).any():
        r.fail(f"{int(np.isnan(t).sum())} NaN timestamps")
    else:
        dt = np.diff(t)
        if (dt < 0).any():
            r.fail(f"timestamps go backwards {int((dt < 0).sum())} times")
        else:
            r.ok("timestamps are monotonic")
        dur = float(t[-1] - t[0])
        fps = (n - 1) / dur if dur > 0 else 0.0
        (r.ok if fps >= 10 else r.warn)(f"average {fps:.1f} fps (rep timing is unreliable below ~10)")
        big = int((dt > 0.5).sum())
        (r.ok if big == 0 else r.warn)(f"{big} gap(s) longer than 0.5 s between frames (max {dt.max():.2f} s)")

    # ---- detection / focus ----------------------------------------------------
    det = arrays["detected"].astype(bool)
    det_pct = _pct(int(det.sum()), n)
    (r.ok if det_pct >= 70 else r.warn)(f"person detected in {det_pct:.0f}% of frames")
    focus = arrays["focus"]
    print("  focus codes: " + ", ".join(f"{name}={_pct(int((focus == code).sum()), n):.0f}%"
                                         for name, code in (meta.get("focus_codes") or {}).items()))

    # ---- landmarks ------------------------------------------------------------
    lm = arrays["pose" if kind == "pose" else "hands"].astype(np.float32)
    if det.any():
        lm_det = lm[det]
        finite = np.isfinite(lm_det[..., 0]).any(axis=tuple(range(1, lm_det.ndim - 1)))
        missing = _pct(int((~finite).sum()), int(det.sum()))
        (r.ok if missing < 5 else r.fail)(f"{missing:.1f}% of 'detected' frames have no landmarks stored")
        xy = lm_det[..., :2]
        if kind == "pose":                       # off-screen limbs are extrapolated and flagged low-visibility
            xy = np.where((lm_det[..., 3:4] >= 0.5), xy, np.nan)
        xy = xy[np.isfinite(xy)]
        if xy.size:
            outside = _pct(int(((xy < -0.5) | (xy > 1.5)).sum()), xy.size)
            (r.ok if outside < 1 else r.warn)(f"x/y inside the image range (outside +-0.5 margin: {outside:.2f}%)")
        if kind == "pose":
            vis = lm_det[..., 3]
            vis = vis[np.isfinite(vis)]
            if vis.size:
                (r.ok if 0 <= vis.min() and vis.max() <= 1.0001 else r.fail)(
                    f"visibility in 0..1 (min {vis.min():.2f}, max {vis.max():.2f}, mean {vis.mean():.2f})")
        # frozen skeleton = camera frozen or stale landmarks being re-used
        flat = lm_det.reshape(len(lm_det), -1)
        moved = np.nanstd(flat, axis=0)
        (r.ok if np.nanmax(moved) > 0.01 else r.warn)(
            f"landmarks move over the session (largest per-coordinate std {np.nanmax(moved):.3f})")
    else:
        r.fail("no frame has detected=1")

    # ---- reps -----------------------------------------------------------------
    is_game = (meta.get("extra") or {}).get("mode") == "game"
    reps = arrays["reps"].astype(int)
    valid = reps[reps >= 0]
    if valid.size == 0:
        if is_game:
            print("  info  game recording: no rep counter / per-frame angle (pops are in the events); expected")
        else:
            r.warn("rep counter never recorded (reps stays -1)")
    else:
        drops = int((np.diff(valid) < 0).sum())
        (r.ok if drops == 0 else r.warn)(
            f"rep counter {valid.min()} -> {valid.max()}"
            + ("" if drops == 0 else f", but it decreases {drops} time(s) (reset mid-session?)"))

    # ---- angle ----------------------------------------------------------------
    ang = arrays["angle"].astype(np.float32)
    fin = ang[np.isfinite(ang)]
    if fin.size == 0:
        if not is_game:
            r.warn("angle is never recorded")
    else:
        nan_pct = _pct(int((~np.isfinite(ang)).sum()), n)
        print(f"  angle: min {fin.min():.1f}  max {fin.max():.1f}  mean {fin.mean():.1f}  missing {nan_pct:.0f}%")
        (r.ok if -1 <= fin.min() and fin.max() <= 360 else r.warn)("angle values are in a plausible degree range")
        (r.ok if np.ptp(fin) > 5 else r.warn)(f"angle changes during the session (range {np.ptp(fin):.1f} deg)")

    # ---- events ---------------------------------------------------------------
    events = meta.get("events") or []
    kinds = {}
    for e in events:
        kinds[e.get("type")] = kinds.get(e.get("type"), 0) + 1
    print(f"  events: {len(events)} {kinds}")
    if events:
        ts = np.array([e.get("t", np.nan) for e in events], dtype=float)
        inside = np.isfinite(ts) & (ts >= t[0] - 1) & (ts <= t[-1] + 1)
        (r.ok if inside.all() else r.warn)("event timestamps lie inside the recording")
    if is_game and not events:
        r.warn("game recording has no events (pops/phase changes are missing)")
    if is_game and kind == "pose":
        _check_pop_sides(r, arrays, events)

    # ---- housekeeping ---------------------------------------------------------
    (r.ok if not meta.get("truncated") else r.warn)("recording not truncated by KEYPOINT_MAX_FRAMES")
    if not meta.get("session_id"):
        r.warn("not linked to a saved session (normal until the session is saved)")
    if meta.get("capture"):
        r.ok("capture meta present (mirror / model / frame size)")
    else:
        r.warn("capture meta missing")
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", help="a recording .npz; default: newest under --dir")
    ap.add_argument("--dir", default=DEFAULT_DIR, help=f"recordings folder (default {DEFAULT_DIR})")
    ap.add_argument("--all", action="store_true", help="check every finished recording under --dir")
    args = ap.parse_args()

    if args.path:
        files = [Path(args.path)]
    else:
        base = Path(args.dir)
        files = sorted((p for p in base.glob("*/*.npz") if not p.name.endswith(".partial.npz")),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            print(f"No finished recordings under {base.resolve()}. Run a session with consent ON "
                  "and KEYPOINT_RECORDING_ENABLED=true first.")
            return 1
        if not args.all:
            files = files[:1]
    fails = warns = 0
    for f in files:
        rep = verify(f)
        fails += rep.fails
        warns += rep.warns
    print(f"\n{len(files)} recording(s): {fails} FAIL, {warns} WARN")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())