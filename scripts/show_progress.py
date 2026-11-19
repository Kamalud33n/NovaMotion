"""Show what the rebuild (Stages 1-2) can do so far. No MySQL or camera needed.

    python scripts/show_progress.py                 exercise list + a skeleton demo
    python scripts/show_progress.py REC-XXXXXXXX    use that recording from data/keypoints
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pose.angles import TRACKED_VALUE_COUNT, config_joint_angles, primary_rom, standard_angles  # noqa: E402
from core.pose.derived import SKELETON_INDEX, SKELETON_POINTS, SPINE_NOTE, build_skeleton  # noqa: E402
from core.pose.intake import as_pose_array, to_metric_xy, to_patient_sides  # noqa: E402
from exercises.registry import get_registry  # noqa: E402


def show_exercises(reg):
    print("=== Stage 1: exercises loaded from exercises/*.json ===")
    for c in reg.list(include_unsupported=True):
        note = f"  ({c['support_note'][:60]}...)" if c.get("support_note") else ""
        print(f"  {c['id']:<17} {c['name']:<20} {c['category']:<11} {c['support']}{note}")
    print(f"  {len(reg)} configs valid.\n")


def find_recording(wanted):
    for meta_path in sorted((ROOT / "data" / "keypoints").glob("*/*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("kind") != "pose" or not meta_path.with_suffix(".npz").is_file():
            continue
        if wanted is None or meta_path.stem == wanted:
            return meta, meta_path.with_suffix(".npz")
    return None, None


def demo_pose():
    """A simple standing pose, used when there are no recordings (patient-side, image units)."""
    p = np.zeros((1, 33, 4))
    p[..., 3] = 1.0
    pts = {"nose": (0.50, 0.15), "left_ear": (0.53, 0.16), "right_ear": (0.47, 0.16),
           "left_shoulder": (0.58, 0.30), "right_shoulder": (0.42, 0.30),
           "left_elbow": (0.66, 0.42), "right_elbow": (0.34, 0.42),
           "left_wrist": (0.70, 0.30), "right_wrist": (0.32, 0.55),
           "left_index": (0.71, 0.27), "right_index": (0.31, 0.58),
           "left_hip": (0.55, 0.58), "right_hip": (0.45, 0.58),
           "left_knee": (0.56, 0.75), "right_knee": (0.44, 0.75),
           "left_ankle": (0.56, 0.92), "right_ankle": (0.44, 0.92),
           "left_foot_index": (0.59, 0.95), "right_foot_index": (0.41, 0.95)}
    from core.pose.landmarks import POSE_INDEX
    for name, (x, y) in pts.items():
        p[0, POSE_INDEX[name], :2] = (x, y)
    return p


def show_skeleton(reg, wanted):
    print("=== Stage 2: skeleton builder ===")
    meta, npz = find_recording(wanted)
    if meta is None:
        if wanted:
            print(f"  recording {wanted} not found under data/keypoints; using a demo pose")
        else:
            print("  no recordings in data/keypoints (copy your data/ folder here); using a demo pose")
        skel = build_skeleton(to_metric_xy(demo_pose(), 16, 9))
        label, side, frame = "demo pose", "both", 0
    else:
        cap = meta["capture"]
        with np.load(npz) as z:
            pose = as_pose_array(z["pose"])
        pose = to_patient_sides(pose, mirrored=bool(cap.get("pose_names_swapped", True)))
        skel = build_skeleton(to_metric_xy(pose, cap["frame_width"], cap["frame_height"]))
        label, side = meta["label"], meta.get("side") or "both"
        frame = len(skel) // 2
        print(f"  recording {npz.stem}: {label}, side {side}, {len(skel)} frames (showing frame {frame})")

    angles = standard_angles(skel)
    print(f"  {len(SKELETON_POINTS)} points + {len(angles)} angles = {TRACKED_VALUE_COUNT} tracked values "
          "(from MediaPipe's 33 landmarks; an approximation)")
    print("  derived points (x, y in frame-height units, visibility):")
    for name in ("pelvis_center", "lumbar", "mid_spine", "thoracic", "neck_base", "neck_top", "head_center", "face_center"):
        x, y, _, v = skel[frame, SKELETON_INDEX[name]]
        print(f"    {name:<14} ({x:5.3f}, {y:5.3f})  vis {v:4.2f}")
    print(f"  note: {SPINE_NOTE}")
    print("  standard angles (degrees, '-' = not visible enough):")
    for name, series in angles.items():
        v = series[frame]
        print(f"    {name:<15} {'-' if np.isnan(v) else f'{v:6.1f}'}")

    cfg = reg.find(label)
    if cfg and cfg["tracker"] == "pose" and cfg["rep_detection"]["method"] == "peak_valley":
        rom = primary_rom(config_joint_angles(skel, cfg, side), cfg, side)
        ok = rom[np.isfinite(rom)]
        print(f"  {cfg['name']} movement signal (range of motion): "
              f"min {ok.min():.1f}, max {ok.max():.1f}, frame {frame}: {rom[frame]:.1f} deg")


if __name__ == "__main__":
    registry = get_registry()
    show_exercises(registry)
    show_skeleton(registry, sys.argv[1] if len(sys.argv) > 1 else None)
