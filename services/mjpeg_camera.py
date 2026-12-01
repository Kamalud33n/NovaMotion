"""
Live camera pipeline for the session page (<img src="/video_feed">), the
only capture path in this in-clinic build. The browser <img> tag decodes the
multipart MJPEG stream natively, no JS frame-decoding / canvas loop needed.
Runs as a sync generator (FastAPI runs sync generators in a thread pool), so
it does not block the asyncio event loop.

It opens cv2.VideoCapture(index) on the machine physically running this
server (the doctor's in-clinic desktop). By default it auto-detects and
prefers a connected USB webcam over the built-in laptop camera (see
_detect_camera_index() below); set the CAMERA_INDEX env var to force a
specific device instead.
"""
import os
import sys
import time
import threading
import datetime
from typing import Dict, Any, Optional

import cv2
import numpy as np

from config import mp_drawing, KEY_LANDMARKS, get_angle, POSE_CONNECTIONS, set_frame_size, get_angle_2d
from config import HAND_CONNECTIONS as _HAND_CONNECTIONS
from core.pose.intake import to_patient_sides
from core.render.stickfigure import draw_hands, draw_stick_figure
from services import metrics
from services import user_context
from services.user_context import UserContext

# Bright, high-visibility drawing specs (default MediaPipe style is dim on a
# 1280x720 frame) — used only as a fallback; primary drawing is done manually
# per-exercise-type via _draw_filtered_skeleton() below.
_MJPEG_LANDMARK_SPEC = (
    mp_drawing.DrawingSpec(color=(0, 230, 120), thickness=1, circle_radius=3)
    if mp_drawing else None
)
_MJPEG_CONNECTION_SPEC = (
    mp_drawing.DrawingSpec(color=(255, 160, 0), thickness=1)
    if mp_drawing else None
)

# Exercise-type → active joints/lines filter
# Instead of drawing the full 33-point skeleton, only draw the connections
# relevant to whichever exercise is currently selected on the session page.
_LS, _RS = "left_shoulder", "right_shoulder"
_LE, _RE = "left_elbow", "right_elbow"
_LW, _RW = "left_wrist", "right_wrist"
_LH, _RH = "left_hip", "right_hip"
_LK, _RK = "left_knee", "right_knee"
_LA, _RA = "left_ankle", "right_ankle"

# NOTE (fix — pose not detecting): visibility threshold used to gate whether
# a joint counts as "visible" for detection + drawing. Lowered from 0.5 -> 0.3
# so partially-visible / poorly-lit joints still register instead of the
# frontend showing "No pose detected — move into frame" indefinitely.
_VISIBILITY_THRESHOLD = 0.3

# Camera device state 
_mjpeg_cap: Optional[cv2.VideoCapture] = None
_mjpeg_active = False
_mjpeg_lock = threading.Lock()

# Background frame reader (fixes growing camera delay)
_mjpeg_latest_frame = None
_mjpeg_frame_id = 0
_mjpeg_frame_lock = threading.Lock()
_mjpeg_reader_thread: Optional[threading.Thread] = None
_mjpeg_reader_running = False



def _rep_debug(ctx, exercise, side, target_rom, primary_angle):
    now = time.time()
    if now - ctx.dbg_last < 1.0:
        return
    ctx.dbg_last = now
    print(f"REPDBG ex={exercise} side={side} target={target_rom} rom={None if primary_angle is None else round(primary_angle, 1)} "
          f"{ctx.metrics.get_rep_debug(target_rom)}")


def _is_hand_exercise(exercise_type: str) -> bool:
    """Hand Grip / Finger Flexion needs MediaPipe Hands (21 finger
    landmarks) instead of — or alongside — Pose, since Pose's landmarks
    stop at the wrist. Decided by the config's "tracker" (Stage 9); names
    without a config keep the old rule."""
    cfg = metrics.exercise_config(exercise_type)
    if cfg is not None:
        return cfg.get("tracker") == "hands"
    ex = (exercise_type or "").lower()
    return "grip" in ex or "finger" in ex


# Standard body lines; an exercise draws the ones whose both ends are in its
# required_landmarks (Stage 9). This is the old Balance set (whole body, no face).
_BODY_PAIRS = [
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
]


def _swap_side(name: str) -> str:
    """Patient side name <-> MediaPipe name (the live frame is mirrored before inference)."""
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


def _config_connections(cfg) -> list:
    """(a, b) MediaPipe-named pairs to draw / check for a pose config: the primary joints'
    point chains, else the standard body lines, both limited to required_landmarks."""
    req = {_swap_side(p) for p in cfg.get("required_landmarks", [])}
    pairs = []
    for j in cfg.get("joints", []):
        if not j.get("primary"):
            continue
        for plist in j["points"].values():
            names = [_swap_side(p) for p in plist]
            pairs += [(a, b) for a, b in zip(names, names[1:]) if a in req and b in req]
    if not pairs:
        pairs = [(a, b) for a, b in _BODY_PAIRS if a in req and b in req]
    seen, out = set(), []
    for a, b in pairs:
        if (a, b) not in seen and (b, a) not in seen:
            seen.add((a, b)); out.append((a, b))
    # a required point no line reaches (e.g. only shoulders + hips for a trunk exercise)
    covered = {p for pair in out for p in pair}
    out += [(p, p) for p in sorted(req - covered) if p in KEY_LANDMARKS]
    return out


def _draw_hand_skeleton(frame, hand_landmarks_list):
    """Draw all detected hands using MediaPipe's own connections — simpler
    than the filtered body-skeleton drawing since we want the full hand."""
    if mp_drawing is None or _HAND_CONNECTIONS is None:
        return
    for hand_landmarks in hand_landmarks_list:
        mp_drawing.draw_landmarks(
            frame, hand_landmarks, _HAND_CONNECTIONS,
            landmark_drawing_spec=_MJPEG_LANDMARK_SPEC,
            connection_drawing_spec=_MJPEG_CONNECTION_SPEC,
        )


# MediaPipe Hands labels each hand "Left"/"Right" assuming a MIRRORED (selfie)
# image. gen_frames() flips the frame BEFORE inference, so the label is already
# the patient's real hand. If Left/Right ever comes out swapped on a particular
# camera setup, flip this one flag to True - nothing else needs to change.
_HAND_LABEL_SWAPPED = False


def _hands_by_label(hand_results, selected):
    """{"left": landmarks, "right": landmarks} for the selected hands, using
    the same label rule as _select_hands()."""
    lms = list(getattr(hand_results, "multi_hand_landmarks", None) or [])
    handed = list(getattr(hand_results, "multi_handedness", None) or [])
    out = {}
    for i, hl in enumerate(lms):
        if i >= len(handed) or not any(hl is sel for sel in selected):
            continue
        try:
            label = handed[i].classification[0].label.lower()
        except Exception:
            continue
        if _HAND_LABEL_SWAPPED:
            label = "left" if label == "right" else "right"
        out.setdefault(label, hl.landmark)
    return out


def _record_frame(ctx, ts, *, pose=None, world=None, hands=None, detected=False, angle=None, reps=None, shape=None):
    """Records RAW landmarks (+ world landmarks): the Stage 3 filters can be re-applied later."""
    rec = ctx.recorder
    if rec.active:
        rec.add_frame(ts, pose=pose, world=world, hands=hands, focus=ctx.pose_data.get("focus"),
                      detected=detected, angle=angle, reps=reps,
                      frame_size=(shape[1], shape[0]) if shape is not None else None)


def _ui_side(side: str) -> str:
    """MetricsState.set_exercise_state() stores the side INVERTED (pose mirror fix).
    Undo that here to get what the doctor actually picked in the UI."""
    s = (side or "both").lower()
    if s == "left":
        return "right"
    if s == "right":
        return "left"
    return "both"


def _select_hands(hand_results, side: str):
    """Return only the hand landmark sets that match the side picked in the UI
    ("both" keeps every detected hand). Previously every detected hand was
    drawn and hand #0 was used for angles no matter which side was selected."""
    lms = list(getattr(hand_results, "multi_hand_landmarks", None) or [])
    if not lms:
        return []
    ui = _ui_side(side)
    if ui == "both":
        return lms
    wanted = ui
    if _HAND_LABEL_SWAPPED:
        wanted = "left" if ui == "right" else "right"
    handed = list(getattr(hand_results, "multi_handedness", None) or [])
    picked = []
    for i, lm in enumerate(lms):
        if i >= len(handed):
            continue
        try:
            label = handed[i].classification[0].label.lower()
        except Exception:
            continue
        if label == wanted:
            picked.append(lm)
    return picked


def _filter_connections_by_side(conns, side: str):
    """Keep only connections where both points belong to the requested side.
    "both" (or an unrecognized value) returns everything unchanged. If
    filtering would remove every connection (e.g. a torso-crossing pair with
    no same-side match), fall back to the unfiltered list rather than
    drawing nothing."""
    s = (side or "both").lower()
    if s not in ("left", "right"):
        return conns
    prefix = "left_" if s == "left" else "right_"
    filtered = [(a, b) for a, b in conns if a.startswith(prefix) and b.startswith(prefix)]
    return filtered if filtered else conns


def _get_active_connections(exercise_type: str, side: str = "both"):
    """Return the small set of (point_a, point_b) name-pairs to draw for the
    currently selected exercise, instead of the full body skeleton. `side`
    further restricts this to just the left or right limb when the patient
    is only exercising one side."""
    cfg = metrics.exercise_config(exercise_type)
    if cfg is not None and cfg.get("tracker") == "pose":
        return _filter_connections_by_side(_config_connections(cfg), side)
    ex = (exercise_type or "").lower()

    if "elbow" in ex:
        conns = [(_LS, _LE), (_LE, _LW), (_RS, _RE), (_RE, _RW)]
    elif "hand" in ex:
        conns = [(_LE, _LW), (_RE, _RW)]
    elif "ankle" in ex:
        conns = [(_LK, _LA), (_RK, _RA)]
    elif "knee" in ex or "squat" in ex or "leg" in ex:
        conns = [(_LH, _LK), (_LK, _LA), (_RH, _RK), (_RK, _RA)]
    elif "hip" in ex:
        conns = [(_LS, _LH), (_RS, _RH), (_LH, _LK), (_RH, _RK)]
    elif "shoulder" in ex or "arm" in ex:
        conns = [(_LS, _LE), (_RS, _RE), (_LS, _LH), (_RS, _RH)]
    elif "balance" in ex:
        conns = [
            (_LS, _RS), (_LS, _LH), (_RS, _RH), (_LH, _RH),
            (_LS, _LE), (_LE, _LW), (_RS, _RE), (_RE, _RW),
            (_LH, _LK), (_LK, _LA), (_RH, _RK), (_RK, _RA),
        ]
    else:
        # Fallback: arms + legs, no torso clutter
        conns = [(_LS, _LE), (_LE, _LW), (_RS, _RE), (_RE, _RW),
                 (_LH, _LK), (_LK, _LA), (_RH, _RK), (_RK, _RA)]

    return _filter_connections_by_side(conns, side)


# The fixed live angles (computed above in process_frame, MediaPipe naming): joint id ->
# patient-side points. A config joint with these exact points reuses that value.
_FIXED_JOINTS = {
    "elbow": ("shoulder", "elbow", "wrist"), "knee": ("hip", "knee", "ankle"),
    "hip": ("shoulder", "hip", "knee"), "shoulder": ("hip", "shoulder", "elbow"),
    "ankle": ("knee", "ankle", "foot_index"),
}


def _config_extra_angles(landmarks, frame_shape, exercise_type: str) -> Dict[str, float]:
    """Angles of config joints that the fixed live set does not cover, keyed like the fixed
    ones: "l_<id>" = patient's RIGHT (MediaPipe-left), "r_<id>" = patient's LEFT, "<id>" for
    a centre joint. Same geometry code as the offline analysis (core.pose.angles)."""
    cfg = metrics.exercise_config(exercise_type)
    if cfg is None or cfg.get("tracker") != "pose":
        return {}
    extra = []
    for j in cfg.get("joints", []):
        fixed = _FIXED_JOINTS.get(j["id"])
        same = fixed is not None and "center" not in j["points"] and all(
            tuple(p.split("_", 1)[1] for p in pl) == fixed for pl in j["points"].values())
        if not same:
            extra.append(j)
    if not extra:
        return {}
    from core.pose.angles import config_joint_angles
    from core.pose.derived import build_skeleton
    from core.pose.intake import from_landmarks, to_metric_xy
    h, w = frame_shape[0], frame_shape[1]
    skel = build_skeleton(to_metric_xy(to_patient_sides(from_landmarks(landmarks), True), w, h))
    vals = config_joint_angles(skel, dict(cfg, joints=extra), "both", min_visibility=_VISIBILITY_THRESHOLD)
    out: Dict[str, float] = {}
    for key, v in vals.items():
        v = float(v)
        if v != v:
            continue
        if key.startswith("left_"):
            out["r_" + key[5:]] = round(v, 1)
        elif key.startswith("right_"):
            out["l_" + key[6:]] = round(v, 1)
        else:
            out[key] = round(v, 1)
    return out


def _relevant_landmarks_visible(landmarks, exercise_type: str, side: str = "both") -> bool:
    active_conns = _get_active_connections(exercise_type, side)
    active_points = set()
    for a, b in active_conns:
        active_points.add(a)
        active_points.add(b)
    if not active_points:
        return True

    visible_count = 0
    for name in active_points:
        idx = KEY_LANDMARKS.get(name)
        if idx is not None and idx < len(landmarks) and landmarks[idx].visibility > _VISIBILITY_THRESHOLD:
            visible_count += 1

    required = max(1, (len(active_points) + 1) // 2)  # majority, rounded up
    return visible_count >= required


def _draw_filtered_skeleton(frame, landmarks, exercise_type: str, side: str = "both"):
    """Draw only the joints/lines relevant to the active exercise (and, when
    a single side is selected, only that limb), at a smaller, cleaner size
    than the MediaPipe default style."""
    h, w = frame.shape[:2]

    def _pt(name):
        idx = KEY_LANDMARKS.get(name)
        if idx is None or idx >= len(landmarks):
            return None
        lmk = landmarks[idx]
        if lmk.visibility < _VISIBILITY_THRESHOLD:
            return None
        return (int(lmk.x * w), int(lmk.y * h))

    active_conns = _get_active_connections(exercise_type, side)
    active_points = set()
    for a, b in active_conns:
        active_points.add(a)
        active_points.add(b)

    # Lines first (so dots sit on top), thin + clean
    for a, b in active_conns:
        pa, pb = _pt(a), _pt(b)
        if pa and pb:
            cv2.line(frame, pa, pb, (255, 160, 0), 1, cv2.LINE_AA)

    # Small joint dots
    for name in active_points:
        p = _pt(name)
        if p:
            cv2.circle(frame, p, 3, (0, 230, 120), -1, cv2.LINE_AA)
            cv2.circle(frame, p, 3, (255, 255, 255), 1, cv2.LINE_AA)


def _r(v):
    return round(float(v), 3)


def _items_pose_full(items, landmarks):
    pts = {}
    for i, lmk in enumerate(landmarks):
        if lmk.visibility >= _VISIBILITY_THRESHOLD:
            pts[i] = (_r(lmk.x), _r(lmk.y))
    for a, b in (POSE_CONNECTIONS or ()):
        if a in pts and b in pts:
            items["l"].append([pts[a][0], pts[a][1], pts[b][0], pts[b][1]])
    items["d"].extend([list(p) for p in pts.values()])


def _items_pose_filtered(items, landmarks, exercise_type, side):
    def _pt(name):
        idx = KEY_LANDMARKS.get(name)
        if idx is None or idx >= len(landmarks):
            return None
        lmk = landmarks[idx]
        if lmk.visibility < _VISIBILITY_THRESHOLD:
            return None
        return (_r(lmk.x), _r(lmk.y))

    conns = _get_active_connections(exercise_type, side)
    names = set()
    for a, b in conns:
        names.add(a)
        names.add(b)
        pa, pb = _pt(a), _pt(b)
        if pa and pb:
            items["l"].append([pa[0], pa[1], pb[0], pb[1]])
    for n in names:
        p = _pt(n)
        if p:
            items["d"].append(list(p))


def _stabilize(ctx, landmarks, world, frame_shape):
    """Stage 3 display stabiliser for one frame: (pose (33, 4) in metric frame units,
    MediaPipe order, state (33,), aspect). Reps / angles do NOT use this."""
    h, w = frame_shape[0], frame_shape[1]
    aspect = (w / h) if h else 1.0
    pose = np.array([[l.x * aspect, l.y, l.z * aspect, l.visibility] for l in landmarks], dtype=float)
    wl = None
    if world is not None:
        wl = np.array([[p.x, p.y, p.z, p.visibility] for p in world.landmark], dtype=float)
    out, state = ctx.stabilizer.update(time.time(), pose, wl)
    return out, state, aspect


def _items_pose_points(items, ctx, landmarks, world, frame_shape):
    """All 33 landmarks for the browser's stick-figure renderer (static/stickfigure.js) as
    [x, y, visibility, state] (frame-mirrored, MediaPipe order), after the Stage 3 display
    stabiliser: state 1 = visible, 2 = held (briefly hidden, last good position),
    0 = hidden (don't draw). Coordinates only, no image."""
    out, state, aspect = _stabilize(ctx, landmarks, world, frame_shape)
    items["p"] = _stabilized_rows(out, state, aspect)


def _draw_stick_figure(frame, ctx, landmarks, world):
    """Server-drawn feed (/video_feed, non-overlay socket): the same stick figure as the
    browser (core/render/stickfigure.py), patient sides, Stage 3 states."""
    out, state, aspect = _stabilize(ctx, landmarks, world, frame.shape)
    norm = out.copy()
    norm[:, 0] /= aspect
    norm[:, 2] /= aspect
    draw_stick_figure(frame, to_patient_sides(norm), to_patient_sides(state[:, None])[:, 0])


def _stabilized_rows(out, state, aspect):
    """[x, y, visibility, state] rows; non-finite values become 0 (JSON has no NaN) and
    such points are always marked hidden."""
    rows = []
    for i in range(len(out)):
        x, y, v = out[i, 0], out[i, 1], out[i, 3]
        ok = np.isfinite(x) and np.isfinite(y)
        rows.append([_r(x / aspect) if ok else 0.0, _r(y) if ok else 0.0,
                     round(float(v), 2) if np.isfinite(v) else 0.0, int(state[i]) if ok else 0])
    return rows


def _items_hands_sided(items, hand_results, selected):
    """Hands for the browser's stick-figure renderer with the patient's side, so they follow
    the same colour rule as the body (left pink, right blue): [{"side", "pts": 21 x [x, y]}]."""
    by_label = _hands_by_label(hand_results, selected)
    out = [{"side": side, "pts": [[_r(p.x), _r(p.y)] for p in lms]} for side, lms in by_label.items()]
    if not out:                       # handedness missing: still send the hands, side unknown
        out = [{"side": None, "pts": [[_r(p.x), _r(p.y)] for p in hl.landmark]} for hl in selected]
    items["h"] = out


def _items_hands(items, hand_landmarks_list):
    for hl in hand_landmarks_list:
        lm = hl.landmark
        for a, b in (_HAND_CONNECTIONS or ()):
            items["l"].append([_r(lm[a].x), _r(lm[a].y), _r(lm[b].x), _r(lm[b].y)])
        for pt in lm:
            items["d"].append([_r(pt.x), _r(pt.y)])


def _finish(frame, overlay, items):
    if overlay:
        return items
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        print("MJPEG: JPEG encode failed, skipping this frame")
        return None
    return buf.tobytes()


_MAX_CAMERA_PROBE_INDEX = 4  # auto-detect probes indices 0..4


def _open_capture(index: int):
    """Open a single VideoCapture handle for `index` using the right backend
    for this OS. Windows: CAP_DSHOW is far more reliable than the default
    (MSMF) backend for OpenCV running inside a FastAPI/uvicorn worker
    thread — MSMF can silently hang or fail to open in this context even
    though it works fine in a plain standalone script."""
    if sys.platform == "win32":
        return cv2.VideoCapture(index, cv2.CAP_DSHOW), "CAP_DSHOW"
    return cv2.VideoCapture(index), "default"


def _detect_camera_index() -> int:
    """Pick which camera device to open. An explicit CAMERA_INDEX env var
    always wins (manual override). Otherwise, auto-detect: probe indices
    from highest to lowest and use the first one that actually opens AND
    delivers a real frame. A plugged-in USB webcam almost always enumerates
    AFTER the built-in laptop camera (which sits at index 0), so probing
    high-to-low picks the USB webcam automatically whenever one is
    connected, and falls back to the laptop cam (index 0) when it's the
    only camera available — no CAMERA_INDEX env var needed for the common
    case."""
    env_val = os.getenv("CAMERA_INDEX")
    if env_val is not None:
        try:
            return int(env_val)
        except ValueError:
            print(f"MJPEG: CAMERA_INDEX env var ('{env_val}') is not a valid integer, auto-detecting instead")

    for idx in range(_MAX_CAMERA_PROBE_INDEX, -1, -1):
        probe, _ = _open_capture(idx)
        ok = probe.isOpened()
        if ok:
            ok, _frame = probe.read()  # confirm it actually delivers frames, not just "opened"
        probe.release()
        if ok:
            if idx > 0:
                print(f"MJPEG: auto-detected external camera at index={idx} "
                      f"(preferred over the laptop cam at index 0)")
            return idx

    return 0  # nothing responded to any probe — fall back to the default index


def _mjpeg_open_camera() -> bool:
    """Open the MJPEG-pipeline camera device. Returns False (with logging) on failure."""
    global _mjpeg_cap

    with _mjpeg_lock:
        if _mjpeg_cap is not None and _mjpeg_cap.isOpened():
            return True

        camera_index = _detect_camera_index()
        cap, backend_name = _open_capture(camera_index)

        # 320x240 made several webcams (built-in laptop cams especially)
        # fall back to a center-cropped sensor region instead of a real
        # downscale, which looks like the feed is "zoomed in" close and
        # can't frame a patient standing back a few meters. Requesting a
        # standard 1280x720 gets the driver's normal full-FOV mode on both
        # laptop cams and external webcams, so a patient up to ~3m away
        # stays fully in frame for MediaPipe to track accurately.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        try:
            # Ask the driver to keep only 1 frame buffered (not all backends
            # honor this, but it helps on the ones that do — combined with
            # the reader-thread pattern below, it's belt-and-suspenders
            # against the buffered-delay problem).
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        if not cap.isOpened():
            print(f"MJPEG: could not open camera at index={camera_index} with backend={backend_name} "
                  f"(cv2.VideoCapture({camera_index}).isOpened() == False — no webcam device at that "
                  f"index, already in use by another process, or blocked by OS permissions. Try a "
                  f"different CAMERA_INDEX value — 0, 1, 2... — if you have more than one camera)")
            cap.release()
            _mjpeg_cap = None
            return False

        # Confirm we can actually read a frame, not just that the handle opened
        ok, _test_frame = cap.read()
        if not ok:
            print(f"MJPEG: camera opened (index={camera_index}, backend={backend_name}) but first read() failed")
            cap.release()
            _mjpeg_cap = None
            return False

        _mjpeg_cap = cap
        print(f"MJPEG: camera opened (index={camera_index}, backend={backend_name}, 1280x720 @30fps requested)")

        # Start the background reader thread that keeps _mjpeg_latest_frame
        # fresh — see the comment on the globals above for why this exists.
        global _mjpeg_reader_thread, _mjpeg_reader_running, _mjpeg_latest_frame, _mjpeg_frame_id
        _mjpeg_latest_frame = None
        _mjpeg_frame_id = 0
        _mjpeg_reader_running = True
        _mjpeg_reader_thread = threading.Thread(target=_mjpeg_reader_loop, daemon=True)
        _mjpeg_reader_thread.start()

        return True


def _mjpeg_reader_loop():
    global _mjpeg_latest_frame, _mjpeg_frame_id
    consecutive_failures = 0
    while _mjpeg_reader_running:
        with _mjpeg_lock:
            cap = _mjpeg_cap
        if cap is None:
            break
        ok, frame = cap.read()
        if not ok or frame is None:
            consecutive_failures += 1
            if consecutive_failures >= 10:
                print("MJPEG reader: camera stopped returning frames, stopping reader thread")
                break
            time.sleep(0.01)
            continue
        consecutive_failures = 0
        with _mjpeg_frame_lock:
            _mjpeg_latest_frame = frame
            _mjpeg_frame_id += 1


def _mjpeg_release_camera(ctx: Optional[UserContext] = None):
    """Release the server-attached camera device (local/in-clinic mode only)
    and reset that user's live pose flags."""
    global _mjpeg_cap, _mjpeg_active, _mjpeg_reader_running, _mjpeg_latest_frame
    _mjpeg_reader_running = False   # signal reader thread to stop
    with _mjpeg_lock:
        _mjpeg_active = False
        if _mjpeg_cap is not None:
            _mjpeg_cap.release()
            print("MJPEG: camera released")
        _mjpeg_cap = None
    _mjpeg_latest_frame = None
    if ctx is not None:
        ctx.reset_pose_data()


def _focus_key(ctx: UserContext):
    g = ctx.game
    if g.get_mode() == "game":
        return ("game", g.get_active_game_id())
    return ("exercise", ctx.metrics.get_exercise_state()[0])


def _focus_filter(ctx: UserContext, results, frame_shape, reset_tracker=None):
    key = _focus_key(ctx)
    if ctx.focus_key != key:
        ctx.focus_key = key
        ctx.focus.relock()

    landmarks = results.pose_landmarks.landmark if results and results.pose_landmarks else None
    decision = ctx.focus.update(landmarks, frame_shape, time.time())
    if decision.reset_tracker:
        (reset_tracker or ctx.reset_pose_tracker)()
    ctx.pose_data["focus"] = decision.state
    return results if decision.accept else None


class _ImageInput:
    """A camera frame: MediaPipe runs here, on the server, on the mirrored frame."""
    browser = False

    def __init__(self, ctx: UserContext, frame):
        self.ctx = ctx
        self.frame = cv2.flip(frame, 1)  # mirror, like the reference app
        self.shape = self.frame.shape
        self._rgb = None

    def _rgb_frame(self):
        if self._rgb is None:
            self._rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
            self._rgb.flags.writeable = False
        return self._rgb

    def pose(self):
        try:
            model = self.ctx.pose
            return model.process(self._rgb_frame()) if model is not None else None
        except Exception as e:
            print(f"MJPEG: MediaPipe processing failed: {e}")
            return None

    def hands(self):
        try:
            model = self.ctx.hands
            return model.process(self._rgb_frame()) if model is not None else None
        except Exception as e:
            print(f"MJPEG: MediaPipe Hands processing failed: {e}")
            return None

    def reset_tracker(self):
        self.ctx.reset_pose_tracker()


class _KeypointInput:
    """Pose keypoints the clinic PC's browser already detected (services/browser_keypoints.py).
    No image reaches the server, so there is nothing to run or draw on here."""
    browser = True
    frame = None

    def __init__(self, ctx: UserContext, kp):
        self.ctx = ctx
        self.shape = kp.shape
        self._results = kp.results
        self._hands = kp.hands

    def pose(self):
        return self._results

    def hands(self):
        return self._hands   # None when the browser sent a body frame

    def reset_tracker(self):
        # The tracker lives in the browser: ask it to drop the person it is following.
        self.ctx.browser_tracker_reset = True


def process_frame(ctx: UserContext, frame, overlay: bool = False):
    """Run the full pose / game pipeline on ONE BGR frame (as delivered by a
    camera) and return the annotated JPEG bytes, or None if the frame could
    not be encoded. Shared by the server-camera MJPEG generator (gen_frames)
    and the browser-camera WebSocket (/ws/camera). `ctx` is the calling user's
    own state (metrics, game engine, pose data, MediaPipe trackers), so several
    doctors can stream at once without seeing each other's data. Frames of the
    SAME user are processed one at a time (their trackers are stateful)."""
    with ctx.process_lock:
        ctx.touch()
        return _process_locked(ctx, _ImageInput(ctx, frame), overlay)


def process_keypoints(ctx: UserContext, kp):
    """Same pipeline for a frame whose pose the browser detected itself (only keypoints
    were uploaded). Always answers with overlay items (skeleton points, no image)."""
    with ctx.process_lock:
        ctx.touch()
        return _process_locked(ctx, _KeypointInput(ctx, kp), True)


def _process_locked(ctx: UserContext, src, overlay: bool = False):
    items = {"l": [], "d": []}
    m = ctx.metrics
    g = ctx.game
    frame = src.frame
    frame_shape = src.shape
    set_frame_size(frame_shape[1], frame_shape[0])
    if ctx.recorder.active:
        ctx.recorder.note_pose_source("browser" if src.browser else "server")

    # ── Game mode: session page is on the "Game" section, not
    # "Exercise" — skip the exercise-specific rep/ROM/stability path
    # entirely and hand the frame to the currently selected game's
    # engine instead (services/game_state.py -> game/registry.py).
    if g.get_mode() == "game":
        game_results = _focus_filter(ctx, src.pose(), frame_shape, src.reset_tracker)
        game_person_found = bool(game_results and game_results.pose_landmarks)
        now = time.time()

        if game_person_found and mp_drawing is not None:
            if overlay:
                _items_pose_full(items, game_results.pose_landmarks.landmark)
                _items_pose_points(items, ctx, game_results.pose_landmarks.landmark,
                                   game_results.pose_world_landmarks, frame_shape)
            else:
                _draw_stick_figure(frame, ctx, game_results.pose_landmarks.landmark,
                                   game_results.pose_world_landmarks)
            g.process_frame(
                game_results.pose_landmarks.landmark,
                game_results.pose_world_landmarks,
                now,
                frame_shape,
            )
        else:
            g.process_frame(None, None, now, frame_shape)

        ctx.pose_data["detected"] = game_person_found
        ctx.pose_data["ts"] = datetime.datetime.now().isoformat()

        if ctx.recorder.active:
            ctx.game_tap.poll(g.get_engine(), ctx.recorder, now, g.get_active_game_id())
        _record_frame(
            ctx, now,
            pose=game_results.pose_landmarks.landmark if game_person_found else None,
            world=(game_results.pose_world_landmarks.landmark
                   if game_person_found and game_results.pose_world_landmarks else None),
            detected=game_person_found, shape=frame_shape,
        )
        return _finish(frame, overlay, items)

    active_exercise, target_rom, side = m.get_exercise_state()
    hand_mode = _is_hand_exercise(active_exercise)
    if hand_mode:
        ctx.pose_data["focus"] = "off"

    angles: Dict[str, float] = {}
    primary_angle: Optional[float] = None
    reps = m.get_rep_count()
    stability  = m.get_stability()
    smoothness = m.get_smoothness()
    balance    = m.get_balance()
    fatigue    = m.get_current_fatigue()

    if hand_mode:
        # ── Hand Grip / Finger Flexion path: MediaPipe Hands ──────
        hand_results = src.hands()

        # Only the hand(s) matching the Left/Right/Both selector are
        # drawn and measured - the other hand is ignored completely.
        selected_hands = _select_hands(hand_results, side) if hand_results else []
        hand_found = bool(selected_hands)
        detected = hand_found

        if hand_found:
            if overlay:
                _items_hands(items, selected_hands)
                _items_hands_sided(items, hand_results, selected_hands)
            else:
                draw_hands(frame, [(sd, [(p.x, p.y) for p in lms])
                                   for sd, lms in _hands_by_label(hand_results, selected_hands).items()]
                           or [(None, [(p.x, p.y) for p in hl.landmark]) for hl in selected_hands])
            # Single-hand exercise: first selected hand drives angles/reps.
            lm0 = selected_hands[0].landmark
            angles = metrics.compute_finger_curl_angles(lm0)
            # Stability for a hands-only frame = wrist steadiness (there
            # are no hips/shoulders in this frame, it used to stay at 100).
            stability = m.update_stability_point(lm0[0].x, lm0[0].y)

            primary_angle = metrics.compute_primary_angle(angles, active_exercise, side)
            reps       = m.update_rep_count(primary_angle, target_rom)
            m.update_joint_angles(angles, active_exercise, side)
            _rep_debug(ctx, active_exercise, side, target_rom, primary_angle)
            # Balance is body-pose-derived (shoulder sway) and does not
            # apply to a hands-only frame, so it stays at its neutral
            # value; smoothness comes from finger-angle jerk.
            smoothness = m.update_smoothness(primary_angle)
            fatigue    = m.maybe_record_rep_quality(reps, primary_angle, target_rom)

        ctx.pose_data["detected"]      = detected
        ctx.pose_data["angles"]        = angles
        ctx.pose_data["ts"]            = datetime.datetime.now().isoformat()
        ctx.pose_data["reps"]          = reps
        ctx.pose_data["stability"]     = stability
        ctx.pose_data["smoothness"]    = smoothness
        ctx.pose_data["balance"]       = balance
        ctx.pose_data["fatigue"]       = fatigue
        ctx.pose_data["primary_angle"] = primary_angle
        ctx.pose_data.update(m.get_rep_scoring())   # rep_scores / rep_live / rep_incomplete

        _record_frame(
            ctx, time.time(),
            hands=_hands_by_label(hand_results, selected_hands) if hand_found else None,
            detected=detected, angle=primary_angle, reps=reps, shape=frame_shape,
        )
        return _finish(frame, overlay, items)

    # ── Regular body-pose path (all other exercise types) ─────────
    results = _focus_filter(ctx, src.pose(), frame_shape, src.reset_tracker)
    person_found = bool(results and results.pose_landmarks)

    # "detected" now means "the joints THIS exercise needs are
    # visible" rather than "MediaPipe found some person somewhere
    # in frame" — so an Elbow exercise no longer needs the
    # patient's legs in shot to register as connected.
    detected = person_found and _relevant_landmarks_visible(
        results.pose_landmarks.landmark, active_exercise, side
    )

    if ctx.baseline.active:            # Stage 5: therapist is recording a baseline (raw landmarks)
        ctx.baseline.add(
            time.time(),
            results.pose_landmarks.landmark if person_found else None,
            results.pose_world_landmarks.landmark if person_found and results.pose_world_landmarks else None,
            frame_shape,
        )

    if not person_found and overlay:
        # nobody this frame: let the display stabiliser hold the last good joints briefly
        out, state = ctx.stabilizer.lost(time.time())
        if (state == 2).any():
            h, w = frame_shape[0], frame_shape[1]
            items["p"] = _stabilized_rows(out, state, (w / h) if h else 1.0)

    if person_found and mp_drawing is not None:
        # Skeleton is still drawn whenever MediaPipe found a person
        # at all, even if the exercise-relevant joints aren't all
        # visible yet — the doctor can see the patient adjusting
        # into frame instead of a blank video.
        if overlay:
            _items_pose_filtered(items, results.pose_landmarks.landmark, active_exercise, side)
            _items_pose_points(items, ctx, results.pose_landmarks.landmark,
                               results.pose_world_landmarks, frame_shape)
        else:
            _draw_stick_figure(frame, ctx, results.pose_landmarks.landmark, results.pose_world_landmarks)

        lm = results.pose_landmarks.landmark
        try:
            if len(lm) > 16:
                angles["l_elbow"] = round(get_angle_2d(lm[11], lm[13], lm[15]), 1)
                angles["r_elbow"] = round(get_angle_2d(lm[12], lm[14], lm[16]), 1)
            if len(lm) > 28:
                angles["l_knee"] = round(get_angle_2d(lm[23], lm[25], lm[27]), 1)
                angles["r_knee"] = round(get_angle_2d(lm[24], lm[26], lm[28]), 1)
            if len(lm) > 26:
                angles["l_hip"] = round(get_angle_2d(lm[11], lm[23], lm[25]), 1)
                angles["r_hip"] = round(get_angle_2d(lm[12], lm[24], lm[26]), 1)
            if len(lm) > 14:
                # Shoulder flexion/abduction: hip → shoulder → elbow,
                # measures how far the arm is raised relative to the torso.
                angles["l_shoulder"] = round(get_angle_2d(lm[23], lm[11], lm[13]), 1)
                angles["r_shoulder"] = round(get_angle_2d(lm[24], lm[12], lm[14]), 1)
            if len(lm) > 32:
                # knee - ankle - foot_index (landmarks 31/32 are the only
                # foot points MediaPipe Pose provides)
                angles["l_ankle"] = round(get_angle_2d(lm[25], lm[27], lm[31]), 1)
                angles["r_ankle"] = round(get_angle_2d(lm[26], lm[28], lm[32]), 1)
        except Exception as e:
            print(f"MJPEG: angle calculation failed: {e}")

        # Stage 9: joints a config declares beyond the fixed set above (e.g. a trunk-lean
        # "trunk" joint), computed from the config's own points.
        try:
            angles.update(_config_extra_angles(lm, frame_shape, active_exercise))
        except Exception as e:
            print(f"MJPEG: config angle calculation failed: {e}")

        # Real rep counting + stability + smoothness + balance
        # (no randomness, no duplicated/copied metrics)
        primary_angle = metrics.compute_primary_angle(angles, active_exercise, side)
        reps       = m.update_rep_count(primary_angle, target_rom)
        m.update_joint_angles(angles, active_exercise, side)
        _rep_debug(ctx, active_exercise, side, target_rom, primary_angle)
        stability  = m.update_stability(lm)
        smoothness = m.update_smoothness(primary_angle)
        balance    = m.update_balance(lm)

        # Real fatigue — record rep quality the instant a new rep
        # is detected, then fatigue score reflects the actual
        # early-vs-recent quality trend for this session
        fatigue = m.maybe_record_rep_quality(reps, primary_angle, target_rom)

    # Stage 7: live cues from the exercise config (posture etc.), evaluated on this frame
    try:
        rom_pct = (primary_angle / target_rom * 100.0) if (primary_angle is not None and target_rom) else None
        ctx.live_cues.update(
            time.time(),
            results.pose_landmarks.landmark if person_found else None,
            frame_shape, active_exercise, {"left": "right", "right": "left"}.get(side, "both"),   # mirrored -> patient side
            {"rom_pct": rom_pct if person_found else None,
             "stability": stability if person_found else None,
             "smoothness": smoothness if person_found else None,
             "balance": balance if person_found else None},
        )
    except Exception as e:                       # a cue problem must never stop the session
        print(f"MJPEG: live cues failed: {e}")
    ctx.pose_data["live_cues"] = ctx.live_cues.snapshot()

    ctx.pose_data["detected"]      = detected
    ctx.pose_data["angles"]        = angles
    ctx.pose_data["ts"]            = datetime.datetime.now().isoformat()
    ctx.pose_data["reps"]          = reps
    ctx.pose_data["stability"]     = stability
    ctx.pose_data["smoothness"]    = smoothness
    ctx.pose_data["balance"]       = balance
    ctx.pose_data["fatigue"]       = fatigue
    ctx.pose_data["primary_angle"] = primary_angle
    ctx.pose_data.update(m.get_rep_scoring())   # rep_scores / rep_live / rep_incomplete

    _record_frame(
        ctx, time.time(),
        pose=results.pose_landmarks.landmark if person_found else None,
        world=(results.pose_world_landmarks.landmark
               if person_found and results.pose_world_landmarks else None),
        detected=detected, angle=primary_angle, reps=reps, shape=frame_shape,
    )
    return _finish(frame, overlay, items)



def gen_frames(ctx: UserContext):
    """Server-attached camera mode (local/in-clinic): frames come from a camera
    plugged into THIS machine. Not used by the deployed browser-camera flow."""
    global _mjpeg_active

    if not _mjpeg_open_camera():
        # Yield one explanatory frame instead of just hanging/breaking silently
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        msg_line1, msg_line2 = "Camera unavailable", "Check device / permissions"
        cv2.putText(blank, msg_line1, (15, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(blank, msg_line2, (15, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", blank)
        if ok:
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        return

    _mjpeg_active = True
    print("MJPEG: stream starting")

    try:
        last_frame_id = -1
        while _mjpeg_active:
            with _mjpeg_lock:
                cap = _mjpeg_cap
            if cap is None:
                print("MJPEG: camera handle gone, stopping generator")
                break

            # Pull whatever's freshest from the reader thread instead of
            # calling cap.read() here directly — this is what prevents the
            # processing loop (MediaPipe is the slow part) from falling
            # behind and showing an increasingly stale/delayed frame.
            with _mjpeg_frame_lock:
                frame = _mjpeg_latest_frame
                frame_id = _mjpeg_frame_id

            if frame is None:
                time.sleep(0.01)   # camera just opened, reader hasn't produced a frame yet
                continue
            if frame_id == last_frame_id:
                time.sleep(0.005)  # no new frame since last loop — avoid reprocessing/duplicating it
                continue
            last_frame_id = frame_id
            frame = frame.copy()  # reader thread may overwrite the shared slot while we work on this one

            jpg = process_frame(ctx, frame)
            if jpg is None:
                continue
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg + b'\r\n')

    except GeneratorExit:
        # Client closed the <img> / navigated away
        print("MJPEG: client disconnected, closing generator")
    except Exception as e:
        print(f"MJPEG: generator crashed unexpectedly: {e}")
    finally:
        _mjpeg_release_camera(ctx)
        print("MJPEG: stream ended, camera released")


def is_active() -> bool:
    """True if a server-attached camera is streaming OR any user has a
    browser-camera socket open -- used by /api/health."""
    if user_context.any_camera_active():
        return True
    with _mjpeg_lock:
        return _mjpeg_active and _mjpeg_cap is not None and _mjpeg_cap.isOpened()


def stop_camera(ctx: Optional[UserContext] = None):
    """Release the server-attached camera device (no-op in browser-camera mode)
    and clear this user's live pose flags. Called on Stop / page unload."""
    _mjpeg_release_camera(ctx)