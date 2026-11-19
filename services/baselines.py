"""Therapist baselines: live capture, save, load (files under baselines/<exercise_id>/).

    baselines/<exercise_id>/baseline.npz    arrays from core.analysis.baseline.build_baseline
    baselines/<exercise_id>/baseline.json   summary + who recorded it and when
    baselines/<exercise_id>/history/        earlier baselines (re-recording never deletes)

The exercise config's baseline.file wins when it is set; otherwise baselines/<id>/baseline.npz
is used when it exists, so recording a baseline needs no config edit.
Only coordinates and joint angles are stored, never video or images. A capture records the
person in front of the camera (the therapist) and is separate from patient recordings.
"""
import datetime
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.analysis.baseline import BaselineError, build_baseline, supports_baseline

ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = ROOT / "baselines"
MAX_CAPTURE_FRAMES = 6000          # ~3-5 minutes at the live frame rate
_LOCK = threading.Lock()           # one writer at a time for the files


def default_path(exercise_id: str, root: Optional[Path] = None) -> Path:
    root = root or BASELINE_DIR
    return root / exercise_id / "baseline.npz"


def baseline_path(cfg: Dict[str, Any], root: Optional[Path] = None) -> Optional[Path]:
    """The baseline file for an exercise config, or None."""
    root = root or BASELINE_DIR
    rel = (cfg.get("baseline") or {}).get("file")
    if rel:                                  # validator guarantees "baselines/<id>/<name>.npz|json"
        p = root / Path(rel).relative_to("baselines")
        return p if p.is_file() else None
    p = default_path(cfg["id"], root)
    return p if p.is_file() else None


def load_baseline(cfg: Dict[str, Any], root: Optional[Path] = None) -> Optional[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]:
    root = root or BASELINE_DIR
    path = baseline_path(cfg, root)
    if path is None:
        return None
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


def read_meta(cfg: Dict[str, Any], root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    root = root or BASELINE_DIR
    path = baseline_path(cfg, root)
    if path is None:
        return None
    meta_path = path.with_suffix(".json")
    return json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}


def save_baseline(cfg: Dict[str, Any], built: Dict[str, Any], recorded_by: Optional[str],
                  root: Optional[Path] = None, now: Optional[datetime.datetime] = None) -> Path:
    """Write the baseline (atomic), moving any existing one into history/ first."""
    root = root or BASELINE_DIR
    now = now or datetime.datetime.now(datetime.timezone.utc)
    folder = root / cfg["id"]
    target = folder / "baseline.npz"
    meta = dict(built["summary"])
    meta.update({"recorded_at": now.isoformat(timespec="seconds"), "recorded_by": recorded_by})
    with _LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            hist = folder / "history"
            hist.mkdir(exist_ok=True)
            old_meta = target.with_suffix(".json")
            stamp = now.strftime("%Y%m%dT%H%M%S")
            shutil.move(str(target), str(hist / f"baseline-{stamp}.npz"))
            if old_meta.is_file():
                shutil.move(str(old_meta), str(hist / f"baseline-{stamp}.json"))
        tmp = folder / "baseline.npz.tmp"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **built["arrays"])
        os.replace(tmp, target)
        tmp_meta = folder / "baseline.json.tmp"
        tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp_meta, target.with_suffix(".json"))
    return target


_TEMPLATES: Dict[str, Tuple[float, Optional[Dict[str, Any]]]] = {}


def template_for(cfg: Dict[str, Any], root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Stage 6 scoring template from the exercise's baseline: {"curve": average rep shape
    (core.analysis.dtw), "peak": degrees, "tol_deg": tolerance in degrees, "recorded_at"},
    or None without a baseline. Cached; re-read when the baseline file changes."""
    from core.analysis.dtw import build_template
    root = root or BASELINE_DIR
    path = baseline_path(cfg, root)
    if path is None:
        return None
    key = f"{root}:{cfg['id']}"
    mtime = path.stat().st_mtime
    cached = _TEMPLATES.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    loaded = load_baseline(cfg, root)
    tpl = None
    if loaded is not None:
        meta, a = loaded
        curve = build_template(a["rom"], a["rep_start"], a["rep_end"])
        if curve is not None:
            peak = float(np.nanmax(curve))
            tol_pct = float((cfg.get("targets") or {}).get("tolerance_pct", 0.10))
            tpl = {"curve": curve, "peak": peak, "tol_deg": max(1.0, tol_pct * peak),
                   "recorded_at": meta.get("recorded_at")}
    _TEMPLATES[key] = (mtime, tpl)
    return tpl


def history(cfg: Dict[str, Any], root: Optional[Path] = None) -> List[str]:
    root = root or BASELINE_DIR
    hist = root / cfg["id"] / "history"
    return sorted(p.stem for p in hist.glob("baseline-*.npz")) if hist.is_dir() else []


def history_entries(cfg: Dict[str, Any], root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Earlier baselines, newest first: [{"id": "baseline-<stamp>", **saved summary}]."""
    root = root or BASELINE_DIR
    hist = root / cfg["id"] / "history"
    out = []
    for stem in reversed(history(cfg, root)):
        meta_path = hist / f"{stem}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        out.append(dict(meta, id=stem))
    return out


def restore_baseline(cfg: Dict[str, Any], history_id: str, root: Optional[Path] = None,
                     now: Optional[datetime.datetime] = None) -> Path:
    """Make an earlier baseline the current one. The current baseline moves into history/
    first, so nothing is deleted and the swap can be undone the same way."""
    root = root or BASELINE_DIR
    if not history_id.startswith("baseline-") or "/" in history_id or "\\" in history_id or ".." in history_id:
        raise ValueError("unknown baseline")
    folder = root / cfg["id"]
    hist = folder / "history"
    src = hist / f"{history_id}.npz"
    if not src.is_file():
        raise ValueError("unknown baseline")
    now = now or datetime.datetime.now(datetime.timezone.utc)
    target = folder / "baseline.npz"
    with _LOCK:
        if target.is_file():
            stamp = now.strftime("%Y%m%dT%H%M%S")
            dest = hist / f"baseline-{stamp}.npz"
            n = 1
            while dest.exists():                       # two swaps within one second
                dest = hist / f"baseline-{stamp}-{n}.npz"; n += 1
            shutil.move(str(target), str(dest))
            if target.with_suffix(".json").is_file():
                shutil.move(str(target.with_suffix(".json")), str(dest.with_suffix(".json")))
        shutil.move(str(src), str(target))
        if src.with_suffix(".json").is_file():
            shutil.move(str(src.with_suffix(".json")), str(target.with_suffix(".json")))
    return target


class BaselineCapture:
    """Per-user live capture. start() -> add() every frame -> stop() builds a preview
    (pending) -> save() or discard()."""

    def __init__(self):
        self._lock = threading.Lock()
        self.active = False
        self.cfg: Optional[Dict[str, Any]] = None
        self.side = "both"
        self._t: List[float] = []
        self._pose: List[np.ndarray] = []
        self._world: List[np.ndarray] = []
        self._frame: Optional[Tuple[int, int]] = None
        self.started_at: Optional[float] = None
        self.pending: Optional[Dict[str, Any]] = None

    def start(self, cfg: Dict[str, Any], side: str) -> None:
        if not supports_baseline(cfg):
            raise BaselineError("this exercise has no baseline (needs a pose exercise with reps)")
        if side not in ("left", "right", "both"):
            raise BaselineError("side must be left, right or both")
        with self._lock:
            self.active, self.cfg, self.side = True, cfg, side
            self._t, self._pose, self._world, self._frame = [], [], [], None
            self.started_at, self.pending = time.time(), None

    def add(self, ts: float, landmarks=None, world=None, frame_shape=None) -> None:
        """One live frame (raw MediaPipe landmarks; None when nobody was found)."""
        if not self.active:
            return
        with self._lock:
            if not self.active or len(self._t) >= MAX_CAPTURE_FRAMES:
                return
            nan = np.full((33, 4), np.nan, dtype=np.float32)
            pose = nan if landmarks is None else np.array(
                [(p.x, p.y, p.z, p.visibility) for p in landmarks], dtype=np.float32)
            wl = nan if world is None else np.array(
                [(p.x, p.y, p.z, p.visibility) for p in world], dtype=np.float32)
            self._t.append(float(ts))
            self._pose.append(pose)
            self._world.append(wl)
            if frame_shape is not None:
                self._frame = (int(frame_shape[1]), int(frame_shape[0]))

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {"active": self.active,
                    "exercise_id": self.cfg["id"] if self.cfg else None,
                    "side": self.side, "frames": len(self._t),
                    "seconds": round(time.time() - self.started_at, 1) if self.active and self.started_at else 0,
                    "pending": self.pending["summary"] if self.pending else None}

    def stop(self) -> Dict[str, Any]:
        """Stop and build the preview. Raises BaselineError when nothing usable was captured."""
        with self._lock:
            if not self.active:
                raise BaselineError("no baseline capture is running")
            self.active = False
            t, pose, world, frame, cfg, side = (np.array(self._t), np.array(self._pose), np.array(self._world),
                                                self._frame, self.cfg, self.side)
            self._t, self._pose, self._world = [], [], []
        if frame is None or len(t) < 10:
            raise BaselineError("not enough camera frames were captured; is the camera on?")
        has_world = np.isfinite(world[..., :3]).all(axis=(1, 2)).any()
        built = build_baseline(t, pose, cfg, side, frame[0], frame[1], world=world if has_world else None)
        with self._lock:
            self.pending = {"cfg": cfg, "built": built}
        return built["summary"]

    def take_pending(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            p, self.pending = self.pending, None
            return p

    def discard(self) -> None:
        with self._lock:
            self.active = False
            self._t, self._pose, self._world = [], [], []
            self.pending = None
