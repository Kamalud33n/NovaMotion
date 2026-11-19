"""Therapist baselines (Stage 5): record once per exercise, replay next to patients.

    GET  /api/baselines/{exercise_id}           status: exists, who/when, quality, capture state
    GET  /api/baselines/{exercise_id}/series    normalised skeleton + rom + reps for the replay
    POST /api/baselines/{exercise_id}/start     start capturing the person in front of the camera
    POST /api/baselines/{exercise_id}/stop      stop and get a preview (reps found, tracking, warnings)
    POST /api/baselines/{exercise_id}/save      keep the preview as the baseline (old one -> history/)
    POST /api/baselines/{exercise_id}/discard   throw the preview away
    GET  /api/baselines/{exercise_id}/history   earlier baselines (newest first)
    POST /api/baselines/{exercise_id}/restore   make an earlier baseline current (current -> history/)

Coordinates and joint angles only; no video or images are stored.
"""
import math
from typing import Any, Dict, Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from core.analysis.baseline import BaselineError, supports_baseline
from exercises.registry import get_registry
from services import baselines as store
from services.auth.deps import CurrentUser, require_clinical
from services.user_context import UserContext, get_context

router = APIRouter()
_MAX_ROWS = 800


def _ctx(user: CurrentUser = Depends(require_clinical)) -> UserContext:
    return get_context(user.id)


def _cfg(exercise_id: str) -> Dict[str, Any]:
    cfg = get_registry().get(exercise_id)
    if cfg is None:
        raise HTTPException(404, "Unknown exercise")
    if not supports_baseline(cfg):
        raise HTTPException(400, "This exercise has no baseline (games, balance and the hand model are not supported)")
    return cfg


def _user_name(user_id: Optional[str]) -> Optional[str]:
    if not user_id:
        return None
    try:
        from database import get_db
        from models import User
        with get_db() as db:
            u = db.query(User).filter(User.id == user_id).first()
            return u.full_name if u else None
    except Exception:
        return None


def _clean(v, digits=4):
    v = float(v)
    return None if math.isnan(v) or math.isinf(v) else round(v, digits)


@router.get("/api/baselines/{exercise_id}")
async def baseline_status(exercise_id: str, ctx: UserContext = Depends(_ctx)):
    cfg = _cfg(exercise_id)
    meta = await run_in_threadpool(store.read_meta, cfg)
    if meta is not None:
        meta = dict(meta, recorded_by_name=await run_in_threadpool(_user_name, meta.get("recorded_by")))
    cap = ctx.baseline.status()
    return JSONResponse({
        "exercise_id": exercise_id, "exists": meta is not None, "meta": meta,
        "history": len(store.history(cfg)),
        "capture": cap if cap["exercise_id"] == exercise_id else {"active": False, "pending": None},
    })


@router.get("/api/baselines/{exercise_id}/series")
async def baseline_series(exercise_id: str, step: Optional[int] = Query(None, ge=1)):
    cfg = _cfg(exercise_id)
    loaded = await run_in_threadpool(store.load_baseline, cfg)
    if loaded is None:
        raise HTTPException(404, "No baseline recorded for this exercise yet")
    meta, a = loaded
    n = len(a["t"])
    st = step or max(1, math.ceil(n / _MAX_ROWS))
    idx = np.arange(0, n, st)
    t = a["t"].astype(float)
    pose = a["pose_norm"][idx]
    return JSONResponse({
        "exercise_id": exercise_id, "frames_total": int(n), "step": int(st),
        "t": [_clean(v, 3) for v in t[idx]],
        "landmarks": np.where(np.isfinite(pose), np.round(pose, 4), None).tolist(),
        "states": a["states"][idx].astype(int).tolist(),
        "rom": [_clean(v, 2) for v in a["rom"][idx]],
        "reps": [{"start_t": _clean(t[s], 3), "peak_t": _clean(t[p], 3), "end_t": _clean(t[e], 3),
                  "peak_rom": _clean(a["rom"][p], 1)}
                 for s, p, e in zip(a["rep_start"], a["rep_peak"], a["rep_end"])],
        "sides": "patient", "coordinates": "pelvis origin, torso length = 1",
        "meta": meta,
    })


@router.post("/api/baselines/{exercise_id}/start")
async def baseline_start(exercise_id: str, payload: Dict[str, Any], ctx: UserContext = Depends(_ctx)):
    cfg = _cfg(exercise_id)
    side = (payload or {}).get("side") or "both"
    try:
        ctx.baseline.start(cfg, side)
    except BaselineError as exc:
        raise HTTPException(400, str(exc))
    return JSONResponse({"success": True, "capture": ctx.baseline.status()})


@router.post("/api/baselines/{exercise_id}/stop")
async def baseline_stop(exercise_id: str, ctx: UserContext = Depends(_ctx)):
    _cfg(exercise_id)
    try:
        summary = await run_in_threadpool(ctx.baseline.stop)
    except BaselineError as exc:
        raise HTTPException(400, str(exc))
    return JSONResponse({"success": True, "preview": summary})


@router.post("/api/baselines/{exercise_id}/save")
async def baseline_save(exercise_id: str, me: CurrentUser = Depends(require_clinical)):
    cfg = _cfg(exercise_id)
    ctx = get_context(me.id)
    pending = ctx.baseline.take_pending()
    if pending is None or pending["cfg"]["id"] != exercise_id:
        raise HTTPException(400, "Nothing to save: record a baseline first")
    await run_in_threadpool(store.save_baseline, cfg, pending["built"], me.id)
    meta = await run_in_threadpool(store.read_meta, cfg)
    return JSONResponse({"success": True, "meta": meta})


@router.post("/api/baselines/{exercise_id}/discard")
async def baseline_discard(exercise_id: str, ctx: UserContext = Depends(_ctx)):
    _cfg(exercise_id)
    ctx.baseline.discard()
    return JSONResponse({"success": True})


@router.get("/api/baselines/{exercise_id}/history")
async def baseline_history(exercise_id: str, me: CurrentUser = Depends(require_clinical)):
    cfg = _cfg(exercise_id)
    entries = await run_in_threadpool(store.history_entries, cfg)
    for e in entries:
        e["recorded_by_name"] = await run_in_threadpool(_user_name, e.get("recorded_by"))
    return JSONResponse({"exercise_id": exercise_id, "history": entries})


@router.post("/api/baselines/{exercise_id}/restore")
async def baseline_restore(exercise_id: str, payload: Dict[str, Any], me: CurrentUser = Depends(require_clinical)):
    cfg = _cfg(exercise_id)
    try:
        await run_in_threadpool(store.restore_baseline, cfg, str(payload.get("id") or ""))
    except ValueError:
        raise HTTPException(404, "Unknown baseline")
    return JSONResponse({"success": True, "meta": await run_in_threadpool(store.read_meta, cfg)})
