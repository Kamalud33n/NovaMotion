"""Exercise configs (exercises/*.json) for the browser: names, notes, known limits and
the body points each exercise needs. Read-only; the registry is validated at load."""
from typing import Any, Dict

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from core.analysis.baseline import supports_baseline
from exercises.registry import get_registry
from services.baselines import baseline_path

router = APIRouter()

_PUBLIC_FIELDS = ("id", "name", "legacy_names", "description", "muscles", "category", "support", "support_note",
                  "camera_view", "start_position", "sides", "required_landmarks", "visibility",
                  "limitations", "session")


def public_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: cfg[k] for k in _PUBLIC_FIELDS if k in cfg}
    out["primary_joints"] = [j.get("label") or j["id"] for j in cfg.get("joints", []) if j.get("primary")]
    out["primary_joint_ids"] = [j["id"] for j in cfg.get("joints", []) if j.get("primary")]
    # 3-point angles of the primary joints (patient sides) so the live view can label them
    out["angle_joints"] = [{"id": j["id"], "label": j.get("label") or j["id"], "points": j["points"]}
                           for j in cfg.get("joints", [])
                           if j.get("primary") and cfg.get("tracker") == "pose"
                           and all(len(p) == 3 for p in j["points"].values())]
    rom = ((cfg.get("targets") or {}).get("rom_deg") or {})
    out["rom_target"] = {k: rom[k] for k in ("default", "min", "max") if k in rom} or None
    out["target_label"] = (cfg.get("targets") or {}).get("label")
    out["tracker"] = cfg.get("tracker")
    out["has_baseline"] = baseline_path(cfg) is not None      # config file, or baselines/<id>/baseline.npz
    out["baseline_supported"] = supports_baseline(cfg)
    return out


@router.get("/api/exercises/names")
async def exercise_names():
    """{saved name or id: today's name} for every exercise, retired ones included, so pages
    can show old sessions and old reports under the current name."""
    out = {}
    for c in get_registry().list(include_unsupported=True):
        for n in [c["id"], c["name"], *c.get("legacy_names", [])]:
            out[n] = c["name"]
    return JSONResponse(out)


@router.get("/api/exercises")
async def list_exercises():
    """Every exercise / game the patient UI may offer (unsupported ones are left out)."""
    return JSONResponse([public_config(c) for c in get_registry().list()])
