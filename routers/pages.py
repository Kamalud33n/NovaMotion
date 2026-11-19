from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse

from config import templates
from services.auth.deps import CurrentUser, get_optional_user, require_clinical_page
from services.auth.roles import home_for_role
from services.auth.web import render

router = APIRouter()

NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}

clinical_page = [Depends(require_clinical_page)]


@router.get("/", response_class=HTMLResponse)
async def page_index(request: Request):
    user = get_optional_user(request)
    return render(request, "index.html", home_url=home_for_role(user.role) if user else None)


def _clinical(request: Request, user: CurrentUser, template: str, active: str, **ctx):
    """Clinical pages share one sidebar (templates/partials/sidebar.html): it needs the
    signed-in user and which menu item is active."""
    return render(request, template, user=user, active=active, **ctx)


@router.get("/dashboard", response_class=HTMLResponse)
async def page_dashboard(request: Request, user: CurrentUser = Depends(require_clinical_page)):
    return _clinical(request, user, "dashboard.html", "dashboard")


@router.get("/patients", response_class=HTMLResponse)
async def page_patients(request: Request, user: CurrentUser = Depends(require_clinical_page)):
    return _clinical(request, user, "patients.html", "patients")


@router.get("/session", response_class=HTMLResponse)
async def page_session(request: Request, user: CurrentUser = Depends(require_clinical_page)):
    from exercises.registry import grouped_exercises
    return _clinical(request, user, "session.html", "session", exercise_groups=grouped_exercises())


@router.get("/reports", response_class=HTMLResponse)
async def page_reports(request: Request, user: CurrentUser = Depends(require_clinical_page)):
    return _clinical(request, user, "reports.html", "reports")


@router.get("/review", response_class=HTMLResponse)
async def page_review(request: Request, user: CurrentUser = Depends(require_clinical_page)):
    """Replay of one saved session (?patient=...&session=...): skeleton only, never video."""
    return _clinical(request, user, "review.html", "reports")


@router.get("/analytics", response_class=HTMLResponse)
async def page_analytics(request: Request, user: CurrentUser = Depends(require_clinical_page)):
    """Progress: one patient's results per exercise over time."""
    return _clinical(request, user, "analytics.html", "progress")


@router.get("/exercises", response_class=HTMLResponse)
async def page_exercises(request: Request, user: CurrentUser = Depends(require_clinical_page)):
    """Exercise library: how each exercise is measured and its therapist baseline."""
    from core.analysis.baseline import supports_baseline
    from exercises.registry import get_registry, grouped_exercises
    from routers.baselines import _user_name
    from services import baselines as store

    names = {}
    groups = []
    for label, cfgs in grouped_exercises():           # retired (unsupported) ones are not listed
        items = []
        for cfg in cfgs:
            meta = store.read_meta(cfg) if supports_baseline(cfg) else None
            if meta is not None and meta.get("recorded_by") not in names:
                names[meta.get("recorded_by")] = _user_name(meta.get("recorded_by"))
            primary = [j for j in cfg.get("joints", []) if j.get("primary")]
            items.append({
                "cfg": cfg,
                "measures": [{"label": j.get("label") or j["id"],
                              "points": next(iter(j["points"].values()), [])} for j in primary],
                "rom": ((cfg.get("targets") or {}).get("rom_deg") or {}),
                "baseline_supported": supports_baseline(cfg),
                "baseline": meta,
                "baseline_by": names.get((meta or {}).get("recorded_by")),
                "history": len(store.history(cfg)) if supports_baseline(cfg) else 0,
                "limits": [t for t in cfg.get("limitations", []) if "clinically validated" not in t.lower()],
            })
        groups.append((label, items))
    games = []
    for cfg in get_registry().list(category="game"):
        games.append({"cfg": cfg, "measures": [], "rom": {}, "baseline_supported": False, "baseline": None,
                      "baseline_by": None, "history": 0,
                      "limits": [t for t in cfg.get("limitations", [])
                                 if "clinically validated" not in t.lower() and "lives in code" not in t]})
    if games:
        groups.append(("Games", games))
    return _clinical(request, user, "exercises.html", "exercises", groups=groups)


@router.get("/labeling", response_class=HTMLResponse, dependencies=clinical_page)
async def page_labeling(request: Request):
    return templates.TemplateResponse(request, "labeling/viewer.html", headers=NO_CACHE_HEADERS)


@router.get("/settings", response_class=HTMLResponse)
async def page_settings(request: Request, user: CurrentUser = Depends(require_clinical_page)):
    """Doctor / therapist settings page — raise a support ticket (goes straight
    to the admin's /admin/tickets queue) and follow up on their own tickets."""
    from services.auth.config import settings as auth_settings
    return _clinical(request, user, "settings.html", "settings",
                     password_min_length=auth_settings.password_min_length)