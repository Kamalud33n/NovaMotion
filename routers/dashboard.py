import datetime

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from database import get_db
from models import ExerciseResult, Patient, SessionModel
from services.auth.deps import CurrentUser, require_clinical
from services.helpers import calculate_recovery_score, split_sessions, game_steps, is_game_session
from services.ownership import owned_patients, owned_sessions
from services.timeutil import iso_utc, local_day_start_utc, local_today, to_local, to_utc_naive, utc_now, viewer_zone

router = APIRouter()


def _exercise_label(exercise_type: str) -> str:
    try:
        from exercises.registry import get_registry
        cfg = get_registry().find(exercise_type or "")
        return cfg["name"] if cfg else (exercise_type or "-")
    except Exception:
        return exercise_type or "-"


def _overview(db, me, patients, all_sessions, zone=None):
    """Clinic overview for the dashboard. Every value is a count or belongs to ONE
    session / ONE exercise: nothing is averaged across different exercises.
    Days are the viewer's local days (session times are stored in UTC)."""
    today = local_today(zone)
    week_cut = utc_now() - datetime.timedelta(days=7)
    lday = lambda s: to_local(s.start_time, zone).date()
    names = {p.id: p.name for p in patients}

    week = [s for s in all_sessions if s.start_time and s.start_time >= week_cut]
    activity = []
    for i in range(13, -1, -1):
        d = today - datetime.timedelta(days=i)
        activity.append({"date": d.isoformat(),
                         "sessions": sum(1 for s in all_sessions if s.start_time and lday(s) == d)})

    recent = sorted([s for s in all_sessions if s.start_time], key=lambda s: s.start_time, reverse=True)[:8]
    ids = [s.id for s in recent]
    match = {}
    if ids:
        for r in db.query(ExerciseResult).filter(ExerciseResult.session_id.in_(ids),
                                                 ExerciseResult.dtw_score.isnot(None)).all():
            match.setdefault(r.session_id, []).append(r.dtw_score)
    rows = []
    for s in recent:
        sd = s.session_data or {}
        rec = sd.get("recording")
        game = is_game_session(s)
        m = match.get(s.id)
        rows.append({
            "session_id": s.id,
            "patient_id": s.patient_id,
            "patient": names.get(s.patient_id) or "-",
            "exercise": _exercise_label(s.exercise_type),
            "game": game,
            "when": iso_utc(s.start_time),         # the page shows it in local time
            "reps": s.completed_reps or 0,
            "target_reps": s.total_reps or 0,
            "accuracy": None if game else round(s.accuracy_percentage or 0, 1),
            "rom": None if game or not s.average_rom else round(s.average_rom, 1),
            "match": round(sum(m) / len(m)) if m else None,
            "recorded": bool(isinstance(rec, dict) and rec.get("recording_id") and not rec.get("deleted")),
        })

    # Needs attention: no session for 7+ days, or the latest result for an exercise is
    # clearly lower than the previous result for the SAME exercise.
    attention = []
    by_patient = {}
    for s in all_sessions:
        if s.start_time:
            by_patient.setdefault(s.patient_id, []).append(s)
    for p in patients:
        ss = sorted(by_patient.get(p.id, []), key=lambda s: s.start_time)
        if not ss:
            attention.append({"patient_id": p.id, "patient": p.name, "kind": "none",
                              "text": "No sessions yet"})
            continue
        days = (today - lday(ss[-1])).days
        if days >= 7:
            attention.append({"patient_id": p.id, "patient": p.name, "kind": "inactive",
                              "text": f"No session for {days} days"})
        per_ex = {}
        for s in ss:
            if not is_game_session(s):
                per_ex.setdefault(_exercise_label(s.exercise_type), []).append(s)   # old names merged
        for ex, lst in per_ex.items():
            if len(lst) >= 2:
                a, b = lst[-2].accuracy_percentage or 0, lst[-1].accuracy_percentage or 0
                if a > 0 and b < a - 10:
                    attention.append({"patient_id": p.id, "patient": p.name, "kind": "drop",
                                      "text": f"{ex}: accuracy {a:.0f}% \u2192 {b:.0f}%"})
    return {
        "active_patients": len(patients),
        "sessions_today": sum(1 for s in all_sessions if s.start_time and lday(s) == today),
        "sessions_week": len(week),
        "patients_week": len({s.patient_id for s in week}),
        "reps_week": sum(s.completed_reps or 0 for s in week if not is_game_session(s)),
        "activity": activity,
        "recent": rows,
        "attention": attention[:8],
    }


@router.get("/api/dashboard")
async def dashboard(request: Request, me: CurrentUser = Depends(require_clinical)):
    zone = viewer_zone(request)
    with get_db() as db:
        total_patients = owned_patients(db, me).filter(Patient.is_active == True).count()
        total_sessions = owned_sessions(db, me).count()

        today     = local_today(zone)
        today_min = local_day_start_utc(today, zone)
        today_max = local_day_start_utc(today + datetime.timedelta(days=1), zone)
        today_sessions = (
            owned_sessions(db, me)
            .filter(SessionModel.start_time.between(today_min, today_max))
            .count()
        )

        all_sessions = owned_sessions(db, me).all()
        # Game sessions (Rehab Runner etc.) don't carry ROM/stability/balance
        # values — exclude them from those averages so they don't silently
        # drag exercise-quality metrics toward 0. They're still counted in
        # total_sessions/today_sessions and reported separately below.
        exercise_sessions, game_sessions = split_sessions(all_sessions)
        n = len(exercise_sessions)

        def _avg(attr):
            return sum(getattr(s, attr) or 0 for s in exercise_sessions) / n if n else 0

        patients       = owned_patients(db, me).filter(Patient.is_active == True).all()
        patient_scores = [calculate_recovery_score(p.sessions) for p in patients]
        recovery_score = sum(patient_scores) / len(patient_scores) if patient_scores else 0

        recent = owned_sessions(db, me).order_by(SessionModel.start_time.desc()).limit(10).all()
        progress = [
            {
                "date":      to_local(s.start_time, zone).strftime("%Y-%m-%d"),
                "accuracy":  s.accuracy_percentage,
                "rom":       s.average_rom,
                "stability": s.stability_score or 0,
                "balance":   s.balance_score or 0,
                "exercise":  s.exercise_type,
            }
            for s in recent
        ]

        def _period(days):
            cutoff = utc_now() - datetime.timedelta(days=days)
            all_ss = [s for s in all_sessions if s.start_time >= cutoff]
            ex_ss, gm_ss = split_sessions(all_ss)
            m  = len(ex_ss)
            return {
                "sessions":      len(all_ss),
                "accuracy":      round(sum(s.accuracy_percentage for s in ex_ss) / m if m else 0, 1),
                "rom":           round(sum(s.average_rom for s in ex_ss) / m if m else 0, 1),
                "game_sessions": len(gm_ss),
                "total_steps":   sum(game_steps(s) for s in gm_ss),
            }

        return JSONResponse({
            "statistics": {
                "total_patients":      total_patients,
                "total_sessions":      total_sessions,
                "today_sessions":      today_sessions,
                "completed_exercises": sum(s.completed_reps for s in exercise_sessions),
                "avg_accuracy":        round(_avg("accuracy_percentage"), 1),
                "avg_rom":             round(_avg("average_rom"), 1),
                "incorrect_movements": sum(s.incorrect_movements for s in exercise_sessions),
                "recovery_score":      round(recovery_score, 1),
                "avg_stability":       round(_avg("stability_score"), 1),
                "avg_balance":         round(_avg("balance_score"), 1),
                "avg_smoothness":      round(_avg("movement_smoothness"), 1),
                "game_sessions":       len(game_sessions),
                "total_steps":         sum(game_steps(s) for s in game_sessions),
            },
            "progress": progress,
            "overview": _overview(db, me, patients, all_sessions, zone),
            "weekly":   _period(7),
            "monthly":  _period(30),
        })
