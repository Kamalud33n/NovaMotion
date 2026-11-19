"""
Per-patient progress over time, grouped per exercise and per game.
"""
from typing import Callable, Optional

from game.registry import get_game
from services.timeutil import iso_utc
from services.helpers import (
    split_sessions, game_id_of, is_balloon_session, balloon_stats,
    game_steps, game_final_score,
)

Metric = tuple  # (key, label, unit, higher_is_better, getter(session) -> number|None)


def _num(v) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _col(attr: str) -> Callable:
    return lambda s: _num(getattr(s, attr, None))


def _balloon_pop_rate(s):
    b = balloon_stats(s)
    if b["misses"] is None:                       # old session, misses unknown
        return None
    judged = b["reps"] + b["misses"]
    return round(b["reps"] / judged * 100, 1) if judged else None


def _balloon(key):
    return lambda s: _num(balloon_stats(s).get(key))


EXERCISE_METRICS: list = [
    ("accuracy",   "Accuracy",   "%", True, _col("accuracy_percentage")),
    ("rom",        "ROM",        "°", True, _col("average_rom")),
    ("stability",  "Stability",  "%", True, _col("stability_score")),
    ("balance",    "Balance",    "%", True, _col("balance_score")),
    ("smoothness", "Smoothness", "%", True, _col("movement_smoothness")),
    ("reps",       "Reps",       "",  True, _col("completed_reps")),
]

BALLOON_METRICS: list = [
    ("pop_rate",        "Pop rate",         "%", True,  _balloon_pop_rate),
    ("reps",            "Balloons popped",  "",  True,  _balloon("reps")),
    ("misses",          "Missed",           "",  False, _balloon("misses")),
    ("avg_time_to_pop", "Avg pop time",     "s", False, _balloon("avg_time_to_pop")),
    ("max_elevation",   "Max elevation",    "°", True,  _balloon("max_elevation")),
    ("lean_events",     "Trunk lean events", "", False, _balloon("lean_events")),
]

RUNNER_METRICS: list = [
    ("steps",       "Steps", "", True, lambda s: _num(game_steps(s))),
    ("final_score", "Score", "", True, lambda s: _num(game_final_score(s))),
]

GENERIC_GAME_METRICS: list = [
    ("reps", "Reps", "", True, _col("completed_reps")),
]


def _metrics_for_game(game_id: Optional[str]) -> list:
    if game_id == "balloon_pop":
        return BALLOON_METRICS
    if game_id == "rehab_runner":
        return RUNNER_METRICS
    return GENERIC_GAME_METRICS


def _round(v):
    return None if v is None else round(v, 2)


def _group(name: str, label: str, kind: str, game_id: Optional[str],
           sessions: list, metrics: list) -> dict:
    sessions = sorted(sessions, key=lambda s: s.start_time)

    # Exercise columns the app never filled in (e.g. balance / smoothness are
    # stored as 0 when not measured) would show a fake "0 -> 0" row, so drop
    # any exercise metric that is zero or missing in every session. Game
    # metrics are kept: 0 misses / 0 lean events is a real, good result.
    if kind == "exercise":
        metrics = [m for m in metrics
                   if any((m[4](s) or 0) != 0 for s in sessions)]

    series = []
    for s in sessions:
        sd = s.session_data or {}
        rec = sd.get("recording")
        series.append({
            "session_id": s.id,
            "date":       iso_utc(s.start_time),
            "metrics":    {k: _round(get(s)) for k, _l, _u, _h, get in metrics},
            # keypoint recording kept -> the session can be replayed on /review
            "recorded":   bool(isinstance(rec, dict) and rec.get("recording_id") and not rec.get("deleted")),
        })

    change = {}
    for key, mlabel, unit, higher_better, _get in metrics:
        vals = [p["metrics"][key] for p in series if p["metrics"][key] is not None]
        if len(vals) < 2:
            continue
        first, latest = vals[0], vals[-1]
        delta = round(latest - first, 2)
        pct = round(delta / first * 100, 1) if first else None
        improved = None if delta == 0 else ((delta > 0) == higher_better)
        change[key] = {
            "label": mlabel, "unit": unit, "higher_is_better": higher_better,
            "first": first, "latest": latest, "delta": delta, "pct": pct,
            "improved": improved,
        }

    return {
        "kind":          kind,                 # "exercise" | "game"
        "name":          name,                 # exercise_type or game_id
        "label":         label,
        "game_id":       game_id,
        "sessions":      len(series),
        "first_date":    series[0]["date"] if series else None,
        "latest_date":   series[-1]["date"] if series else None,
        "enough_data":   len(series) >= 2,     # need 2+ sessions to show improvement
        "metrics":       [{"key": k, "label": l, "unit": u, "higher_is_better": h}
                          for k, l, u, h, _g in metrics],
        "series":        series,
        "change":        change,
    }


def _exercise_key(exercise_type: str):
    """(key, label): sessions saved under an old name (legacy_names in the exercise
    config) are grouped with the exercise they belong to now."""
    try:
        from exercises.registry import get_registry
        cfg = get_registry().find(exercise_type or "")
    except Exception:
        cfg = None
    if cfg:
        return cfg["id"], cfg["name"]
    return exercise_type or "Unknown", exercise_type or "Unknown"


def build_progress(sessions: list, match_by_session: Optional[dict] = None) -> dict:
    """{"exercises": [...], "games": [...]} — one entry per exercise and per game
    the patient has sessions for, most-practised first. match_by_session
    {session_id: 0-100} adds the baseline match metric (Stage 6) when known."""
    exercise_sessions, game_sessions = split_sessions(sessions)
    match_by_session = match_by_session or {}

    by_ex: dict = {}
    labels: dict = {}
    for s in exercise_sessions:
        key, label = _exercise_key(s.exercise_type)
        labels[key] = label
        by_ex.setdefault(key, []).append(s)

    by_game: dict = {}
    for s in game_sessions:
        by_game.setdefault(game_id_of(s) or "unknown", []).append(s)

    ex_metrics = EXERCISE_METRICS[:1] + [
        ("match", "Baseline match", "%", True, lambda s: _num(match_by_session.get(s.id))),
    ] + EXERCISE_METRICS[1:]
    exercises = [
        _group(name, labels[name], "exercise", None, ss, ex_metrics)
        for name, ss in by_ex.items()
    ]
    games = []
    for gid, ss in by_game.items():
        entry = get_game(gid)
        label = entry["label"] if entry else gid
        games.append(_group(gid, label, "game", gid, ss, _metrics_for_game(gid)))

    exercises.sort(key=lambda g: -g["sessions"])
    games.sort(key=lambda g: -g["sessions"])
    return {"exercises": exercises, "games": games}