"""Exercise registry: every exercises/**/*.json (except _schema.json), validated.

    from exercises.registry import get_registry
    reg = get_registry()
    reg.get("squat")            # by id
    reg.find("Knee Flexion")    # by id, name or legacy exercise_type string (case-insensitive)
    reg.list()                  # patient-visible configs (unsupported ones hidden)

Adding an exercise = adding one JSON file (+ a baseline recording later). A config
that fails validation stops the whole registry from loading, so a bad file is caught
by tests / `python -m exercises.validate` instead of half-working at runtime.
"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from exercises.validator import ValidationResult, load_schema, validate_config

EXERCISES_DIR = Path(__file__).resolve().parent


class ExerciseConfigError(Exception):
    def __init__(self, problems: Dict[str, List[str]]):
        self.problems = problems
        lines = [f"{f}: {e}" for f, errs in problems.items() for e in errs]
        super().__init__("invalid exercise config(s):\n  " + "\n  ".join(lines))


def config_files(directory: Path = EXERCISES_DIR) -> List[Path]:
    return sorted(p for p in directory.rglob("*.json") if not p.name.startswith("_"))


def _key(text: str) -> str:
    return " ".join(str(text).split()).casefold()


class Registry:
    def __init__(self, configs: Iterable[Dict[str, Any]], warnings: Optional[Dict[str, List[str]]] = None):
        self._by_id: Dict[str, Dict[str, Any]] = {}
        self._lookup: Dict[str, str] = {}
        self.warnings = warnings or {}
        problems: Dict[str, List[str]] = {}
        for cfg in configs:
            if cfg["id"] in self._by_id:
                problems.setdefault(cfg["id"], []).append("duplicate id")
                continue
            self._by_id[cfg["id"]] = cfg
            for alias in [cfg["id"], cfg["name"], *cfg.get("legacy_names", [])]:
                owner = self._lookup.get(_key(alias))
                if owner is not None and owner != cfg["id"]:
                    problems.setdefault(cfg["id"], []).append(
                        f"name/legacy name {alias!r} already used by {owner!r}")
                self._lookup[_key(alias)] = cfg["id"]
        if problems:
            raise ExerciseConfigError(problems)

    def get(self, exercise_id: str) -> Optional[Dict[str, Any]]:
        return self._by_id.get(exercise_id)

    def find(self, name_or_id: str) -> Optional[Dict[str, Any]]:
        ex_id = self._lookup.get(_key(name_or_id or ""))
        return self._by_id.get(ex_id) if ex_id else None

    def ids(self) -> List[str]:
        return sorted(self._by_id)

    def list(self, category: Optional[str] = None, include_unsupported: bool = False) -> List[Dict[str, Any]]:
        out = [c for c in self._by_id.values()
               if (include_unsupported or c["support"] != "unsupported")
               and (category is None or c["category"] == category)]
        return sorted(out, key=lambda c: (c["category"], c["name"]))

    def __len__(self) -> int:
        return len(self._by_id)


def validate_dir(directory: Path = EXERCISES_DIR) -> Dict[str, ValidationResult]:
    """{relative file path: result} for every config file, without raising."""
    schema = load_schema()
    results: Dict[str, ValidationResult] = {}
    for path in config_files(directory):
        rel = path.relative_to(directory).as_posix()
        try:
            with open(path, "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
        except (OSError, ValueError) as exc:
            results[rel] = ValidationResult(errors=[f"cannot read JSON: {exc}"])
            continue
        results[rel] = validate_config(cfg, path.stem, schema)
    return results


def load_registry(directory: Path = EXERCISES_DIR) -> Registry:
    results = validate_dir(directory)
    problems = {f: r.errors for f, r in results.items() if r.errors}
    if problems:
        raise ExerciseConfigError(problems)
    configs = []
    for path in config_files(directory):
        with open(path, "r", encoding="utf-8") as fh:
            configs.append(json.load(fh))
    warnings = {f: r.warnings for f, r in results.items() if r.warnings}
    return Registry(configs, warnings)


@lru_cache(maxsize=1)
def get_registry() -> Registry:
    return load_registry()


CATEGORY_ORDER = ["shoulder", "elbow", "hand", "trunk", "lower_body", "balance"]
CATEGORY_LABELS = {"shoulder": "Shoulder", "elbow": "Elbow", "hand": "Hand", "trunk": "Trunk",
                   "lower_body": "Lower body", "balance": "Balance"}


def grouped_exercises(include_unsupported: bool = False) -> List[tuple]:
    """[(label, [config, ...]), ...]: every non-game exercise, grouped by body area
    (session dropdown, exercise library)."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for cfg in get_registry().list(include_unsupported=include_unsupported):
        if cfg["category"] != "game":
            groups.setdefault(cfg["category"], []).append(cfg)
    for v in groups.values():
        v.sort(key=lambda c: c["name"])
    out = [(CATEGORY_LABELS[k], groups[k]) for k in CATEGORY_ORDER if k in groups]
    out += [(k.replace("_", " ").title(), v) for k, v in groups.items() if k not in CATEGORY_ORDER]
    return out


def display_name(exercise_type: Optional[str]) -> str:
    """Today's name for a stored exercise_type (sessions keep the name they were saved
    under; renamed or merged exercises are found through legacy_names). Unknown names
    are returned unchanged."""
    try:
        cfg = get_registry().find(exercise_type or "")
    except Exception:
        cfg = None
    return cfg["name"] if cfg else (exercise_type or "")


def exercise_key(exercise_type: Optional[str]) -> str:
    """Stable grouping key: the config id, or the raw name when there is no config."""
    try:
        cfg = get_registry().find(exercise_type or "")
    except Exception:
        cfg = None
    return cfg["id"] if cfg else (exercise_type or "")
