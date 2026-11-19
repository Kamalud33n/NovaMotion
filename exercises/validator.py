"""Exercise config validator.

Two passes:
  1. structure  - the JSON-Schema subset used by exercises/_schema.json (no extra
                  dependency; any schema keyword this module does not implement is
                  rejected, so the schema can never silently go unchecked);
  2. semantics  - rules JSON Schema cannot express: landmark names, sides, primary
                  joints, threshold ordering, weights, known tracking limits.

validate_config(cfg, file_stem) -> ValidationResult(errors, warnings)
"""
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.pose.landmarks import HAND_POINT_NAMES, POSE_POINT_NAMES, side_of

SCHEMA_PATH = Path(__file__).with_name("_schema.json")

# Movements MediaPipe Pose (33 landmarks) cannot track reliably. A config tagged with
# any of these, or starting supine, must not be marked "supported".
UNRELIABLE_TAGS = frozenset({"supine", "forearm_rotation", "hip_rotation", "hand_finger"})

_ANNOTATIONS = {"$schema", "$id", "$defs", "title", "description"}
_KEYWORDS = {"$ref", "type", "const", "enum", "properties", "required", "additionalProperties",
             "pattern", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum",
             "items", "minItems", "maxItems", "uniqueItems"}


class SchemaError(Exception):
    """The schema itself uses something this validator does not implement."""


@dataclass
class ValidationResult:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def load_schema(path: Path = SCHEMA_PATH) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# pass 1: structure
# ---------------------------------------------------------------------------
def _is_type(value: Any, name: str) -> bool:
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if name == "string":
        return isinstance(value, str)
    if name == "array":
        return isinstance(value, list)
    if name == "object":
        return isinstance(value, dict)
    raise SchemaError(f"unknown type {name!r}")


def _resolve(root: Dict[str, Any], ref: str) -> Dict[str, Any]:
    if not ref.startswith("#/"):
        raise SchemaError(f"only local $ref is supported: {ref!r}")
    node: Any = root
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def _check(value: Any, schema: Dict[str, Any], root: Dict[str, Any], path: str, errors: List[str]) -> None:
    unknown = set(schema) - _KEYWORDS - _ANNOTATIONS
    if unknown:
        raise SchemaError(f"{path or '/'}: unsupported schema keyword(s) {sorted(unknown)}")
    where = path or "/"

    if "$ref" in schema:
        _check(value, _resolve(root, schema["$ref"]), root, path, errors)

    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(value, t) for t in types):
            errors.append(f"{where}: expected {' or '.join(types)}, got {type(value).__name__}")
            return
    if "const" in schema and value != schema["const"]:
        errors.append(f"{where}: must be {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{where}: {value!r} is not one of {schema['enum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{where}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{where}: longer than {schema['maxLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{where}: {value!r} does not match {schema['pattern']}")

    if _is_type(value, "number"):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{where}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{where}: {value} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(f"{where}: {value} must be > {schema['exclusiveMinimum']}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{where}: needs at least {schema['minItems']} item(s)")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{where}: at most {schema['maxItems']} item(s)")
        if schema.get("uniqueItems"):
            seen = [json.dumps(v, sort_keys=True) for v in value]
            if len(seen) != len(set(seen)):
                errors.append(f"{where}: items must be unique")
        if "items" in schema:
            for i, item in enumerate(value):
                _check(item, schema["items"], root, f"{path}/{i}", errors)

    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{where}: missing required field {key!r}")
        props = schema.get("properties", {})
        for key, sub in value.items():
            if key in props:
                _check(sub, props[key], root, f"{path}/{key}", errors)
            elif schema.get("additionalProperties") is False:
                errors.append(f"{where}: unknown field {key!r}")


def check_structure(cfg: Any, schema: Optional[Dict[str, Any]] = None) -> List[str]:
    schema = schema if schema is not None else load_schema()
    errors: List[str] = []
    _check(cfg, schema, schema, "", errors)
    return errors


# ---------------------------------------------------------------------------
# pass 2: semantics (only run when the structure is valid)
# ---------------------------------------------------------------------------
def _semantics(cfg: Dict[str, Any], file_stem: Optional[str], res: ValidationResult) -> None:
    err, warn = res.errors.append, res.warnings.append
    ex_id = cfg["id"]

    if file_stem is not None and file_stem != ex_id:
        err(f"/id: {ex_id!r} must equal the file name {file_stem!r}")

    names = POSE_POINT_NAMES if cfg["tracker"] == "pose" else HAND_POINT_NAMES
    is_game = cfg["category"] == "game"
    method = cfg["rep_detection"]["method"]

    # -- known limits ------------------------------------------------------------
    unreliable = sorted(set(cfg.get("movement_tags", [])) & UNRELIABLE_TAGS)
    if cfg["start_position"] == "supine":
        unreliable.append("supine start position")
    if cfg["category"] == "hand":
        unreliable.append("hand category")
    if unreliable and cfg["support"] == "supported":
        err(f"/support: cannot be 'supported' with {', '.join(unreliable)} "
            "(not reliable with 33 pose landmarks); use 'experimental' or 'unsupported'")
    if cfg["support"] != "supported" and not cfg.get("support_note"):
        err("/support_note: required when support is not 'supported' (shown in the UI)")

    # -- game <-> engine ----------------------------------------------------------
    if is_game != ("game" in cfg):
        err("/game: required exactly when category is 'game'")
    if is_game != (method == "engine"):
        err("/rep_detection/method: 'engine' is required for games and only allowed for games")

    # -- joints -------------------------------------------------------------------
    joints = cfg["joints"]
    ids = [j["id"] for j in joints]
    if len(ids) != len(set(ids)):
        err("/joints: joint ids must be unique")
    sides_needed = set()
    for s in cfg["sides"]:
        sides_needed |= {"left", "right"} if s == "both" else {s}

    for i, j in enumerate(joints):
        base = f"/joints/{i}"
        pts = j["points"]
        if not pts:
            err(f"{base}/points: define at least one of left / right / center")
        for side, plist in pts.items():
            for p in plist:
                if p not in names:
                    err(f"{base}/points/{side}: unknown {cfg['tracker']} point {p!r}")
                elif cfg["tracker"] == "pose" and side != "center" and side_of(p) not in (side, "center"):
                    err(f"{base}/points/{side}: {p!r} belongs to the other side")
            if len(plist) == 2 and "reference" not in j:
                err(f"{base}: a 2-point joint needs 'reference' (vertical or horizontal)")
            if len(plist) == 3 and "reference" in j:
                err(f"{base}: 'reference' is only for 2-point joints")
        if cfg["tracker"] == "pose" and "center" not in pts:
            for s in sorted(sides_needed - set(pts)):
                err(f"{base}/points: missing '{s}' (sides allows it)")
        rom = j["rom"]
        if rom["transform"] == "abs_offset" and "offset" not in rom:
            err(f"{base}/rom: 'abs_offset' needs 'offset'")
        if rom["transform"] != "abs_offset" and "offset" in rom:
            err(f"{base}/rom: 'offset' is only used by 'abs_offset'")
        tr = j.get("target_range_deg")
        if tr and tr["min"] > tr["max"]:
            err(f"{base}/target_range_deg: min > max")

    primaries = [j for j in joints if j["primary"]]
    if len({json.dumps(j["rom"], sort_keys=True) for j in primaries}) > 1:
        err("/joints: all primary joints must share the same 'rom' block (their angles are averaged)")

    # -- rep detection / targets / scoring ---------------------------------------
    rd = cfg["rep_detection"]
    if method == "peak_valley":
        for key in ("signal", "smoothing_window", "peak_pct", "valley_pct", "drop_pct", "min_rep_duration_s"):
            if key not in rd:
                err(f"/rep_detection: '{key}' is required for peak_valley")
        if not primaries:
            err("/joints: peak_valley needs at least one primary joint")
        if "valley_pct" in rd and "peak_pct" in rd and rd["valley_pct"] >= rd["peak_pct"]:
            err("/rep_detection: valley_pct must be below peak_pct")
        mx = rd.get("max_rep_duration_s")
        if mx is not None and mx <= rd.get("min_rep_duration_s", 0):
            err("/rep_detection: max_rep_duration_s must exceed min_rep_duration_s")
        if "targets" not in cfg:
            err("/targets: required for peak_valley")
        if "scoring" not in cfg:
            err("/scoring: required for peak_valley")
    elif primaries and method == "none":
        warn("/joints: primary joints are ignored when rep_detection.method is 'none'")

    if "targets" in cfg:
        r = cfg["targets"]["rom_deg"]
        if not r["min"] <= r["default"] <= r["max"]:
            err("/targets/rom_deg: need min <= default <= max")

    if "scoring" in cfg:
        w = cfg["scoring"]["weights"]
        total = w["range"] + w["stability"] + w["smoothness"] + w["dtw"]
        if abs(total - 1.0) > 1e-6:
            err(f"/scoring/weights: must sum to 1.0 (got {total:g})")
        if w["dtw"] > 0 and not cfg["baseline"]["file"]:
            warn("/scoring/weights/dtw: > 0 but baseline.file is not set: the match counts once a baseline is recorded (baselines/<id>/baseline.npz)")

    # -- cues ---------------------------------------------------------------------
    cue_ids = [c["id"] for c in cfg["cues"]]
    if len(cue_ids) != len(set(cue_ids)):
        err("/cues: cue ids must be unique")
    for i, c in enumerate(cfg["cues"]):
        w = c["when"]
        if w["metric"].startswith("angle:") and w["metric"][6:] not in ids:
            err(f"/cues/{i}/when/metric: no joint {w['metric'][6:]!r}")
        if w["metric"] == "rom_pct" and method != "peak_valley":
            err(f"/cues/{i}/when/metric: rom_pct needs peak_valley rep detection")
        ranged = w["op"] in ("inside", "outside")
        if ranged != isinstance(w["value"], list):
            err(f"/cues/{i}/when/value: use [min, max] with inside/outside and a number otherwise")
        elif ranged and w["value"][0] > w["value"][1]:
            err(f"/cues/{i}/when/value: min > max")
        if w.get("phase") == "rep_end" and method != "peak_valley":
            err(f"/cues/{i}/when/phase: rep_end needs peak_valley rep detection")

    # -- landmarks / baseline -----------------------------------------------------
    for p in cfg["required_landmarks"]:
        if p not in names:
            err(f"/required_landmarks: unknown {cfg['tracker']} point {p!r}")
    if not cfg["required_landmarks"]:
        warn("/required_landmarks: empty - the person is 'detected' whenever any pose is found")

    bfile = cfg["baseline"]["file"]
    if bfile and not bfile.startswith(f"baselines/{ex_id}/"):
        err(f"/baseline/file: must live under baselines/{ex_id}/")


def validate_config(cfg: Any, file_stem: Optional[str] = None,
                    schema: Optional[Dict[str, Any]] = None) -> ValidationResult:
    res = ValidationResult()
    res.errors.extend(check_structure(cfg, schema))
    if res.ok:
        _semantics(cfg, file_stem, res)
    return res
