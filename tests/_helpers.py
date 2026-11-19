import ast
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EX_DIR = ROOT / "exercises"


def load_config(name: str) -> dict:
    path = EX_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def mutated(name: str, fn) -> dict:
    cfg = copy.deepcopy(load_config(name))
    fn(cfg)
    return cfg


def module_literals(path: Path, names, extra_globals=None):
    """Evaluate selected top-level assignments / functions of a module WITHOUT importing
    it (so heavy imports like mediapipe/cv2 never run). Returns the namespace."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign):
            targets = []
            for t in node.targets:
                targets += [e.id for e in t.elts] if isinstance(t, ast.Tuple) else [getattr(t, "id", None)]
            if any(t in names for t in targets):
                keep.append(node)
    ns: dict = dict(extra_globals or {})
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return ns
