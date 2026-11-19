"""Check every exercise config:  python -m exercises.validate   (exit 1 on any error)."""
import sys

from exercises.registry import ExerciseConfigError, load_registry, validate_dir


def main() -> int:
    results = validate_dir()
    bad = 0
    for name, res in results.items():
        status = "OK  " if res.ok else "FAIL"
        print(f"{status} {name}")
        for e in res.errors:
            print(f"     error:   {e}")
        for w in res.warnings:
            print(f"     warning: {w}")
        bad += 0 if res.ok else 1
    if not bad:
        try:
            reg = load_registry()          # cross-file checks: duplicate ids / names
        except ExerciseConfigError as exc:
            print(exc)
            return 1
        print(f"\n{len(reg)} configs valid.")
    else:
        print(f"\n{bad} of {len(results)} configs invalid.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
