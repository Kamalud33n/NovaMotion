"""Apply schema migrations to the configured MySQL database.

    python -m db.migrate            apply pending migrations
    python -m db.migrate --status   list applied / pending
    python -m db.migrate --dry-run  show what would be applied

App startup (database.init_db) also applies pending migrations; this command is for checking
or applying them by hand.
"""
import argparse
import sys

from db.migrations import runner


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    from db.database import engine          # connects to MySQL using .env

    if args.status:
        done = set(runner.applied_ids(engine))
        for m in runner.discover():
            print(f"{'applied' if m.id in done else 'pending'}  {m.id}  {m.description}")
        return 0
    ids = runner.upgrade(engine, dry_run=args.dry_run)
    verb = "would apply" if args.dry_run else "applied"
    print(f"{verb}: {', '.join(ids) if ids else 'nothing (up to date)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
