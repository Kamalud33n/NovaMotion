"""db/ move + migration runner. No MySQL needed: db.database is stubbed for the shim
test and migrations run against a temporary SQLite file."""
import py_compile
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

from sqlalchemy import Column, Integer, create_engine, inspect
from sqlalchemy.orm import declarative_base

from db.migrations import runner
from tests._helpers import ROOT

SKIP_DIRS = {".git", "__pycache__", "venv", ".venv", "node_modules"}


class ShimTests(unittest.TestCase):
    def test_old_imports_resolve_to_db_package(self):
        saved = {k: sys.modules.get(k) for k in ("db.database", "db.models", "database", "models")}
        stub = types.ModuleType("db.database")
        stub.Base = declarative_base()
        stub.get_db = lambda: None
        try:
            for k in saved:
                sys.modules.pop(k, None)
            sys.modules["db.database"] = stub
            import database   # noqa: F401  (the shim)
            import models     # noqa: F401  (the shim)
            import db.models
            self.assertIs(sys.modules["database"], stub)
            self.assertIs(sys.modules["models"], db.models)
            from models import Patient, SessionModel, TICKET_STATUSES, new_patient_id  # noqa: F401
            from database import get_db, Base
            self.assertIs(Patient, db.models.Patient)
            self.assertIs(Patient.metadata, Base.metadata)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_every_python_file_compiles(self):
        for path in ROOT.rglob("*.py"):
            if SKIP_DIRS & set(path.relative_to(ROOT).parts):
                continue
            py_compile.compile(str(path), doraise=True, cfile=str(Path(tempfile.gettempdir()) / "nm_pyc_check.pyc"))


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.engine = create_engine(f"sqlite:///{(self.dir / 't.db').as_posix()}")
        self.addCleanup(self.engine.dispose)
        base = declarative_base()

        class Sessions(base):
            __tablename__ = "sessions"
            id = Column(Integer, primary_key=True)
        base.metadata.create_all(self.engine)

    def test_baseline_discovered_first(self):
        migs = runner.discover()
        self.assertEqual(migs[0].id, "m0001_baseline")
        self.assertEqual([m.number for m in migs], sorted(m.number for m in migs))

    def test_upgrade_is_idempotent(self):
        every = [m.id for m in runner.discover()]
        self.assertEqual(every[0], "m0001_baseline")
        self.assertEqual(runner.upgrade(self.engine, dry_run=True), every)
        self.assertEqual(runner.upgrade(self.engine), every)
        self.assertEqual(runner.upgrade(self.engine), [])
        self.assertEqual(sorted(runner.applied_ids(self.engine)), sorted(every))

    def test_additive_ops(self):
        def add(ops):
            self.assertTrue(ops.add_column("sessions", "rep_scores_version", "INTEGER"))
            self.assertFalse(ops.add_column("sessions", "rep_scores_version", "INTEGER"))
            self.assertTrue(ops.create_index("ix_sessions_rsv", "sessions", ["rep_scores_version"]))
        runner.upgrade(self.engine, [runner.Migration("m0002_add", 2, "add", add)])
        cols = {c["name"] for c in inspect(self.engine).get_columns("sessions")}
        self.assertIn("rep_scores_version", cols)

    def test_destructive_sql_refused_and_not_recorded(self):
        def drop(ops):
            ops.execute("ALTER TABLE sessions DROP COLUMN id")
        with self.assertRaises(runner.MigrationError):
            runner.upgrade(self.engine, [runner.Migration("m0003_drop", 3, "bad", drop)])
        self.assertEqual(runner.applied_ids(self.engine), [])
        self.assertTrue(inspect(self.engine).has_table("sessions"))

    def test_failed_migration_not_recorded(self):
        def boom(ops):
            raise RuntimeError("boom")
        with self.assertRaises(RuntimeError):
            runner.upgrade(self.engine, [runner.Migration("m0004_boom", 4, "boom", boom)])
        self.assertEqual(runner.applied_ids(self.engine), [])

    def test_bad_identifier_refused(self):
        def evil(ops):
            ops.add_column("sessions; --", "x", "INTEGER")
        with self.assertRaises(runner.MigrationError):
            runner.upgrade(self.engine, [runner.Migration("m0005_evil", 5, "evil", evil)])


if __name__ == "__main__":
    unittest.main()
