"""Tiny additive-only migration runner (no Alembic).

Applied migrations are recorded in the `schema_migrations` table. Each migration runs
in its own transaction and is recorded only after it succeeds. Note: MySQL commits DDL
implicitly, so a migration that fails half-way must be written to be re-runnable
(AdditiveOps.add_column / create_index skip what already exists).

The engine is passed in, so tests use SQLite and nothing here connects at import time.
"""
import importlib
import pkgutil
import re
from dataclasses import dataclass
from types import ModuleType
from typing import Callable, List, Optional

from sqlalchemy import Column, DateTime, MetaData, String, Table, func, inspect, select, text
from sqlalchemy.engine import Connection, Engine

import db.migrations as _pkg

_NAME = re.compile(r"^m(\d{4})_[a-z0-9_]+$")
_FORBIDDEN = re.compile(r"\b(DROP|TRUNCATE|DELETE|RENAME)\b", re.IGNORECASE)
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

_meta = MetaData()
schema_migrations = Table(
    "schema_migrations", _meta,
    Column("id", String(64), primary_key=True),
    Column("description", String(255), nullable=False),
    Column("applied_at", DateTime, nullable=False, server_default=func.now()),
)


class MigrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Migration:
    id: str
    number: int
    description: str
    upgrade: Callable[["AdditiveOps"], None]


def _ident(name: str) -> str:
    if not _IDENT.match(name):
        raise MigrationError(f"bad identifier {name!r}")
    return name


class AdditiveOps:
    """The only handle a migration gets. Refuses destructive SQL."""

    def __init__(self, conn: Connection):
        self.conn = conn

    def execute(self, sql: str, **params):
        if _FORBIDDEN.search(sql):
            raise MigrationError(f"migrations are additive-only; refused: {sql.strip()[:80]}")
        return self.conn.execute(text(sql), params)

    def has_table(self, table: str) -> bool:
        return inspect(self.conn).has_table(table)

    def has_column(self, table: str, column: str) -> bool:
        return any(c["name"] == column for c in inspect(self.conn).get_columns(table))

    def add_column(self, table: str, column: str, ddl_type: str) -> bool:
        """ALTER TABLE ... ADD COLUMN, skipped if the column exists. Returns True if added."""
        table, column = _ident(table), _ident(column)
        if self.has_column(table, column):
            return False
        self.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}")
        return True

    def create_index(self, name: str, table: str, columns: List[str]) -> bool:
        name, table = _ident(name), _ident(table)
        cols = ", ".join(_ident(c) for c in columns)
        if any(ix["name"] == name for ix in inspect(self.conn).get_indexes(table)):
            return False
        self.execute(f"CREATE INDEX {name} ON {table} ({cols})")
        return True


def discover(package: ModuleType = _pkg) -> List[Migration]:
    found: List[Migration] = []
    seen = {}
    for info in pkgutil.iter_modules(package.__path__):
        m = _NAME.match(info.name)
        if not m:
            continue
        number = int(m.group(1))
        if number in seen:
            raise MigrationError(f"duplicate migration number {number}: {seen[number]} and {info.name}")
        seen[number] = info.name
        mod = importlib.import_module(f"{package.__name__}.{info.name}")
        if not callable(getattr(mod, "upgrade", None)) or not isinstance(getattr(mod, "DESCRIPTION", None), str):
            raise MigrationError(f"{info.name}: needs DESCRIPTION (str) and upgrade(ops)")
        found.append(Migration(info.name, number, mod.DESCRIPTION, mod.upgrade))
    found.sort(key=lambda mg: mg.number)
    return found


def applied_ids(engine: Engine) -> List[str]:
    _meta.create_all(engine, tables=[schema_migrations])
    with engine.connect() as conn:
        return [row[0] for row in conn.execute(select(schema_migrations.c.id))]


def pending(engine: Engine, migrations: Optional[List[Migration]] = None) -> List[Migration]:
    done = set(applied_ids(engine))
    return [m for m in (migrations if migrations is not None else discover()) if m.id not in done]


def upgrade(engine: Engine, migrations: Optional[List[Migration]] = None,
            dry_run: bool = False) -> List[str]:
    """Apply every pending migration in order. Returns the ids applied (or that would be)."""
    todo = pending(engine, migrations)
    if dry_run:
        return [m.id for m in todo]
    applied = []
    for mig in todo:
        with engine.begin() as conn:
            mig.upgrade(AdditiveOps(conn))
            conn.execute(schema_migrations.insert().values(id=mig.id, description=mig.description[:255]))
        applied.append(mig.id)
    return applied
