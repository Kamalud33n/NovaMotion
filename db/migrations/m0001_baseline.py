"""Baseline marker: the schema exactly as db.models + database._auto_sync_mysql_columns
create it (November 2026). Changes nothing; later migrations build on it."""
DESCRIPTION = "Baseline (existing schema, no changes)"


def upgrade(ops) -> None:
    pass
