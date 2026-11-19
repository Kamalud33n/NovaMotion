"""Numbered schema migrations: m0001_*.py, m0002_*.py, ... Each module defines
DESCRIPTION (str) and upgrade(ops) where ops is runner.AdditiveOps.
Rule: additive only - never drop, truncate, delete or rename existing data."""
