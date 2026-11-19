"""Moved to db/database.py. This shim keeps every existing `import database` /
`from database import ...` working: it IS that module (same engine, Base, globals)."""
import sys

from db import database as _impl

sys.modules[__name__] = _impl
