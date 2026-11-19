"""Moved to db/models.py. This shim keeps every existing `import models` /
`from models import ...` working: it IS that module (same classes, same metadata)."""
import sys

from db import models as _impl

sys.modules[__name__] = _impl
