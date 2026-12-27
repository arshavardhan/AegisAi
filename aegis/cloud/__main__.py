"""Run AegisAI Cloud: ``python -m aegis.cloud``."""

from __future__ import annotations

from aegis.api.__main__ import serve

if __name__ == "__main__":
    serve("aegis.cloud.app:create_app", factory=True)
