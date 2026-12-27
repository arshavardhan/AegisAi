"""Run the REST API: ``python -m aegis.api``.

Configured by HOST, PORT, WORKERS and the AEGIS_* environment variables.
"""

from __future__ import annotations

import copy
import os

import uvicorn
from uvicorn.config import LOGGING_CONFIG


def serve(app: str, factory: bool = False) -> None:
    """Serve an application with the settings of the environment."""
    # Passed to uvicorn so that every worker process logs the same way.
    log_config = copy.deepcopy(LOGGING_CONFIG)
    log_config["formatters"]["aegis"] = {
        "format": "%(asctime)s %(levelname)s %(name)s %(message)s"
    }
    log_config["handlers"]["aegis"] = {
        "class": "logging.StreamHandler",
        "formatter": "aegis",
        "stream": "ext://sys.stdout",
    }
    log_config["loggers"]["aegis"] = {
        "handlers": ["aegis"],
        "level": os.getenv("AEGIS_LOG_LEVEL", "INFO").upper(),
        "propagate": False,
    }

    uvicorn.run(
        app,
        factory=factory,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        workers=int(os.getenv("WORKERS", "1")),
        log_config=log_config,
        access_log=False,  # aegis.api logs each request with its ID
    )


if __name__ == "__main__":
    serve("aegis.api.app:app")
