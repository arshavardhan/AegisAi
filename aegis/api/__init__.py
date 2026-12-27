"""
AegisAI REST API package.

``app`` is imported on first use: importing it reads the environment and
loads the configured model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aegis.api.app import create_app, set_active_model

__all__ = [
    "create_app",
    "set_active_model",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from aegis.api import app as app_module

    return getattr(app_module, name)
