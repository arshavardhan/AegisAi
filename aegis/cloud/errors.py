"""Errors that become HTTP responses."""

from __future__ import annotations


class ApiError(Exception):
    """An expected failure with a message that is safe to show clients."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers
