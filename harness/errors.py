"""Harness-level errors that map to HTTP status codes."""

from __future__ import annotations


class HarnessError(Exception):
    status = 500
    code = "INTERNAL_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(HarnessError):
    status = 404
    code = "NOT_FOUND"


class ConflictError(HarnessError):
    status = 409
    code = "CONFLICT"


class ValidationError(HarnessError):
    status = 400
    code = "VALIDATION_ERROR"


class CapacityError(HarnessError):
    status = 503
    code = "CAPACITY"
