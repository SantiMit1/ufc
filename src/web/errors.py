"""Domain exceptions shared by the web service and app (lightweight module)."""
from __future__ import annotations


class NotFoundError(Exception):
    def __init__(self, message: str, suggestions: list[str] | None = None):
        super().__init__(message)
        self.message = message
        self.suggestions = suggestions or []


class ValidationError(Exception):
    pass


class ModelLoadError(Exception):
    pass


class ConflictError(Exception):
    def __init__(self, message: str, matches: list[dict] | None = None):
        super().__init__(message)
        self.message = message
        self.matches = matches or []
