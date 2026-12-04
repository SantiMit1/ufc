"""Loader for the locally scraped upcoming-event file.

``upcoming_event.json`` is written by the scraper and describes the next UFC
card (fights without results). The file is cached by mtime and re-read only
when it changes.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

_LOCK = threading.Lock()
# path -> ((mtime_ns, size), payload)
_CACHE: dict[str, tuple[tuple[int, int], dict | None]] = {}


def load_upcoming_event(path: Path | str) -> dict | None:
    """Return the parsed upcoming event, or ``None`` if missing/invalid."""
    file_path = Path(path)
    try:
        stat = file_path.stat()
    except OSError:
        return None

    key = str(file_path.absolute())
    signature = (stat.st_mtime_ns, stat.st_size)
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None and cached[0] == signature:
            return cached[1]

    try:
        with open(file_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        payload = None
    if not isinstance(payload, dict):
        payload = None

    with _LOCK:
        _CACHE[key] = (signature, payload)
    return payload
