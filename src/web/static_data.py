"""Read precomputed JSON artifacts from data/web_static (lightweight).

Offline precompute writes static JSON for events, rankings and the next event
so the API can serve them without loading pandas, the model or ``web.service``.
Files are cached by (mtime_ns, size) and re-read only when they change.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

try:
    from config import BASE_DIR
except ImportError:  # running without an editable install
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from config import BASE_DIR

from web.event_index import filter_events

_LOCK = threading.Lock()
# path -> ((mtime_ns, size), payload)
_CACHE: dict[str, tuple[tuple[int, int], object]] = {}


def _static_dir() -> Path:
    value = os.environ.get("UFC_WEB_STATIC_DIR")
    if value:
        return Path(value)
    return Path(BASE_DIR) / "data" / "web_static"


def _load_json(path: Path):
    """Return parsed JSON or ``None`` if missing/invalid, cached by stat."""
    try:
        stat = path.stat()
    except OSError:
        return None

    key = str(path.absolute())
    signature = (stat.st_mtime_ns, stat.st_size)
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None and cached[0] == signature:
            return cached[1]

    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        payload = None

    with _LOCK:
        _CACHE[key] = (signature, payload)
    return payload


def events_list(query: str = "", limit: int = 100, offset: int = 0,
                history: bool = False) -> dict | None:
    payload = _load_json(_static_dir() / "events.json")
    if not isinstance(payload, list):
        return None
    return filter_events(payload, query, limit, offset, history=history)


def next_event() -> dict | None:
    payload = _load_json(_static_dir() / "next_event.json")
    return payload if isinstance(payload, dict) else None


def rankings(gender: str, window: str, min_fights: int) -> dict | None:
    payload = _load_json(_static_dir() / "rankings.json")
    if not isinstance(payload, dict):
        return None
    combos = payload.get("combos")
    if not isinstance(combos, dict):
        return None
    result = combos.get(f"{gender}|{window}|{min_fights}")
    return result if isinstance(result, dict) else None
