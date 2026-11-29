"""Case-insensitive canonicalization helpers shared by the CLI and the web app."""
from __future__ import annotations

from difflib import get_close_matches

from config import WEIGHT_CLASSES


def canonical_weight_class(cat: str | None) -> str | None:
    """Map a free-form weight class to its canonical ``WEIGHT_CLASSES`` entry."""
    if cat is None:
        return None
    s = cat.strip()
    if not s:
        return cat
    low = s.lower()
    mapping = {c.lower(): c for c in WEIGHT_CLASSES}
    norm = low.replace(" ", "").replace("-", "").replace("_", "")
    for key, value in mapping.items():
        if key.replace(" ", "").replace("-", "") == norm:
            return value
    return mapping.get(low, s)


def canonical_fighter(name: str, cache: dict, states: dict | None = None) -> str:
    """Return the canonical fighter name (case-insensitive exact match)."""
    s = name.strip()
    if not s:
        return name
    if s in cache or (states is not None and s in states):
        return s
    all_names = set(cache.keys())
    if states is not None:
        all_names.update(states.keys())
    lower_map = {n.lower(): n for n in all_names}
    return lower_map.get(s.lower(), s)


def fighter_suggestions(name: str, names: list[str], limit: int = 5) -> list[str]:
    """Return close/partial matches for an unknown fighter name."""
    if not name:
        return []
    q = name.strip().lower()
    partial = [n for n in names if q in n.lower()]
    partial.sort(key=lambda n: (not n.lower().startswith(q), len(n), n.lower()))
    if partial:
        return partial[:limit]
    return get_close_matches(name, names, n=limit, cutoff=0.6)
