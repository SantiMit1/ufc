"""Lightweight event index helpers (stdlib only).

Builds the event listing from scraped fights + events_index.json and filters it
for the API. Kept free of pandas/numpy so it can be shared by the offline
precompute step and the web app without heavy imports.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def build_event_index(fights, index_path, today=None) -> list[dict]:
    events: dict[tuple[str, str], dict] = {}
    for fight in fights:
        name = fight.get("event_name") or ""
        date = fight.get("event_date") or ""
        if not name or not date:
            continue
        entry = events.setdefault((name, date), {
            "event_name": name,
            "date": date,
            "n_fights": 0,
            "n_results": 0,
            "in_index": False,
            "scrapped": True,
        })
        entry["n_fights"] += 1
        if fight.get("winner") in (fight.get("fighter_1"), fight.get("fighter_2")):
            entry["n_results"] += 1

    index_path = Path(index_path)
    if index_path.exists():
        try:
            with open(index_path, "r", encoding="utf-8") as fh:
                index_events = json.load(fh)
        except Exception:
            index_events = []
        for item in index_events:
            name = item.get("name") or ""
            date = item.get("date") or ""
            if not name or not date:
                continue
            entry = events.setdefault((name, date), {
                "event_name": name,
                "date": date,
                "n_fights": 0,
                "n_results": 0,
                "in_index": True,
                "scrapped": bool(item.get("scrapped")),
            })
            entry["in_index"] = True
            entry["scrapped"] = bool(item.get("scrapped"))

    today_str = today or datetime.now().strftime("%Y-%m-%d")
    items = list(events.values())
    for entry in items:
        entry["status"] = "upcoming" if entry["date"] >= today_str else "past"
        entry["predictable"] = entry["n_fights"] > 0
    items.sort(key=lambda e: (e["date"], e["event_name"]), reverse=True)
    return items


def filter_events(items, query: str = "", limit: int = 100, offset: int = 0,
                  history: bool = False) -> dict:
    q = (query or "").strip().lower()
    filtered = items
    if history:
        filtered = [e for e in filtered if e["status"] == "past" and e["n_results"] > 0]
    else:
        filtered = [e for e in filtered if e["predictable"]]
    if q:
        filtered = [e for e in filtered if q in e["event_name"].lower()]
    total = len(filtered)
    page = filtered[offset:offset + limit]
    return {"total": total, "items": page}
