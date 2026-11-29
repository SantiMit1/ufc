"""Elo rankings by division and pound-for-pound.

Division assignment follows the request: the category of a fighter's most
recent fight. When that category is not a standard division (catch weight,
open weight, super heavyweight) the most recent standard category is used.
Gender is inferred from women's divisions because the scraped data does not
store it explicitly.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from config import WEIGHT_CLASSES

STANDARD_DIVISIONS = [c for c in WEIGHT_CLASSES if c != "Catch Weight"]
_STANDARD_SET = set(STANDARD_DIVISIONS)
_WOMENS_PREFIX = "Women's"


def build_fighter_meta(fights: list) -> dict[str, dict]:
    """Return per-fighter last-fight/division/gender metadata (all history)."""
    meta: dict[str, dict] = {}
    for fight in fights:
        date = fight.get("event_date") or ""
        category = (fight.get("category") or "").strip()
        for name in (fight.get("fighter_1"), fight.get("fighter_2")):
            if not name:
                continue
            entry = meta.setdefault(name, {
                "first_date": date,
                "last_date": "",
                "last_category": "",
                "last_standard_date": "",
                "last_standard_category": "",
                "is_woman": False,
                "fights": 0,
            })
            entry["fights"] += 1
            if date and date < entry["first_date"]:
                entry["first_date"] = date
            if date >= entry["last_date"]:
                entry["last_date"] = date
                entry["last_category"] = category
            if category in _STANDARD_SET and date >= entry["last_standard_date"]:
                entry["last_standard_date"] = date
                entry["last_standard_category"] = category
            if category.startswith(_WOMENS_PREFIX):
                entry["is_woman"] = True

    for entry in meta.values():
        category = entry["last_category"]
        if category in _STANDARD_SET:
            entry["division"] = category
        else:
            entry["division"] = entry["last_standard_category"] or None
        entry["gender"] = "women" if entry["is_woman"] else "men"
    return meta


def build_ranking_records(fighters_cache: dict, states: dict, meta: dict) -> list[dict]:
    """Build the full (unfiltered) ranking pool from current fighter states."""
    records: list[dict] = []
    for name, state in states.items():
        info = meta.get(name)
        if info is None:
            continue
        last_date = info.get("last_date") or ""
        if not last_date:
            continue
        records.append({
            "name": name,
            "elo": round(float(state.get("elo", 0.0)), 2),
            "wins": int(state.get("wins", 0)),
            "losses": int(state.get("losses", 0)),
            "draws": int(state.get("draws", 0)),
            "no_contests": int(state.get("no_contests", 0)),
            "total_fights": int(state.get("total_fights", 0)),
            "last_fight_date": last_date,
            "last_fight_category": info.get("last_category") or "",
            "division": info.get("division"),
            "gender": info.get("gender", "men"),
            "in_cache": name in fighters_cache,
        })
    records.sort(key=lambda r: (-r["elo"], r["last_fight_date"], r["name"].lower()))
    return records


def _record_string(entry: dict) -> str:
    base = f"{entry['wins']}-{entry['losses']}-{entry['draws']}"
    if entry.get("no_contests"):
        base += f" ({entry['no_contests']} NC)"
    return base


def _cutoff_date(window_years: float | None, today: datetime) -> str | None:
    if window_years is None:
        return None
    return (today - timedelta(days=round(window_years * 365.25))).strftime("%Y-%m-%d")


def _rank(entries: list[dict]) -> list[dict]:
    out = []
    for i, entry in enumerate(entries, 1):
        out.append({**entry, "rank": i, "record": _record_string(entry)})
    return out


def rankings_payload(
    records: list[dict],
    *,
    gender: str = "all",
    window_years: float | None = 2,
    min_fights: int = 3,
    today: datetime | None = None,
) -> dict:
    """Filter the ranking pool and return divisions + pound-for-pound groups."""
    now = today or datetime.now()
    cutoff = _cutoff_date(window_years, now)

    eligible = []
    for entry in records:
        if entry["total_fights"] < min_fights:
            continue
        if not entry.get("division"):
            continue
        if cutoff is not None and entry["last_fight_date"] < cutoff:
            continue
        if gender != "all" and entry["gender"] != gender:
            continue
        eligible.append(entry)

    eligible.sort(key=lambda r: (-r["elo"], r["last_fight_date"], r["name"].lower()))

    divisions = []
    for division in STANDARD_DIVISIONS:
        entries = [e for e in eligible if e["division"] == division]
        if entries:
            divisions.append({"name": division, "entries": _rank(entries[:25])})

    p4p_men = [e for e in eligible if e["gender"] == "men"][:25]
    p4p_women = [e for e in eligible if e["gender"] == "women"][:25]

    return {
        "generated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "window_years": window_years,
        "min_fights": min_fights,
        "gender": gender,
        "counts": {
            "eligible": len(eligible),
            "men": sum(1 for e in eligible if e["gender"] == "men"),
            "women": sum(1 for e in eligible if e["gender"] == "women"),
        },
        "divisions": divisions,
        "p4p": {
            "men": _rank(p4p_men),
            "women": _rank(p4p_women),
        },
    }
