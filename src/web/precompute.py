"""Offline precomputation of lightweight static JSON for the web API.

Run by the weekly data workflow (``ufc data precompute-web``). Writes
``events.json``, ``rankings.json`` and ``next_event.json`` so the API can answer
common endpoints without loading pandas, the model or ``web.service``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import joblib

from config import (
    FEATURE_COLS_PATH,
    FIGHTERS_CACHE_PATH,
    FIGHTS_PATH,
    MODEL_PATH,
)
from fighter_engine import build_fighter_states
from stats_utils import load_fighter_cache, load_fights
from web.event_history import compute_event_predictions
from web.event_index import build_event_index
from web.rankings import (
    build_fighter_meta,
    build_ranking_records,
    rankings_payload,
)
from web.upcoming import load_upcoming_event

_RANKING_GENDERS = ("all", "men", "women")
_RANKING_WINDOWS = ("1", "2", "3", "5", "all")
_RANKING_MIN_FIGHTS = 3


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def run(
    fights_path,
    cache_path,
    model_path,
    features_path,
    upcoming_path,
    out_dir,
) -> dict:
    started = time.monotonic()
    fights_path = Path(fights_path)
    cache_path = Path(cache_path)
    model_path = Path(model_path)
    features_path = Path(features_path)
    upcoming_path = Path(upcoming_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fights = load_fights(fights_path)
    cache = load_fighter_cache(cache_path)
    model = joblib.load(model_path)
    feature_meta = joblib.load(features_path)

    # 1. Event index
    events = build_event_index(fights, fights_path.parent / "events_index.json")
    _write_json(out_dir / "events.json", events)

    # 2. Rankings
    states = build_fighter_states(fights, cache)
    meta = build_fighter_meta(fights)
    records = build_ranking_records(cache, states, meta)
    now = datetime.now()
    combos = {}
    for gender in _RANKING_GENDERS:
        for window in _RANKING_WINDOWS:
            window_years = None if window == "all" else float(window)
            combos[f"{gender}|{window}|{_RANKING_MIN_FIGHTS}"] = rankings_payload(
                records,
                gender=gender,
                window_years=window_years,
                min_fights=_RANKING_MIN_FIGHTS,
                today=now,
            )
    rankings_doc = {
        "generated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "combos": combos,
    }
    _write_json(out_dir / "rankings.json", rankings_doc)

    # 3. Next event
    upcoming = load_upcoming_event(upcoming_path)
    upcoming_fights = (upcoming or {}).get("fights") or []
    event_date = (upcoming or {}).get("event_date") or ""
    if upcoming_fights and event_date:
        event_name = upcoming.get("event_name") or ""
        result = compute_event_predictions(
            fights,
            cache,
            model,
            feature_meta,
            event_name,
            event_date,
            event_fights=upcoming_fights,
        )
        next_payload = {
            "available": True,
            "event": result["event"],
            "date": result["date"],
            "scraped_at": upcoming.get("scraped_at"),
            "n_fights": result["n_fights"],
            "predictions": result["predictions"],
            "skipped": result["skipped"],
        }
        next_available = True
    else:
        next_payload = {
            "available": False,
            "reason": "Todavía no hay un evento próximo scrapeado.",
        }
        next_available = False
    _write_json(out_dir / "next_event.json", next_payload)

    elapsed = time.monotonic() - started
    summary = {
        "events": len(events),
        "rankings_combos": len(combos),
        "next_event_available": next_available,
        "elapsed": round(elapsed, 2),
    }
    print(
        f"[precompute] events={summary['events']} "
        f"rankings_combos={summary['rankings_combos']} "
        f"next_event={summary['next_event_available']} "
        f"elapsed={summary['elapsed']:.1f}s"
    )
    return summary


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Precompute lightweight web static data")
    parser.add_argument("--data-dir", default=None, help="base data directory (default: data/)")
    parser.add_argument("--model", default=None, help="path to model .pkl")
    parser.add_argument("--features", default=None, help="path to features meta .pkl")
    parser.add_argument("--out-dir", default=None, help="output directory (default: data/web_static)")
    args = parser.parse_args(argv)

    if args.data_dir:
        data_dir = Path(args.data_dir)
        fights_path = data_dir / "fights.json"
        cache_path = data_dir / "fighters_cache.json"
    else:
        fights_path = Path(FIGHTS_PATH)
        cache_path = Path(FIGHTERS_CACHE_PATH)

    model_path = Path(args.model) if args.model else Path(MODEL_PATH)
    features_path = Path(args.features) if args.features else Path(FEATURE_COLS_PATH)
    upcoming_path = cache_path.parent / "upcoming_event.json"
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else cache_path.parent / "web_static"
    )
    return run(
        fights_path,
        cache_path,
        model_path,
        features_path,
        upcoming_path,
        out_dir,
    )


if __name__ == "__main__":
    main()
