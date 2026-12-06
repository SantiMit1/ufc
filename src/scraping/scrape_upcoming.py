"""Scrape the next scheduled UFC event (fights without results).

The next event is read from the completed-events listing: ufcstats appends the
upcoming card as the newest row there, which is more reliable than the
``/upcoming`` page (which frequently times out). Fight pages carry no stats for
scheduled bouts, so only the event page and the fighters' profile pages are
fetched. Output is a standalone ``data/upcoming_event.json`` consumed by the
CLI/workflow; ``fights.json`` and ``events_index.json`` are never modified.
"""
import argparse
import asyncio
import json
import sys
from datetime import date, datetime
from pathlib import Path

from playwright.async_api import async_playwright

try:
    from scraping import scrape_ufc
    from scraping.build_events_index import EVENTS_URL, parse_events
except ImportError:  # running as a script: python src/scraping/scrape_upcoming.py
    import scrape_ufc
    from build_events_index import EVENTS_URL, parse_events

try:
    from config import BASE_DIR, FIGHTERS_CACHE_PATH
except ImportError:  # running as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from config import BASE_DIR, FIGHTERS_CACHE_PATH

UPCOMING_PATH = BASE_DIR / "data" / "upcoming_event.json"

# Same UA as scrape_ufc.main so ufcstats serves the same markup.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _save_payload(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _clean_fight(fight: dict) -> dict:
    """Keep the public fight shape; no ``*_url`` keys, no result fields."""
    return {
        "fighter_1": fight.get("fighter_1", ""),
        "fighter_2": fight.get("fighter_2", ""),
        "category": fight.get("category", ""),
        "event_name": fight.get("event_name", ""),
        "event_date": fight.get("event_date", ""),
        "winner": None,
        "method": fight.get("method") or "",
        "round": fight.get("round"),
        "time": fight.get("time") or "",
        "referee": fight.get("referee"),
    }


def _load_cache(cache_path: Path) -> dict:
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        return {}
    if not content.strip():
        return {}
    try:
        cache = json.loads(content)
    except json.JSONDecodeError as exc:
        print(f"[WARN] fighters cache at {cache_path} is corrupt ({exc}); using empty cache")
        return {}
    return cache if isinstance(cache, dict) else {}


async def _fetch_listing(context, events_url, attempts=3):
    """Fetch the events listing, retrying past the anti-bot challenge.

    ufcstats may serve a JS challenge ("Checking your browser…") that yields a
    tiny page with no table rows. Reuses ``scrape_ufc.fetch_page`` (the same
    path all other scrapes use) so the challenge cookies stick to ``context``.
    """
    for attempt in range(1, attempts + 1):
        try:
            html = await scrape_ufc.fetch_page(context, events_url, "events-list")
        except Exception as e:
            html = None
            print(f"[WARN] events-list attempt {attempt}/{attempts}: {e}")
        if html and len(html) > 1000:
            try:
                events = parse_events(html, include_future=True)
            except Exception:
                events = []
            if events:
                return html
        if attempt < attempts:
            print(f"[WARN] events-list attempt {attempt}/{attempts} empty; retrying")
            await asyncio.sleep(2 * attempt)
    return None


async def run(upcoming_path, cache_path, events_url=EVENTS_URL) -> int:
    upcoming_path = Path(upcoming_path)
    cache_path = Path(cache_path)

    cache = _load_cache(cache_path)

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(user_agent=USER_AGENT)
            try:
                html = await _fetch_listing(context, events_url)
                if not html:
                    # Do not clobber the last good payload with an empty one.
                    print(f"[WARN] Could not list events at {events_url}")
                    return 1

                events = parse_events(html, include_future=True)
                today = date.today().isoformat()
                candidates = sorted(
                    (e for e in events if e.get("date") and e["date"] >= today),
                    key=lambda e: e["date"],
                )[:3]

                event = None
                event_fights = []
                for candidate in candidates:
                    page_html = await scrape_ufc.fetch_page(
                        context, candidate["url"], candidate["name"]
                    )
                    if not page_html or len(page_html) < 1000:
                        print(f"[WARN] Failed to fetch event page for {candidate['name']}")
                        continue

                    fights = scrape_ufc.parse_event_page(
                        page_html, candidate["name"], candidate["date"]
                    )
                    if not fights:
                        print(f"[WARN] No fights found for {candidate['name']}")
                        continue

                    if any(f.get("winner") is not None for f in fights):
                        print(f"Skipping event with results: {candidate['name']} ({candidate['date']})")
                        continue

                    event = candidate
                    event_fights = fights
                    break

                if event is None:
                    print("[WARN] No scheduled event found in the completed listing; keeping the previous file")
                    return 1

                print(f"Next event: {event['name']} ({event['date']})")
                print(f"Found {len(event_fights)} scheduled fights")

                clean_fights = []
                for fight in event_fights:
                    for fname, furl in (
                        (fight["fighter_1"], fight["fighter_1_url"]),
                        (fight["fighter_2"], fight["fighter_2_url"]),
                    ):
                        if fname and fname not in cache:
                            try:
                                await scrape_ufc.get_fighter_info(
                                    context, fname, furl, cache, debut_date=fight["event_date"]
                                )
                            except Exception as e:
                                print(f"  [WARN] Could not fetch fighter {fname}: {e}")
                    # No fight page: scheduled bouts have no stats yet.
                    scrape_ufc.enrich_fight_with_fighter_data(fight, cache)
                    clean_fights.append(_clean_fight(fight))
            finally:
                await context.close()
                await browser.close()
    except Exception as e:
        print(f"[WARN] Could not scrape upcoming event: {e}")
        return 1

    # Drop placeholder entries left by failed fighter fetches so they are not
    # persisted forever as ``{"debut_date": ...}``.
    for name in [
        name
        for name, info in cache.items()
        if isinstance(info, dict) and list(info.keys()) == ["debut_date"]
    ]:
        del cache[name]

    scrape_ufc.save_json(str(cache_path), cache)

    payload = {
        "event_name": event["name"],
        "event_date": event["date"],
        "url": event["url"],
        "scraped_at": _now_iso(),
        "fights": clean_fights,
    }
    _save_payload(upcoming_path, payload)

    print(f"Saved {len(clean_fights)} fights for {event['name']} to {upcoming_path}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Scrape the next scheduled UFC event (fights without results)"
    )
    parser.add_argument("--upcoming-path", default=str(UPCOMING_PATH))
    parser.add_argument("--cache-path", default=str(FIGHTERS_CACHE_PATH))
    args = parser.parse_args(argv)
    try:
        return asyncio.run(run(args.upcoming_path, args.cache_path))
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
