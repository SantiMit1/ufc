import asyncio
import json
import re
from datetime import date, datetime
from urllib.parse import urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup
from playwright.async_api import async_playwright

EVENTS_URL = "http://ufcstats.com/statistics/events/completed?page=all"
UPCOMING_EVENTS_URL = "http://ufcstats.com/statistics/events/upcoming"
OUTPUT_PATH = "data/events_index.json"


def canonical_event_url(href: str) -> str:
    """Normalize an event href to its canonical absolute http(s) URL.

    ufcstats switched from absolute to relative event hrefs, which used to
    duplicate the index. Always derive the absolute form from ``EVENTS_URL``,
    drop query/fragment and collapse repeated slashes. The ufcstats host is
    normalized to ``ufcstats.com``; other hosts are left untouched because this
    helper is also used for fight/fighter pages. Idempotent.
    """
    if not href or not href.strip():
        return ""

    href = href.strip()
    # Bare relative paths (e.g. "event-details/x") would otherwise be resolved
    # against the listing path ("/statistics/events/completed?page=all") and
    # silently 404. Anchor them at the site root instead. Any absolute URL with
    # a scheme (case-insensitive, e.g. "HTTP://...") must be left alone.
    if not href.startswith("/") and not re.match(r"^[a-z][a-z0-9+.-]*://", href, re.IGNORECASE):
        href = "/" + href

    joined = urljoin(EVENTS_URL, href)
    parts = urlsplit(joined)
    path = "/" + "/".join(segment for segment in parts.path.split("/") if segment)
    scheme = urlsplit(EVENTS_URL).scheme
    netloc = parts.netloc.lower()
    if netloc in ("ufcstats.com", "www.ufcstats.com"):
        netloc = "ufcstats.com"
    return urlunsplit((scheme, netloc, path, "", ""))


def merge_events(existing: list[dict], scraped: list[dict]) -> list[dict]:
    """Merge index entries, reconciling duplicates by canonical URL.

    Collapsed duplicates OR their ``scrapped`` flag so progress is never lost.
    Site entries win on ``name``/``date`` (ufcstats may correct them) while
    ``scrapped`` stays OR'ed; they are only appended when their canonical URL
    is not already present.
    """
    merged: dict[str, dict] = {}

    for ev in existing:
        key = canonical_event_url(ev.get("url", ""))
        if not key:
            continue
        if key in merged:
            merged[key]["scrapped"] = bool(merged[key].get("scrapped") or ev.get("scrapped"))
        else:
            merged[key] = {**ev, "url": key, "scrapped": bool(ev.get("scrapped", False))}

    for ev in scraped:
        key = canonical_event_url(ev.get("url", ""))
        if not key:
            continue
        if key in merged:
            if ev.get("name"):
                merged[key]["name"] = ev["name"]
            if ev.get("date"):
                merged[key]["date"] = ev["date"]
            merged[key]["scrapped"] = bool(merged[key].get("scrapped") or ev.get("scrapped"))
            continue
        merged[key] = {**ev, "url": key, "scrapped": bool(ev.get("scrapped", False))}

    return sorted(merged.values(), key=lambda e: e.get("date") or "")


async def fetch_page(url: str) -> str:
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        await page.goto(url, wait_until="networkidle")
        content = await page.content()
        await browser.close()
    return content


def parse_events(html: str, include_future: bool = False) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")

    events = []
    for row in soup.select("table tbody tr"):
        tds = row.find_all("td")
        if len(tds) < 2:
            continue

        link = row.find("a")
        if not link or not link.get("href"):
            continue

        name = link.get_text(strip=True)
        url = canonical_event_url(link["href"])

        td0_text = tds[0].get_text(strip=True)
        date_str = td0_text.replace(name, "", 1).strip()

        try:
            dt = datetime.strptime(date_str, "%B %d, %Y")
        except ValueError:
            # Empty/placeholder dates (e.g. unscheduled cards) are skipped.
            continue

        if not include_future and dt.date() > date.today():
            continue

        events.append({
            "name": name,
            "date": dt.strftime("%Y-%m-%d"),
            "url": url,
            "scrapped": False,
        })

    events.sort(key=lambda e: e["date"])
    return events


def main():
    existing = []
    try:
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            existing = json.load(f)
    except FileNotFoundError:
        pass

    existing_keys = {canonical_event_url(ev.get("url", "")) for ev in existing}

    html = asyncio.run(fetch_page(EVENTS_URL))
    events = parse_events(html)

    merged = merge_events(existing, events)
    new_count = len(merged) - len(existing_keys - {""})

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"Index saved to {OUTPUT_PATH} with {len(merged)} events ({new_count} new)")


if __name__ == "__main__":
    main()
