"""Verify all RSS feeds in configs/rss_feeds.yaml for liveness and pagination support."""

from __future__ import annotations

import concurrent.futures
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import feedparser
import requests
import yaml

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}


def build_paged_url(url: str, page: int) -> str:
    parsed = urlparse(url)
    params = dict(parse_qsl(parsed.query))
    params["paged"] = str(page)
    return urlunparse(parsed._replace(query=urlencode(params)))


def check_feed(category: str, feed: dict) -> dict:
    url = feed["url"]
    name = feed["name"]
    result = {
        "category": category,
        "name": name,
        "url": url,
        "ok": False,
        "entries": 0,
        "paged_ok": False,
        "error": None,
    }
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            result["error"] = f"HTTP {resp.status_code}"
            return result
        parsed = feedparser.parse(resp.content)
        entries = parsed.entries or []
        if not entries:
            result["error"] = "0 entries"
            return result
        result["ok"] = True
        result["entries"] = len(entries)

        if feed.get("supports_pagination"):
            p2_url = build_paged_url(url, 2)
            r2 = requests.get(p2_url, headers=HEADERS, timeout=10)
            if r2.status_code == 200:
                p2 = feedparser.parse(r2.content)
                p1_links = {e.get("link") for e in entries[:5]}
                p2_links = {e.get("link") for e in (p2.entries or [])[:5]}
                if p2_links and p2_links != p1_links:
                    result["paged_ok"] = True
    except Exception as exc:
        result["error"] = type(exc).__name__
    return result


def main() -> None:
    feeds_path = Path(__file__).resolve().parents[2] / "configs" / "rss_feeds.yaml"
    data = yaml.safe_load(feeds_path.read_text(encoding="utf-8"))
    tasks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
        for cat, feeds in data["categories"].items():
            for feed in feeds:
                tasks.append(pool.submit(check_feed, cat, feed))
        results = [t.result() for t in tasks]

    by_cat: dict[str, list[dict]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r)

    for cat, items in by_cat.items():
        ok_items = [x for x in items if x["ok"]]
        paged_items = [x for x in ok_items if x["paged_ok"]]
        print(f"\n=== {cat.upper()} ({len(ok_items)}/{len(items)} OK, {len(paged_items)} PAGINATED) ===")
        for x in items:
            tag = "OK" if x["ok"] else f"FAIL({x['error']})"
            pg = " [PAGED]" if x["paged_ok"] else ""
            print(f"  [{tag:14s}] {x['name']:26s} entries={x['entries']:3d}{pg}")


if __name__ == "__main__":
    main()
