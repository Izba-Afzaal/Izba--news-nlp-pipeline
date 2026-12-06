"""Step 1: Crash-Safe, Balanced 60K RSS Feed Scraper (100% CSV-based).

Features:
- Balanced round-robin collection across all 5 categories (12,000 each = 60,000)
- Paginated RSS harvesting (?paged=N) for deep historical archives
- Exact canonical URL resolution, full content, and complete metadata extraction
- Directly saves articles to data/raw/articles_raw.csv with crash-safe checkpoints
  (data/raw/checkpoints/feed_progress.json + seen_urls.csv) — no database used
- Automatic Step 1 Report generation in reports/step_01_scraping_report.md
"""

from __future__ import annotations

import concurrent.futures
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import feedparser
import requests
import yaml

from src.scraper.checkpoint_store import CSVCheckpointStore
from src.scraper.extractor import HEADERS, fetch_and_extract_article, validate_article
from src.utils.config import compute_config_hash, save_config_snapshot
from src.utils.logger import get_logger


def build_paged_feed_url(url: str, page: int) -> str:
    if page <= 1:
        return url
    parsed = urlparse(url)
    params = dict(parse_qsl(parsed.query))
    params["paged"] = str(page)
    return urlunparse(parsed._replace(query=urlencode(params)))


def is_internet_available(timeout: float = 3.0) -> bool:
    for host in ("1.1.1.1", "8.8.8.8"):
        try:
            with socket.create_connection((host, 53), timeout=timeout):
                return True
        except OSError:
            continue
    return False


class DomainRateLimiter:
    """Thread-safe polite per-domain delay to avoid rate limits / bans."""

    def __init__(self, min_delay_sec: float = 0.4) -> None:
        self.min_delay = min_delay_sec
        self._lock = threading.Lock()
        self._last_request: dict[str, float] = {}

    def wait(self, url: str) -> None:
        domain = urlparse(url).netloc.lower()
        with self._lock:
            now = time.monotonic()
            last = self._last_request.get(domain, 0.0)
            wait_time = self.min_delay - (now - last)
            if wait_time > 0:
                self._last_request[domain] = now + wait_time
            else:
                self._last_request[domain] = now
        if wait_time > 0:
            time.sleep(wait_time)


def write_step_01_report(
    report_path: Path,
    config: dict[str, Any],
    verify_stats: dict[str, Any],
    source_breakdown: list[tuple[str, str, int]],
    rejection_stats: list[tuple[str, int]],
    target_per_category: int,
    elapsed_sec: float,
    snapshot_path: Path,
) -> None:
    """Write/update Step 1 Scraping Report with full quality and balance verification."""
    cfg_hash = compute_config_hash(config)
    categories = config["scraper"]["categories"]
    cat_counts = verify_stats["category_counts"]
    total_rows = verify_stats["total_rows"]
    total_target = target_per_category * len(categories)
    is_complete = all(cat_counts.get(c, 0) >= target_per_category for c in categories)

    lines = [
        "# Step 1 Report: Balanced RSS News Scraping (CSV)",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Status:** `{'COMPLETE' if is_complete else 'IN PROGRESS (CHECKPOINTED)'}`",
        f"- **Config Hash:** `{cfg_hash}` | **Snapshot:** `{snapshot_path.name}`",
        f"- **Target:** `{total_target:,}` articles (`{len(categories)}` categories × `{target_per_category:,}` each)",
        f"- **Collected:** `{total_rows:,}` articles | **Session Elapsed:** `{elapsed_sec:.1f}s`",
        f"- **CSV Output:** `{config['scraper']['output_file']}`",
        f"- **Checkpoint Directory:** `{config['scraper']['checkpoint_dir']}`",
        "",
        "## 1. Category Balance Check",
        "",
        "| Category | Collected | Target | Progress |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat in categories:
        cnt = cat_counts.get(cat, 0)
        pct = (cnt / target_per_category * 100.0) if target_per_category else 0.0
        lines.append(f"| `{cat}` | {cnt:,} | {target_per_category:,} | {pct:.1f}% |")

    lines.extend(
        [
            "",
            "## 2. Data Integrity & Quality Verification",
            "",
            f"- **Duplicate URLs:** `{verify_stats['duplicate_urls']}` (must be `0`)",
            f"- **Duplicate Titles:** `{verify_stats['duplicate_titles']}` (must be `0`)",
            f"- **Null Counts (All Required Fields):** `{verify_stats['null_counts']}`",
            f"- **Avg Title Length:** `{verify_stats['avg_title_chars']}` chars",
            f"- **Avg Description Length:** `{verify_stats['avg_desc_chars']}` chars",
            f"- **Avg Full Content Length:** `{verify_stats['avg_content_words']}` words",
            "",
            "## 3. Sample Verifiable Exact URLs",
            "",
            "| Category | Source | Title | Exact URL |",
            "| --- | --- | --- | --- |",
        ]
    )
    for sample in verify_stats.get("sample_urls", []):
        safe_title = str(sample["title"]).replace("|", "-")[:80]
        lines.append(
            f"| `{sample['category']}` | {sample['source_name']} | {safe_title} | {sample['url']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Per-Source Breakdown",
            "",
            "| Category | Source | Articles |",
            "| --- | --- | ---: |",
        ]
    )
    for cat, src, cnt in source_breakdown:
        lines.append(f"| `{cat}` | {src} | {cnt:,} |")

    if rejection_stats:
        lines.extend(
            [
                "",
                "## 5. Top Filtering / Rejection Reasons (Quality Gate)",
                "",
                "| Status:Reason | Count |",
                "| --- | ---: |",
            ]
        )
        for reason, cnt in rejection_stats:
            lines.append(f"| `{reason}` | {cnt:,} |")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_scraper(
    config: dict[str, Any],
    root_dir: Path,
    limit_per_category: int | None = None,
) -> dict[str, Any]:
    """Run the balanced, resumable CSV RSS scraper."""
    scfg = config["scraper"]
    categories: list[str] = scfg["categories"]
    per_cat_target = int(limit_per_category or scfg["per_category_target"])
    validation_rules = scfg["validation"]

    logger = get_logger("scraper", log_dir=root_dir / config["paths"]["logs_dir"])
    snapshot_path = save_config_snapshot(config, step_name="step_01_scrape")

    feeds_path = root_dir / scfg["feeds_file"]
    feeds_cfg = yaml.safe_load(feeds_path.read_text(encoding="utf-8"))["categories"]

    output_csv = root_dir / scfg["output_file"]
    checkpoint_dir = root_dir / scfg["checkpoint_dir"]
    report_path = root_dir / config["paths"]["reports_dir"] / "step_01_scraping_report.md"

    store = CSVCheckpointStore(output_csv=output_csv, checkpoint_dir=checkpoint_dir)
    rate_limiter = DomainRateLimiter(min_delay_sec=float(scfg["per_domain_delay_sec"]))

    start_time = time.monotonic()
    last_report_total = sum(store.get_category_counts(categories).values())
    report_every = int(scfg["checkpoint_report_every"])

    feed_idx = {cat: 0 for cat in categories}

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(
        pool_connections=int(scfg["max_workers"]) * 2,
        pool_maxsize=int(scfg["max_workers"]) * 2,
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    logger.info(
        "Starting crash-safe CSV RSS scraper | target=%d/category (%d total) | resume_counts=%s",
        per_cat_target,
        per_cat_target * len(categories),
        store.get_category_counts(categories),
    )

    def process_candidate(cat: str, source_name: str, feed_url: str, entry: dict) -> tuple[bool, str]:
        rss_url = entry.get("link", "").strip()
        rate_limiter.wait(rss_url)
        record, status = fetch_and_extract_article(
            rss_entry=entry,
            category=cat,
            source_name=source_name,
            feed_url=feed_url,
            session=session,
            timeout_sec=int(scfg["request_timeout_sec"]),
            max_retries=int(scfg["max_retries"]),
            retry_backoff_sec=float(scfg["retry_backoff_sec"]),
            resolve_final_url=bool(validation_rules["resolve_final_url"]),
        )
        if record is None:
            store.mark_url_seen(rss_url, cat, "failed", status)
            return False, status

        valid, reason = validate_article(record, validation_rules)
        if not valid:
            store.mark_url_seen(rss_url, cat, "rejected", reason)
            return False, reason

        return store.insert_article(record, per_category_cap=per_cat_target)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(scfg["max_workers"])) as pool:
            while True:
                counts = store.get_category_counts(categories)
                pending_cats = [c for c in categories if counts[c] < per_cat_target]
                if not pending_cats:
                    logger.info("ALL CATEGORIES REACHED TARGET (%d each)!", per_cat_target)
                    break

                made_any_progress = False
                round_jobs: list[dict[str, Any]] = []
                # Scale feeds-per-category up to 6 when only 1-2 categories remain so all 36 workers stay busy!
                feeds_per_cat = max(1, min(6, 7 // max(len(pending_cats), 1)))
                used_feed_urls_in_round: set[str] = set()

                # Step A: Fetch RSS pages across pending categories (multiple distinct domains in parallel)
                for cat in pending_cats:
                    if store.get_category_counts(categories)[cat] >= per_cat_target:
                        continue

                    cat_feeds = feeds_cfg.get(cat, [])
                    if not cat_feeds:
                        continue

                    for _slot in range(feeds_per_cat):
                        chosen_feed = None
                        for _ in range(len(cat_feeds)):
                            cand = cat_feeds[feed_idx[cat] % len(cat_feeds)]
                            feed_idx[cat] += 1
                            if cand["url"] in used_feed_urls_in_round:
                                continue
                            prog = store.get_feed_progress(cand["url"])
                            if not prog["exhausted"]:
                                chosen_feed = (cand, prog)
                                used_feed_urls_in_round.add(cand["url"])
                                break

                        if chosen_feed is None:
                            break

                        feed_meta, prog = chosen_feed
                        next_page = prog["last_completed_page"] + 1
                        if not feed_meta.get("supports_pagination", False) and next_page > 1:
                            store.update_feed_progress(
                                feed_meta["url"], cat, feed_meta["name"], prog["last_completed_page"], 0, True
                            )
                            continue
                        if next_page > int(scfg["max_pages_per_feed"]):
                            store.update_feed_progress(
                                feed_meta["url"], cat, feed_meta["name"], prog["last_completed_page"], 0, True
                            )
                            continue

                        made_any_progress = True
                        page_url = build_paged_feed_url(feed_meta["url"], next_page)

                        resp = None
                        try:
                            rate_limiter.wait(page_url)
                            resp = session.get(page_url, headers=HEADERS, timeout=int(scfg["request_timeout_sec"]))
                        except requests.RequestException as exc:
                            if not is_internet_available():
                                wait_s = int(scfg["network_down_wait_sec"])
                                logger.warning(
                                    "Internet connection lost (%s). Waiting %ds before resuming...",
                                    type(exc).__name__,
                                    wait_s,
                                )
                                time.sleep(wait_s)
                                continue
                            logger.warning("Feed fetch error [%s p%d]: %s", feed_meta["name"], next_page, type(exc).__name__)
                            consec = prog["consecutive_empty"] + 1
                            exhausted = consec >= int(scfg["max_consecutive_empty_pages"])
                            store.update_feed_progress(feed_meta["url"], cat, feed_meta["name"], next_page, consec, exhausted)
                            continue

                        if resp.status_code != 200:
                            consec = prog["consecutive_empty"] + 1
                            exhausted = resp.status_code in (404, 410) or consec >= int(scfg["max_consecutive_empty_pages"])
                            store.update_feed_progress(feed_meta["url"], cat, feed_meta["name"], next_page, consec, exhausted)
                            continue

                        parsed_feed = feedparser.parse(resp.content)
                        entries = parsed_feed.entries or []
                        if not entries:
                            consec = prog["consecutive_empty"] + 1
                            exhausted = consec >= int(scfg["max_consecutive_empty_pages"])
                            store.update_feed_progress(feed_meta["url"], cat, feed_meta["name"], next_page, consec, exhausted)
                            continue

                        entry_urls = [e.get("link", "").strip() for e in entries if e.get("link")]
                        unseen_urls = store.filter_unseen_urls(entry_urls)
                        unseen_entries = [e for e in entries if e.get("link", "").strip() in unseen_urls]

                        if not unseen_entries:
                            consec = prog["consecutive_empty"] + 1
                            exhausted = consec >= int(scfg["max_consecutive_empty_pages"])
                            store.update_feed_progress(feed_meta["url"], cat, feed_meta["name"], next_page, consec, exhausted)
                            continue

                        needed = per_cat_target - store.get_category_counts(categories)[cat]
                        batch_limit = min(len(unseen_entries), max(needed + 10, int(scfg["round_robin_batch_size"])))
                        batch = unseen_entries[:batch_limit]
                        round_jobs.append(
                            {
                                "cat": cat,
                                "feed_meta": feed_meta,
                                "prog": prog,
                                "next_page": next_page,
                                "batch": batch,
                                "full_page": len(batch) == len(unseen_entries),
                                "inserted": 0,
                            }
                        )

                # Step B: Scrape ALL selected categories' articles concurrently across all workers!
                if round_jobs:
                    future_to_job: dict[concurrent.futures.Future, dict[str, Any]] = {}
                    for job in round_jobs:
                        for entry in job["batch"]:
                            fut = pool.submit(
                                process_candidate,
                                job["cat"],
                                job["feed_meta"]["name"],
                                job["feed_meta"]["url"],
                                entry,
                            )
                            future_to_job[fut] = job

                    for fut in concurrent.futures.as_completed(future_to_job):
                        ok, _ = fut.result()
                        if ok:
                            future_to_job[fut]["inserted"] += 1

                    for job in round_jobs:
                        if job["full_page"]:
                            fm = job["feed_meta"]
                            if job["inserted"] == 0 and len(job["batch"]) >= 5:
                                consec = job["prog"]["consecutive_empty"] + 1
                                exhausted = (not fm.get("supports_pagination", False)) or (
                                    consec >= int(scfg["max_consecutive_empty_pages"])
                                )
                            else:
                                consec = 0
                                exhausted = not fm.get("supports_pagination", False)
                            store.update_feed_progress(
                                fm["url"], job["cat"], fm["name"], job["next_page"], consec, exhausted
                            )

                    counts_now = store.get_category_counts(categories)
                    total_now = sum(counts_now.values())
                    summary = ", ".join(
                        f"{j['cat']}:{j['feed_meta']['name']} p{j['next_page']}(+{j['inserted']})"
                        for j in round_jobs
                    )
                    logger.info(
                        "Parallel round [%s] | Totals: %s (sum=%d/%d)",
                        summary,
                        counts_now,
                        total_now,
                        per_cat_target * len(categories),
                    )

                    if total_now - last_report_total >= report_every:
                        verify_stats = store.verify_csv_integrity()
                        write_step_01_report(
                            report_path,
                            config,
                            verify_stats,
                            store.get_source_breakdown(),
                            store.get_rejection_stats(),
                            per_cat_target,
                            time.monotonic() - start_time,
                            snapshot_path,
                        )
                        last_report_total = total_now
                        logger.info("Step 1 Report checkpoint updated at %d articles.", total_now)

                if not made_any_progress:
                    logger.warning("All configured feeds exhausted before reaching target. Stopping cleanly.")
                    break

    except KeyboardInterrupt:
        logger.warning("Interrupted by user (Ctrl+C). CSV & checkpoints are already safely flushed.")
    finally:
        verify_stats = store.verify_csv_integrity()
        write_step_01_report(
            report_path,
            config,
            verify_stats,
            store.get_source_breakdown(),
            store.get_rejection_stats(),
            per_cat_target,
            time.monotonic() - start_time,
            snapshot_path,
        )
        store.close()
        session.close()
        logger.info("Final CSV verified at %s (%d rows).", output_csv, verify_stats["total_rows"])

    return verify_stats
