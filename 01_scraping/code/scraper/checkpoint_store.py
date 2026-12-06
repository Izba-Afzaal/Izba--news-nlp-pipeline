"""Crash-safe CSV checkpoint store for the RSS scraper (no database).

Guarantees:
- Directly saves all valid articles to data/raw/articles_raw.csv with immediate
  flushing so power loss or internet drop never loses collected articles.
- Zero duplicates: tracks url_hash, title_hash, and content_hash in memory and
  rebuilds them from data/raw/articles_raw.csv on every restart.
- Exact resume: persists seen_urls.csv and feed_progress.json (atomic write)
  inside data/raw/checkpoints/ so restarts continue from the exact RSS page.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# Allow arbitrarily long full-text articles when resuming from CSV on Windows
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

ARTICLE_COLUMNS = [
    "id",
    "category",
    "url",
    "title",
    "description",
    "full_content",
    "author",
    "published_time",
    "source_name",
    "feed_url",
    "metadata",
    "scraped_at",
]

SEEN_COLUMNS = ["url_hash", "url", "category", "status", "reason", "updated_at"]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()


class CSVCheckpointStore:
    """Thread-safe, crash-resilient CSV + JSON checkpoint store (no database)."""

    def __init__(self, output_csv: str | Path, checkpoint_dir: str | Path) -> None:
        self.output_csv = Path(output_csv)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.seen_csv = self.checkpoint_dir / "seen_urls.csv"
        self.feed_progress_json = self.checkpoint_dir / "feed_progress.json"

        self._lock = threading.Lock()
        self._next_id = 1
        self._url_hashes: set[str] = set()
        self._title_hashes: set[str] = set()
        self._content_hashes: set[str] = set()
        self._prefix_hashes: set[str] = set()
        self._seen_url_hashes: set[str] = set()
        self._category_counts: Counter[str] = Counter()
        self._source_counts: Counter[tuple[str, str]] = Counter()
        self._rejection_counts: Counter[str] = Counter()
        self._feed_progress: dict[str, dict[str, Any]] = {}

        self._load_existing_state()

    def _load_existing_state(self) -> None:
        # 1. Load already-saved articles directly from CSV
        if self.output_csv.exists() and self.output_csv.stat().st_size > 0:
            with self.output_csv.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    try:
                        rid = int(row.get("id", 0))
                        if rid >= self._next_id:
                            self._next_id = rid + 1
                    except ValueError:
                        pass
                    url = row.get("url", "")
                    title = row.get("title", "")
                    content = row.get("full_content", "")
                    cat = row.get("category", "")
                    src = row.get("source_name", "")
                    if url:
                        u_hash = sha256_text(url)
                        self._url_hashes.add(u_hash)
                        self._seen_url_hashes.add(u_hash)
                    if title:
                        self._title_hashes.add(sha256_text(title))
                    if content:
                        self._content_hashes.add(sha256_text(content))
                        self._prefix_hashes.add(sha256_text(content[:300]))
                    if cat:
                        self._category_counts[cat] += 1
                    if cat and src:
                        self._source_counts[(cat, src)] += 1
        else:
            with self.output_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=ARTICLE_COLUMNS)
                writer.writeheader()

        # 2. Load previously seen (rejected/failed/ok) URLs from seen_urls.csv
        if self.seen_csv.exists() and self.seen_csv.stat().st_size > 0:
            with self.seen_csv.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    u_hash = row.get("url_hash", "")
                    if u_hash:
                        self._seen_url_hashes.add(u_hash)
                    status = row.get("status", "")
                    reason = row.get("reason", "")
                    if status and status != "ok":
                        self._rejection_counts[f"{status}:{reason}"] += 1
        else:
            with self.seen_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=SEEN_COLUMNS)
                writer.writeheader()

        # 3. Load feed pagination progress from feed_progress.json
        if self.feed_progress_json.exists():
            try:
                self._feed_progress = json.loads(
                    self.feed_progress_json.read_text(encoding="utf-8")
                )
            except json.JSONDecodeError:
                self._feed_progress = {}

    def close(self) -> None:
        self._save_feed_progress_locked()

    def _save_feed_progress_locked(self) -> None:
        tmp = self.feed_progress_json.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self._feed_progress, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(self.feed_progress_json)

    def _append_seen_locked(
        self, url_hash: str, url: str, category: str, status: str, reason: str
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.seen_csv.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=SEEN_COLUMNS)
            writer.writerow(
                {
                    "url_hash": url_hash,
                    "url": url,
                    "category": category,
                    "status": status,
                    "reason": reason[:250],
                    "updated_at": now,
                }
            )
            fh.flush()
        self._seen_url_hashes.add(url_hash)
        if status != "ok":
            self._rejection_counts[f"{status}:{reason[:250]}"] += 1

    def filter_unseen_urls(self, urls: list[str]) -> set[str]:
        with self._lock:
            return {u for u in urls if sha256_text(u) not in self._seen_url_hashes}

    def mark_url_seen(
        self, url: str, category: str, status: str, reason: str = ""
    ) -> None:
        u_hash = sha256_text(url)
        with self._lock:
            self._append_seen_locked(u_hash, url, category, status, reason)

    def insert_article(
        self, article: dict[str, Any], per_category_cap: int
    ) -> tuple[bool, str]:
        """Atomically validate uniqueness, enforce category cap, and append to CSV."""
        category = article["category"]
        url_hash = sha256_text(article["url"])
        title_hash = sha256_text(article["title"])
        content_hash = sha256_text(article["full_content"])
        prefix_hash = sha256_text(article["full_content"][:300])

        with self._lock:
            if self._category_counts[category] >= per_category_cap:
                return False, "category_cap_reached"

            if (
                url_hash in self._url_hashes
                or title_hash in self._title_hashes
                or content_hash in self._content_hashes
                or prefix_hash in self._prefix_hashes
            ):
                self._append_seen_locked(
                    url_hash, article["url"], category, "duplicate", "hash_collision"
                )
                return False, "duplicate"

            row = {
                "id": self._next_id,
                "category": category,
                "url": article["url"],
                "title": article["title"],
                "description": article["description"],
                "full_content": article["full_content"],
                "author": article["author"],
                "published_time": article["published_time"],
                "source_name": article["source_name"],
                "feed_url": article["feed_url"],
                "metadata": json.dumps(article["metadata"], ensure_ascii=False),
                "scraped_at": article["scraped_at"],
            }

            with self.output_csv.open("a", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=ARTICLE_COLUMNS)
                writer.writerow(row)
                fh.flush()

            self._next_id += 1
            self._url_hashes.add(url_hash)
            self._title_hashes.add(title_hash)
            self._content_hashes.add(content_hash)
            self._prefix_hashes.add(prefix_hash)
            self._category_counts[category] += 1
            self._source_counts[(category, article["source_name"])] += 1

            self._append_seen_locked(url_hash, article["url"], category, "ok", "")
            if article.get("rss_url") and article["rss_url"] != article["url"]:
                self._append_seen_locked(
                    sha256_text(article["rss_url"]),
                    article["rss_url"],
                    category,
                    "ok",
                    "resolved_alias",
                )
            return True, "inserted"

    def get_feed_progress(self, feed_url: str) -> dict[str, Any]:
        with self._lock:
            entry = self._feed_progress.get(feed_url)
            if not entry:
                return {"last_completed_page": 0, "consecutive_empty": 0, "exhausted": False}
            return {
                "last_completed_page": int(entry.get("last_completed_page", 0)),
                "consecutive_empty": int(entry.get("consecutive_empty", 0)),
                "exhausted": bool(entry.get("exhausted", False)),
            }

    def update_feed_progress(
        self,
        feed_url: str,
        category: str,
        source_name: str,
        last_completed_page: int,
        consecutive_empty: int,
        exhausted: bool,
    ) -> None:
        with self._lock:
            self._feed_progress[feed_url] = {
                "category": category,
                "source_name": source_name,
                "last_completed_page": int(last_completed_page),
                "consecutive_empty": int(consecutive_empty),
                "exhausted": bool(exhausted),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            self._save_feed_progress_locked()

    def get_category_counts(self, categories: list[str]) -> dict[str, int]:
        with self._lock:
            return {cat: int(self._category_counts.get(cat, 0)) for cat in categories}

    def get_source_breakdown(self) -> list[tuple[str, str, int]]:
        with self._lock:
            items = [(cat, src, cnt) for (cat, src), cnt in self._source_counts.items()]
        items.sort(key=lambda x: (x[0], -x[2]))
        return items

    def get_rejection_stats(self) -> list[tuple[str, int]]:
        with self._lock:
            return self._rejection_counts.most_common(15)

    def verify_csv_integrity(self) -> dict[str, Any]:
        """Read data/raw/articles_raw.csv and verify zero nulls and zero duplicates."""
        with self._lock:
            df = pd.read_csv(self.output_csv, encoding="utf-8")

        required_cols = [
            "category",
            "url",
            "title",
            "description",
            "full_content",
            "author",
            "published_time",
            "metadata",
        ]
        null_counts = (
            {col: int(df[col].isna().sum()) for col in required_cols}
            if len(df)
            else {c: 0 for c in required_cols}
        )
        dup_urls = int(df["url"].duplicated().sum()) if len(df) else 0
        dup_titles = (
            int(df["title"].astype(str).str.strip().str.lower().duplicated().sum())
            if len(df)
            else 0
        )

        return {
            "total_rows": len(df),
            "output_path": str(self.output_csv),
            "null_counts": null_counts,
            "duplicate_urls": dup_urls,
            "duplicate_titles": dup_titles,
            "category_counts": df["category"].value_counts().to_dict() if len(df) else {},
            "avg_title_chars": round(float(df["title"].astype(str).str.len().mean()), 1) if len(df) else 0.0,
            "avg_desc_chars": round(float(df["description"].astype(str).str.len().mean()), 1) if len(df) else 0.0,
            "avg_content_words": round(float(df["full_content"].astype(str).str.split().str.len().mean()), 1) if len(df) else 0.0,
            "sample_urls": (
                df.groupby("category").head(2)[["category", "source_name", "url", "title"]].to_dict("records")
                if len(df)
                else []
            ),
        }
