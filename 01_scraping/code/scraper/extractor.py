"""Article fetcher, full-content & metadata extractor, and strict validator.

Ensures:
- Exact, live, verifiable canonical URLs
- Full article body (via trafilatura + BeautifulSoup fallback)
- Complete metadata (author, published_time, description, tags, domain, counts)
- Strict length and non-null validation driven by configs/config.yaml
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse, urlunparse

import requests
import trafilatura
from bs4 import BeautifulSoup

ENGLISH_STOP_MARKERS = {
    "the", "and", "to", "of", "in", "a", "is", "that", "for", "on",
    "with", "as", "by", "at", "from", "be", "this", "are", "was", "have",
    "it", "not", "or", "an", "has", "but", "will", "their", "more", "about",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

TRACKING_QUERY_PREFIXES = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "src")


def clean_whitespace(text: str | None) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_url(url: str) -> str:
    """Strip query params, fragments, trailing slash & www. for canonical dedup-safe URL."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((scheme, netloc, path, "", "", ""))


def parse_iso_timestamp(raw_value: Any) -> str:
    """Normalize RSS/HTML/JSON-LD timestamps into ISO-8601 UTC format."""
    if not raw_value:
        return ""
    if isinstance(raw_value, time.struct_time):
        return datetime(*raw_value[:6], tzinfo=timezone.utc).isoformat()
    raw = str(raw_value).strip()
    if not raw:
        return ""
    # Try ISO format first
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        pass
    # Try RFC 2822 (common in RSS)
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        pass
    # Try YYYY-MM-DD prefix
    m = re.search(r"(\d{4}-\d{2}-\d{2})", raw)
    if m:
        return f"{m.group(1)}T00:00:00+00:00"
    return ""


def _extract_json_ld(soup: BeautifulSoup) -> dict[str, Any]:
    """Extract author, description, headline, datePublished, keywords from JSON-LD."""
    info: dict[str, Any] = {}
    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except Exception:
            continue
        nodes = payload if isinstance(payload, list) else [payload]
        expanded: list[dict] = []
        for node in nodes:
            if isinstance(node, dict):
                if "@graph" in node and isinstance(node["@graph"], list):
                    expanded.extend(n for n in node["@graph"] if isinstance(n, dict))
                else:
                    expanded.append(node)
        for node in expanded:
            if not info.get("author") and node.get("author"):
                auth = node["author"]
                if isinstance(auth, str):
                    info["author"] = clean_whitespace(auth)
                elif isinstance(auth, dict) and auth.get("name"):
                    info["author"] = clean_whitespace(auth["name"])
                elif isinstance(auth, list):
                    names = [
                        clean_whitespace(a["name"] if isinstance(a, dict) else str(a))
                        for a in auth
                        if (isinstance(a, dict) and a.get("name")) or isinstance(a, str)
                    ]
                    if names:
                        info["author"] = ", ".join(dict.fromkeys(names))
            if not info.get("published_time") and node.get("datePublished"):
                info["published_time"] = parse_iso_timestamp(node.get("datePublished"))
            if not info.get("description") and node.get("description"):
                info["description"] = clean_whitespace(node.get("description"))
            if not info.get("title") and node.get("headline"):
                info["title"] = clean_whitespace(node.get("headline"))
            if not info.get("keywords") and node.get("keywords"):
                kw = node["keywords"]
                if isinstance(kw, list):
                    info["keywords"] = [clean_whitespace(str(k)) for k in kw if k]
                elif isinstance(kw, str):
                    info["keywords"] = [clean_whitespace(k) for k in kw.split(",") if k.strip()]
    return info


def _meta_content(soup: BeautifulSoup, *selectors: tuple[str, str]) -> str:
    for attr, val in selectors:
        tag = soup.find("meta", attrs={attr: val})
        if tag and tag.get("content"):
            cleaned = clean_whitespace(tag["content"])
            if cleaned:
                return cleaned
    return ""


def _fallback_body_extraction(soup: BeautifulSoup) -> str:
    """Fallback paragraph extractor if trafilatura returns empty text."""
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
        tag.decompose()
    container = soup.find("article") or soup.find("main") or soup.body
    if not container:
        return ""
    paragraphs = [
        clean_whitespace(p.get_text(" ", strip=True))
        for p in container.find_all("p")
    ]
    paragraphs = [p for p in paragraphs if len(p.split()) >= 6]
    return "\n\n".join(paragraphs)


def fetch_and_extract_article(
    rss_entry: dict[str, Any],
    category: str,
    source_name: str,
    feed_url: str,
    session: requests.Session,
    timeout_sec: int = 15,
    max_retries: int = 3,
    retry_backoff_sec: float = 2.0,
    resolve_final_url: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Fetch an article URL and extract full content + complete metadata."""
    rss_url = rss_entry.get("link", "").strip()
    if not rss_url.startswith(("http://", "https://")):
        return None, "invalid_rss_url"

    resp: requests.Response | None = None
    last_err = "fetch_failed"
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(rss_url, headers=HEADERS, timeout=timeout_sec, allow_redirects=True)
            if resp.status_code == 200 and resp.text:
                break
            last_err = f"http_{resp.status_code}"
            if resp.status_code in (401, 403, 404, 410):
                return None, last_err
        except requests.RequestException as exc:
            last_err = type(exc).__name__
        time.sleep(retry_backoff_sec * attempt)

    if resp is None or resp.status_code != 200 or not resp.text:
        return None, last_err

    html = resp.text
    soup = BeautifulSoup(html, "lxml")

    # Resolve exact verifiable canonical URL
    final_url = resp.url if resolve_final_url else rss_url
    canonical_tag = soup.find("link", rel="canonical")
    canonical_href = canonical_tag.get("href", "").strip() if canonical_tag else ""
    if canonical_href.startswith(("http://", "https://")):
        final_url = canonical_href
    final_url = normalize_url(final_url)

    json_ld = _extract_json_ld(soup)
    traf_meta = trafilatura.extract_metadata(html, default_url=final_url)

    # 1. Title
    rss_title = clean_whitespace(rss_entry.get("title", ""))
    meta_title = _meta_content(soup, ("property", "og:title"), ("name", "twitter:title"))
    title = rss_title or json_ld.get("title") or (clean_whitespace(traf_meta.title) if traf_meta and traf_meta.title else "") or meta_title

    # 2. Full Content
    full_content = trafilatura.extract(
        html,
        url=final_url,
        include_comments=False,
        include_tables=False,
        favor_recall=True,
    )
    if not full_content or len(full_content.split()) < 40:
        fallback = _fallback_body_extraction(soup)
        if len(fallback) > len(full_content or ""):
            full_content = fallback
    full_content = re.sub(r"\n{3,}", "\n\n", (full_content or "").strip())

    # 3. Description
    rss_desc = clean_whitespace(rss_entry.get("summary") or rss_entry.get("description") or "")
    meta_desc = _meta_content(
        soup,
        ("name", "description"),
        ("property", "og:description"),
        ("name", "twitter:description"),
    )
    traf_desc = clean_whitespace(traf_meta.description) if traf_meta and traf_meta.description else ""
    description = meta_desc or json_ld.get("description") or traf_desc or rss_desc
    if len(description) > 1000:
        description = description[:997].rsplit(" ", 1)[0] + "..."

    # 4. Author
    rss_author = clean_whitespace(rss_entry.get("author", ""))
    if not rss_author and rss_entry.get("authors"):
        names = [clean_whitespace(a.get("name", "")) for a in rss_entry["authors"] if isinstance(a, dict)]
        rss_author = ", ".join(n for n in names if n)
    meta_author = _meta_content(
        soup,
        ("name", "author"),
        ("property", "article:author"),
        ("name", "byl"),
        ("name", "parsely-author"),
    )
    traf_author = clean_whitespace(traf_meta.author) if traf_meta and traf_meta.author else ""
    author = rss_author or json_ld.get("author") or meta_author or traf_author
    # Reject URLs mistakenly placed in article:author
    if author.startswith(("http://", "https://")):
        author = json_ld.get("author") or rss_author or traf_author or ""
    if not author or author.lower() in ("unknown", "none", "n/a", "null"):
        author = f"{source_name} Editorial"

    # 5. Published Time
    rss_time = (
        parse_iso_timestamp(rss_entry.get("published_parsed"))
        or parse_iso_timestamp(rss_entry.get("published"))
        or parse_iso_timestamp(rss_entry.get("updated_parsed"))
        or parse_iso_timestamp(rss_entry.get("updated"))
    )
    meta_time = parse_iso_timestamp(
        _meta_content(
            soup,
            ("property", "article:published_time"),
            ("name", "publish-date"),
            ("name", "pubdate"),
            ("name", "date"),
        )
    )
    traf_time = parse_iso_timestamp(traf_meta.date) if traf_meta and traf_meta.date else ""
    published_time = rss_time or json_ld.get("published_time") or meta_time or traf_time

    # 6. Rich Metadata
    rss_tags = [
        clean_whitespace(t.get("term", ""))
        for t in (rss_entry.get("tags") or [])
        if isinstance(t, dict) and t.get("term")
    ]
    keywords = list(dict.fromkeys((json_ld.get("keywords") or []) + rss_tags))[:20]
    language = (
        (soup.html.get("lang", "") if soup.html else "")
        or _meta_content(soup, ("property", "og:locale"))
        or "en"
    )
    words = full_content.split()
    now_iso = datetime.now(timezone.utc).isoformat()

    metadata = {
        "source_name": source_name,
        "feed_url": feed_url,
        "domain": urlparse(final_url).netloc.lower(),
        "canonical_url": final_url,
        "rss_url": rss_url,
        "http_status": resp.status_code,
        "language": clean_whitespace(language)[:12] or "en",
        "tags": keywords,
        "title_chars": len(title),
        "description_chars": len(description),
        "content_chars": len(full_content),
        "content_words": len(words),
        "source_category_quota": category,
        "scraped_at": now_iso,
    }

    record = {
        "category": category,
        "url": final_url,
        "rss_url": rss_url,
        "title": title,
        "description": description,
        "full_content": full_content,
        "author": author,
        "published_time": published_time,
        "source_name": source_name,
        "feed_url": feed_url,
        "metadata": metadata,
        "scraped_at": now_iso,
    }
    return record, "ok"


def validate_article(record: dict[str, Any], rules: dict[str, Any]) -> tuple[bool, str]:
    """Strictly validate all required fields and valid lengths from config."""
    url = record.get("url", "")
    if not url or not url.startswith(("http://", "https://")):
        return False, "invalid_url"

    title = record.get("title", "")
    if not title:
        return False, "missing_title"
    if not (rules["min_title_chars"] <= len(title) <= rules["max_title_chars"]):
        return False, "invalid_title_length"
    if len(title.split()) < rules["min_title_words"]:
        return False, "title_too_few_words"

    desc = record.get("description", "")
    if not desc:
        return False, "missing_description"
    if not (rules["min_description_chars"] <= len(desc) <= rules["max_description_chars"]):
        return False, "invalid_description_length"
    if len(desc.split()) < rules["min_description_words"]:
        return False, "description_too_few_words"

    content = record.get("full_content", "")
    if not content:
        return False, "missing_content"
    if len(content) < rules["min_content_chars"]:
        return False, "content_too_short_chars"
    if len(content.split()) < rules["min_content_words"]:
        return False, "content_too_short_words"

    if rules.get("require_author", True) and not record.get("author"):
        return False, "missing_author"

    if rules.get("require_published_time", True) and not record.get("published_time"):
        return False, "missing_published_time"

    # Strict Date Range Gate (2018+ and no future dates -> prevents post-cleaning class imbalance!)
    if record.get("published_time"):
        try:
            dt = datetime.fromisoformat(record["published_time"].replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            dt = dt.astimezone(timezone.utc)
            min_year = int(rules.get("min_year", 2018))
            future_tol = int(rules.get("allow_future_days_tolerance", 1))
            if dt.year < min_year:
                return False, "too_old_date"
            if dt > datetime.now(timezone.utc) + timedelta(days=future_tol):
                return False, "future_date"
        except ValueError:
            return False, "invalid_date"

    # Strict Corruption Check
    total_len = len(content)
    non_ascii_ratio = sum(1 for ch in content if ord(ch) > 127) / total_len
    alpha_ratio = sum(1 for ch in content if ch.isalpha()) / total_len
    if non_ascii_ratio > float(rules.get("max_non_ascii_ratio", 0.25)) or alpha_ratio < float(rules.get("min_alpha_ratio", 0.55)):
        return False, "corrupted_text"

    # Strict English-Only Gate
    if rules.get("english_only", True):
        eng_words = re.findall(r"[a-z]+", content.lower())
        if len(eng_words) < 10:
            return False, "non_english"
        hits = sum(1 for w in eng_words[:200] if w in ENGLISH_STOP_MARKERS)
        if (hits / min(len(eng_words), 200)) < 0.12:
            return False, "non_english"

    if not record.get("metadata"):
        return False, "missing_metadata"

    return True, "valid"
