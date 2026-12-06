"""Data_Clean/utils.py — Text normalization, deduplication, author/date/URL/diversity utilities."""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

DATA_CLEAN_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"

# Common publisher boilerplate / promo lines that pollute scraped news bodies
BOILERPLATE_PATTERNS = [
    re.compile(r"\bsubscribe\s+to\s+our\s+(free\s+)?newsletter\b[^.!?]*[.!?]?", re.IGNORECASE),
    re.compile(r"\bsign\s+up\s+for\s+our\s+[^.!?]*newsletter[^.!?]*[.!?]?", re.IGNORECASE),
    re.compile(r"\bclick\s+here\s+to\s+(subscribe|sign\s+up|read\s+more)\b[^.!?]*[.!?]?", re.IGNORECASE),
    re.compile(r"\bfollow\s+us\s+on\s+(twitter|x|facebook|instagram|linkedin|google\s+news)\b[^.!?]*[.!?]?", re.IGNORECASE),
    re.compile(r"\ball\s+rights\s+reserved\.?", re.IGNORECASE),
    re.compile(r"\b(read\s+more|also\s+read|related\s+article|related\s+stories)\s*:\s*", re.IGNORECASE),
    re.compile(r"\bcopyright\s*©?\s*\d{4}[^.!?]*[.!?]?", re.IGNORECASE),
    re.compile(r"\b(advertisement|sponsored\s+content)\b", re.IGNORECASE),
]

HTML_TAG_RE = re.compile(r"<[^>]+>")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]")
MULTI_SPACE_RE = re.compile(r"\s+")
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# High-frequency English function words for fast, deterministic English verification
ENGLISH_STOP_MARKERS = {
    "the", "and", "to", "of", "in", "a", "is", "that", "for", "on",
    "with", "as", "by", "at", "from", "be", "this", "are", "was", "have",
    "it", "not", "or", "an", "has", "but", "will", "their", "more", "about",
}

SMART_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


def load_clean_config(path: Path = DATA_CLEAN_CONFIG_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_url_for_dedup(url: str) -> tuple[bool, str]:
    """Validate URL and strip query params, fragments, and trailing slash for source-level dedup."""
    if not url or not isinstance(url, str):
        return False, ""
    raw = url.strip()
    try:
        parsed = urlparse(raw)
    except Exception:
        return False, ""
    if parsed.scheme not in ("http", "https") or not parsed.netloc or "." not in parsed.netloc:
        return False, ""

    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/") or "/"
    normalized = urlunparse((scheme, netloc, path, "", "", ""))
    return True, normalized


def clean_text(
    text: Any,
    unicode_norm: str = "NFKC",
    decode_entities: bool = True,
    strip_html: bool = True,
    remove_boilerplate: bool = False,
) -> str:
    """Clean and normalize text while preserving natural casing, punctuation, and stopwords."""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    s = str(text)
    if decode_entities:
        s = html.unescape(s)
    if strip_html:
        s = HTML_TAG_RE.sub(" ", s)
    if unicode_norm:
        s = unicodedata.normalize(unicode_norm, s)
    s = s.translate(SMART_PUNCT_MAP)
    s = CONTROL_CHARS_RE.sub(" ", s)
    if remove_boilerplate:
        for pat in BOILERPLATE_PATTERNS:
            s = pat.sub(" ", s)
    s = MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def fingerprint_text(text: str) -> str:
    norm = NON_ALNUM_RE.sub(" ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def clean_author_field(author: Any, generic_patterns: set[str]) -> tuple[str | None, bool]:
    """Clean author field; convert generic bylines ('Staff Reporter', 'AP', '... Editorial') to None (NaN)."""
    cleaned = clean_text(author, remove_boilerplate=False)
    if not cleaned:
        return None, True
    low = cleaned.lower().strip(" .,-|")
    if low in generic_patterns:
        return None, True
    if low.endswith(" editorial") or low.endswith(" staff") or low.endswith(" newsroom"):
        return None, True
    if low.startswith(("http://", "https://", "by ")):
        if low.startswith("by "):
            cleaned = cleaned[3:].strip()
            low = cleaned.lower()
            if not cleaned or low in generic_patterns:
                return None, True
        else:
            return None, True
    if len(cleaned) < 2 or len(cleaned) > 120:
        return None, True
    return cleaned, False


def check_and_dedup_description(
    description: str, content: str, overlap_threshold: float = 0.80
) -> tuple[str, bool]:
    """Detect if Description is a verbatim/near-verbatim copy of the opening of Content.

    If overlap >= threshold, deduplicates Description so Step 3 LLM summarization
    does not receive repetitive leading text.
    """
    if not description or not content:
        return description, False

    desc_norm = NON_ALNUM_RE.sub(" ", description.lower()).strip()
    cont_head = NON_ALNUM_RE.sub(" ", content[: max(len(description) + 120, 300)].lower()).strip()

    if not desc_norm:
        return "", True

    # Direct substring prefix match
    if desc_norm in cont_head:
        return "", True

    desc_tokens = desc_norm.split()
    if len(desc_tokens) < 4:
        return description, False
    head_tokens = set(cont_head.split()[: len(desc_tokens) + 15])
    overlap_ratio = sum(1 for t in desc_tokens if t in head_tokens) / len(desc_tokens)
    if overlap_ratio >= overlap_threshold:
        return "", True

    return description, False


def parse_and_validate_date(
    raw_time: Any,
    min_year: int = 2018,
    allow_future_days: int = 1,
) -> tuple[str, str]:
    """Validate and standardize timestamp to UTC ISO-8601. Returns (iso_str, status)."""
    if not raw_time or (isinstance(raw_time, float) and raw_time != raw_time):
        return "", "invalid_date"
    raw = str(raw_time).strip()
    if not raw:
        return "", "invalid_date"

    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
    except ValueError:
        return "", "invalid_date"

    now_utc = datetime.now(timezone.utc)
    if dt > now_utc + timedelta(days=allow_future_days):
        return "", "future_date"
    if dt.year < min_year:
        return "", "too_old_date"

    return dt.isoformat(), "ok"


def is_corrupted_text(text: str, max_non_ascii_ratio: float = 0.25, min_alpha_ratio: float = 0.55) -> bool:
    """Detect corrupted encoding, gibberish, or symbol-heavy text."""
    if not text:
        return True
    total = len(text)
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    alpha = sum(1 for ch in text if ch.isalpha())
    if (non_ascii / total) > max_non_ascii_ratio:
        return True
    if (alpha / total) < min_alpha_ratio:
        return True
    return False


def is_english_text(text: str) -> bool:
    """Fast, deterministic English verification using high-frequency English function word ratio."""
    words = re.findall(r"[a-z]+", text.lower())
    if len(words) < 10:
        return False
    hits = sum(1 for w in words[:200] if w in ENGLISH_STOP_MARKERS)
    ratio = hits / min(len(words), 200)
    return ratio >= 0.12
