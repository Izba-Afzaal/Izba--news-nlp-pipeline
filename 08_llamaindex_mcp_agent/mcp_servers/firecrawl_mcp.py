"""Firecrawl Web Scraping & Search MCP Server (FastMCP over stdio)."""

import os
import re
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

mcp = MCPServer("FirecrawlMCP")


def _get_firecrawl_client():
    api_key = (os.getenv("FIRECRAWL_API_KEY") or "").strip()
    if not api_key or api_key == "your_firecrawl_api_key_here":
        return None
    try:
        from firecrawl import Firecrawl

        return Firecrawl(api_key=api_key)
    except Exception:
        from firecrawl import FirecrawlApp

        return FirecrawlApp(api_key=api_key)


@mcp.tool()
def firecrawl_scrape_url(url: str) -> str:
    """Scrape a webpage URL into clean Markdown using Firecrawl MCP.

    Args:
        url: Full webpage URL starting with http:// or https://.
    """
    client = _get_firecrawl_client()
    if client is not None:
        try:
            if hasattr(client, "scrape"):
                res = client.scrape(url, formats=["markdown"])
            else:
                res = client.scrape_url(url, params={"formats": ["markdown"]})
            md = getattr(res, "markdown", None)
            if md is None and isinstance(res, dict):
                md = res.get("markdown") or res.get("data", {}).get("markdown")
            if md:
                return f"[Firecrawl Scraped: {url}]\n\n{md[:8000]}"
        except Exception as exc:
            return f"Firecrawl scrape error for {url}: {exc}"

    # Lightweight HTML fallback if FIRECRAWL_API_KEY is not configured yet
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        cleaned = re.sub(r"<(script|style).*?>.*?</\1>", " ", html, flags=re.S | re.I)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return (
            f"[Fallback Scrape (set FIRECRAWL_API_KEY in .env for full Firecrawl Markdown): {url}]\n\n"
            f"{cleaned[:6000]}"
        )
    except Exception as exc:
        return f"Failed to scrape {url}: {exc}"


@mcp.tool()
def firecrawl_search_web(query: str, limit: int = 5) -> str:
    """Search the web and return clean page excerpts using Firecrawl.

    Args:
        query: Search query string.
        limit: Number of results to fetch (default 5).
    """
    client = _get_firecrawl_client()
    if client is None:
        return "FIRECRAWL_API_KEY is not set in .env yet. Use web_search tool or add FIRECRAWL_API_KEY to .env."

    try:
        res = client.search(query, limit=max(1, min(limit, 10)))
        items = getattr(res, "web", None) or getattr(res, "data", None)
        if items is None and isinstance(res, dict):
            items = res.get("data") or res.get("web") or []
        if not items:
            return f"No Firecrawl search results for '{query}'."
        lines = []
        for it in items:
            title = getattr(it, "title", None) or (it.get("title") if isinstance(it, dict) else "Result")
            url = getattr(it, "url", None) or (it.get("url") if isinstance(it, dict) else "")
            desc = getattr(it, "description", None) or (it.get("description") if isinstance(it, dict) else "")
            lines.append(f"- {title}: {desc} (URL: {url})")
        return "\n".join(lines)
    except Exception as exc:
        return f"Firecrawl search error: {exc}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
