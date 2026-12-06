"""Scraping/selenium_scraper.py — Optional browser-automation fallback for JS-rendered pages.

Primary collection uses fast, respectful request-based RSS + HTML extraction
(Scraping/request_scraper.py). This module provides a clean Selenium fallback
interface for dynamically rendered pages if required.
"""

from __future__ import annotations

from typing import Optional


def fetch_rendered_html(url: str, timeout_sec: int = 20) -> Optional[str]:
    """Fetch fully rendered HTML using headless Selenium WebDriver if installed."""
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
    except ImportError as exc:
        raise ImportError(
            "Selenium is optional and not installed. Install with `pip install selenium` to use browser fallback."
        ) from exc

    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    driver = webdriver.Chrome(options=options)
    driver.set_page_load_timeout(timeout_sec)
    try:
        driver.get(url)
        return driver.page_source
    finally:
        driver.quit()
