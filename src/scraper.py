"""
Data scraper for MoneyControl Business/Stocks news.
Uses BeautifulSoup with Safari-like headers to fetch live headlines.
"""

import logging
import time
from dataclasses import dataclass
from typing import Any

import requests
from bs4 import BeautifulSoup

from src.config_loader import load_config

logger = logging.getLogger(__name__)

# Headers mimicking macOS Safari to reduce bot detection
SAFARI_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_2_1) AppleWebKit/605.1.15 "
        "(KHTML, like Gecko) Version/17.2 Safari/605.1.15"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-IN,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
}


@dataclass
class NewsItem:
    """Single news headline with metadata."""

    headline: str
    url: str
    timestamp: str | None  # Raw string if available from page, else None


def _get_config() -> dict[str, Any]:
    """Load config once per module use."""
    return load_config()


def scrape_headlines(
    url: str | None = None,
    timeout_secs: int | None = None,
    max_retries: int | None = None,
) -> list[NewsItem]:
    """
    Scrape live headlines from MoneyControl Business/Stocks news page.

    Args:
        url: Override news URL from config if provided.
        timeout_secs: Override request timeout from config if provided.
        max_retries: Override retry count from config if provided.

    Returns:
        List of NewsItem (headline, url, timestamp). Timestamp may be None.
    """
    cfg = _get_config()
    base_url = url or cfg["NEWS_URL"]
    timeout = timeout_secs if timeout_secs is not None else cfg["REQUEST_TIMEOUT_SECS"]
    retries = max_retries if max_retries is not None else cfg["SCRAPER_RETRIES"]

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(
                base_url,
                headers=SAFARI_HEADERS,
                timeout=timeout,
            )
            resp.raise_for_status()
            break
        except requests.exceptions.Timeout as e:
            last_error = e
            logger.warning("Scraper timeout (attempt %s/%s): %s", attempt + 1, retries, e)
        except requests.exceptions.RequestException as e:
            last_error = e
            logger.warning("Scraper request error (attempt %s/%s): %s", attempt + 1, retries, e)
        if attempt < retries - 1:
            time.sleep(2 ** attempt)
    else:
        if last_error:
            raise last_error
        raise RuntimeError("Scraper failed after retries")

    soup = BeautifulSoup(resp.text, "html.parser")
    return _parse_headlines(soup, base_url)


def _parse_headlines(soup: BeautifulSoup, base_url: str) -> list[NewsItem]:
    """
    Parse BeautifulSoup document for headline links and optional timestamps.
    Tries multiple selectors for robustness across MoneyControl layout changes.
    """
    items: list[NewsItem] = []
    seen_urls: set[str] = set()

    # MoneyControl often uses list items with anchor tags; also article/heading links
    selectors = [
        "ul li a[href*='/news/']",
        "div a[href*='/news/']",
        "article a[href*='/news/']",
        "a[href*='/news/business/']",
        "a[href*='/news/stocks/']",
    ]

    for selector in selectors:
        for tag in soup.select(selector):
            href = tag.get("href")
            if not href or not isinstance(href, str):
                continue
            text = (tag.get_text() or "").strip()
            if len(text) < 10:
                continue
            # Normalize URL
            if href.startswith("/"):
                from urllib.parse import urljoin
                full_url = urljoin(base_url, href)
            else:
                full_url = href
            if full_url in seen_urls:
                continue
            seen_urls.add(full_url)
            # Timestamp: look for sibling or parent time/datetime
            ts = None
            parent = tag.parent
            if parent:
                time_el = parent.find("time") or parent.find(class_=lambda c: c and "date" in str(c).lower())
                if time_el and time_el.get_text():
                    ts = time_el.get_text().strip()
            items.append(NewsItem(headline=text, url=full_url, timestamp=ts))

    # Deduplicate by headline (normalized) if we got same from multiple selectors
    by_headline: dict[str, NewsItem] = {}
    for n in items:
        key = n.headline[:80].strip()
        if key not in by_headline:
            by_headline[key] = n

    return list(by_headline.values())


def fetch_headlines_for_backtest(url: str | None = None) -> list[dict[str, Any]]:
    """
    Fetch headlines and return as list of dicts for backtest ingestion.
    Keys: headline, url, timestamp.
    """
    items = scrape_headlines(url=url)
    return [
        {"headline": n.headline, "url": n.url, "timestamp": n.timestamp}
        for n in items
    ]
