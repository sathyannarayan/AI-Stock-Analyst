"""
Scrape realistic headlines from MoneyControl archives for backtesting.
Supports paginated listing (news-all/page-N) and optional article fetch for publish date.
"""

import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from src.config_loader import load_config

logger = logging.getLogger(__name__)

SAFARI_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_2_1) AppleWebKit/605.1.15 "
        "(KHTML, like Gecko) Version/17.2 Safari/605.1.15"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-IN,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
}


@dataclass
class ArchiveItem:
    """Single archive headline with optional timestamp."""

    headline: str
    url: str
    timestamp_iso: str | None  # ISO format for backtest


def _get_config() -> dict[str, Any]:
    return load_config()


def _get(url: str, timeout: int = 15) -> str:
    """Fetch URL with retries."""
    cfg = _get_config()
    retries = cfg.get("SCRAPER_RETRIES", 3)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=SAFARI_HEADERS, timeout=timeout)
            r.raise_for_status()
            return r.text
        except requests.RequestException as e:
            last_err = e
            logger.warning("Archive fetch attempt %s/%s: %s", attempt + 1, retries, e)
        if attempt < retries - 1:
            time.sleep(2 ** attempt)
    if last_err:
        raise last_err
    raise RuntimeError("Archive fetch failed")


def _parse_date_from_article(html: str) -> datetime | None:
    """
    Parse publish date from MoneyControl article page.
    Looks for patterns like "February 12, 2026 / 13:10 IST" or "Updated: Feb 24, 2025".
    """
    # Common pattern in article body or meta
    soup = BeautifulSoup(html, "html.parser")
    # Meta article:published_time
    meta = soup.find("meta", property="article:published_time") or soup.find("meta", attrs={"name": "publish-date"})
    if meta and meta.get("content"):
        try:
            return datetime.fromisoformat(meta["content"].replace("Z", "+00:00").strip()[:19])
        except Exception:
            pass
    # In-page text: "February 12, 2026 / 13:10 IST" or "24 Feb 2025"
    text = soup.get_text()
    patterns = [
        r"(?:Updated|Published|Posted)?\s*:\s*(\d{1,2})\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+,?\s*(\d{4})",
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{1,2}),?\s*(\d{4})\s*(?:/\s*\d{1,2}:\d{2})?",
        r"(\d{1,2})[-/](\d{1,2})[-/](\d{4})",
    ]
    month_map = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                if len(m.groups()) == 2:
                    day, year = int(m.group(1)), int(m.group(2))
                    # Find month in surrounding text
                    start = max(0, m.start() - 20)
                    snippet = text[start:m.end()].lower()
                    for name, num in month_map.items():
                        if name in snippet:
                            return datetime(year, num, day, 9, 15, 0)
                elif len(m.groups()) == 3:
                    g = m.groups()
                    if int(g[0]) <= 31 and int(g[1]) <= 12:
                        return datetime(int(g[2]), int(g[1]), int(g[0]), 9, 15, 0)
                    if int(g[1]) <= 31 and int(g[0]) <= 12:
                        return datetime(int(g[2]), int(g[0]), int(g[1]), 9, 15, 0)
            except (ValueError, IndexError):
                continue
    return None


def fetch_article_date(url: str, delay_sec: float = 1.0) -> datetime | None:
    """Fetch article page and parse publish date. Waits delay_sec before request."""
    time.sleep(delay_sec)
    try:
        html = _get(url, timeout=12)
        return _parse_date_from_article(html)
    except Exception as e:
        logger.debug("Could not get date from %s: %s", url[:60], e)
        return None


def parse_listing_page(html: str, base_url: str) -> list[ArchiveItem]:
    """
    Parse one MoneyControl listing page (e.g. news-all/page-N) for headline + url.
    Tries to extract date from listing if present (time tag or date-like text).
    """
    soup = BeautifulSoup(html, "html.parser")
    items: list[ArchiveItem] = []
    seen: set[str] = set()

    for a in soup.select("a[href*='/news/']"):
        href = a.get("href")
        if not href or not isinstance(href, str):
            continue
        text = (a.get_text() or "").strip()
        if len(text) < 15:
            continue
        full_url = urljoin(base_url, href)
        if full_url in seen:
            continue
        seen.add(full_url)
        # Skip nav/utility links
        if "page-" in href and href.rstrip("/").split("/")[-1].startswith("page-"):
            continue
        if "#" in full_url or "javascript:" in href:
            continue
        # Prefer article URLs that look like stories (often end with .html or digits)
        if ".html" not in full_url and not re.search(r"/\d{6,}/", full_url):
            continue

        ts_iso = None
        parent = a.parent
        if parent:
            time_el = parent.find("time")
            if time_el and time_el.get("datetime"):
                try:
                    dt = datetime.fromisoformat(time_el["datetime"].replace("Z", "+00:00")[:19])
                    ts_iso = dt.isoformat()
                except Exception:
                    pass
            if not ts_iso:
                for sibling in parent.find_all(string=True):
                    s = (sibling if isinstance(sibling, str) else getattr(sibling, "string", "") or "")
                    # "24 Feb 2025" or "Feb 24, 2025"
                    m = re.search(
                        r"(\d{1,2})\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s*,?\s*(\d{4})",
                        s,
                        re.IGNORECASE,
                    )
                    if m:
                        month_map = {
                            "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
                            "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
                        }
                        try:
                            day, year = int(m.group(1)), int(m.group(2))
                            mon_str = re.search(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", s, re.I)
                            if mon_str:
                                month = month_map.get(mon_str.group(1).lower(), 1)
                                ts_iso = datetime(year, month, day, 9, 15, 0).isoformat()
                                break
                        except (ValueError, IndexError):
                            pass

        items.append(ArchiveItem(headline=text, url=full_url, timestamp_iso=ts_iso))
    return items


def scrape_archive(
    max_pages: int = 10,
    base_url: str | None = None,
    fetch_date_from_article: bool = False,
    delay_between_pages: float = 1.0,
    article_delay_sec: float = 1.2,
) -> list[ArchiveItem]:
    """
    Scrape MoneyControl archive listing pages and return headlines with optional dates.

    Args:
        max_pages: Number of listing pages to scrape (page-1, page-2, ...).
        base_url: Base for listing e.g. https://www.moneycontrol.com/news/news-all (appends /page-N/).
        fetch_date_from_article: If True, fetch each article page to get publish date (slower, polite delay).
        delay_between_pages: Seconds to wait between listing page requests.
        article_delay_sec: Seconds before each article fetch when fetch_date_from_article is True.

    Returns:
        List of ArchiveItem (headline, url, timestamp_iso). timestamp_iso may be None.
    """
    cfg = _get_config()
    base = (base_url or cfg.get("ARCHIVE_BASE_URL", "https://www.moneycontrol.com/news/news-all")).rstrip("/")
    max_pages = max_pages or int(cfg.get("ARCHIVE_MAX_PAGES", 10))
    fetch_date_from_article = fetch_date_from_article or cfg.get("ARCHIVE_FETCH_ARTICLE_DATE", False)
    all_items: list[ArchiveItem] = []
    seen_urls: set[str] = set()

    for page in range(1, max_pages + 1):
        url = f"{base}/page-{page}/" if page > 1 else f"{base}/"
        try:
            html = _get(url)
            page_items = parse_listing_page(html, base)
            for item in page_items:
                if item.url in seen_urls:
                    continue
                seen_urls.add(item.url)
                if fetch_date_from_article and not item.timestamp_iso:
                    dt = fetch_article_date(item.url, delay_sec=article_delay_sec)
                    if dt:
                        item = ArchiveItem(
                            headline=item.headline,
                            url=item.url,
                            timestamp_iso=dt.isoformat(),
                        )
                all_items.append(item)
            logger.info("Archive page %s: %s items (total %s)", page, len(page_items), len(all_items))
        except Exception as e:
            logger.warning("Archive page %s failed: %s", page, e)
        if page < max_pages:
            time.sleep(delay_between_pages)

    return all_items


def filter_by_date_range(
    items: list[ArchiveItem],
    from_date: datetime | str,
    to_date: datetime | str,
) -> list[ArchiveItem]:
    """Keep only items with timestamp_iso in [from_date, to_date]."""
    if isinstance(from_date, str):
        from_date = datetime.fromisoformat(from_date.strip()[:10] + "T00:00:00")
    if isinstance(to_date, str):
        to_date = datetime.fromisoformat(to_date.strip()[:10] + "T23:59:59")
    out: list[ArchiveItem] = []
    for item in items:
        if not item.timestamp_iso:
            continue
        try:
            ts = datetime.fromisoformat(item.timestamp_iso.replace("Z", "+00:00")[:19])
            if from_date <= ts <= to_date:
                out.append(item)
        except Exception:
            continue
    return out


def to_backtest_json(items: list[ArchiveItem]) -> list[dict[str, Any]]:
    """Convert to format expected by run_backtest_with_ai: [{timestamp, headline}, ...]."""
    return [
        {"timestamp": item.timestamp_iso or "", "headline": item.headline, "url": item.url}
        for item in items
    ]
