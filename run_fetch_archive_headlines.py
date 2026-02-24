"""
Fetch realistic headlines from MoneyControl archives and save as JSON for backtesting.
Usage:
  python run_fetch_archive_headlines.py --out data/headlines.json [--max-pages 20] [--from 2024-01-01] [--to 2024-12-31] [--fetch-dates]
With --fetch-dates, each article page is fetched to get publish date (slower; use for date filtering).
"""

import argparse
import json
import logging
from pathlib import Path

from src.config_loader import load_config
from src.moneycontrol_archive import (
    scrape_archive,
    filter_by_date_range,
    to_backtest_json,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch MoneyControl archive headlines for backtesting"
    )
    parser.add_argument("--out", required=True, help="Output JSON path (e.g. data/headlines.json)")
    parser.add_argument("--max-pages", type=int, default=None, help="Max listing pages (default from config)")
    parser.add_argument("--from", dest="from_date", default=None, help="Filter from date (yyyy-mm-dd)")
    parser.add_argument("--to", dest="to_date", default=None, help="Filter to date (yyyy-mm-dd)")
    parser.add_argument(
        "--fetch-dates",
        action="store_true",
        help="Fetch each article page to get publish date (slower)",
    )
    parser.add_argument(
        "--no-date-filter",
        action="store_true",
        help="Include all scraped items even without timestamp (for --from/--to to work, use --fetch-dates)",
    )
    args = parser.parse_args()

    cfg = load_config()
    max_pages = args.max_pages if args.max_pages is not None else cfg.get("ARCHIVE_MAX_PAGES", 15)
    from_date = args.from_date or cfg.get("BACKTEST_START_DATE")
    to_date = args.to_date or cfg.get("BACKTEST_END_DATE")

    logger.info("Scraping up to %s MoneyControl archive pages...", max_pages)
    items = scrape_archive(
        max_pages=max_pages,
        fetch_date_from_article=args.fetch_dates,
        delay_between_pages=cfg.get("ARCHIVE_DELAY_BETWEEN_PAGES", 1.0),
        article_delay_sec=cfg.get("ARCHIVE_ARTICLE_DELAY", 1.2),
    )
    logger.info("Scraped %s headlines", len(items))

    if from_date and to_date and not args.no_date_filter:
        items = filter_by_date_range(items, from_date, to_date)
        logger.info("After date filter [%s, %s]: %s items", from_date, to_date, len(items))

    # For backtest we need timestamp; omit items without timestamp unless no-date-filter
    if not args.no_date_filter:
        with_ts = [i for i in items if i.timestamp_iso]
        if len(with_ts) < len(items):
            logger.info("Items with timestamp: %s (dropped %s without)", len(with_ts), len(items) - len(with_ts))
        items = with_ts

    data = to_backtest_json(items)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info("Wrote %s headlines to %s", len(data), out_path)


if __name__ == "__main__":
    main()
