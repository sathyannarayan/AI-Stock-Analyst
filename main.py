"""
Orchestrator: run scraper on interval, run AI sentiment, execute trades via Zerodha
when confidence >= threshold. All parameters from config.
"""

import logging
import sys
import time
from pathlib import Path

from src.config_loader import load_config
from src.scraper import scrape_headlines, NewsItem
from src.ai_engine import analyze_sentiment, filter_by_confidence, SentimentResult
from src.broker import create_kite, execute_trade


def setup_logging() -> None:
    """Configure logging from config (LOG_LEVEL, LOG_DIR)."""
    cfg = load_config()
    level = getattr(logging, cfg["LOG_LEVEL"].upper(), logging.INFO)
    log_dir = Path(cfg["LOG_DIR"])
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "ai_stock_trader.log"

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )


def run_cycle(symbol: str | None = None, exchange: str | None = None) -> None:
    """
    One cycle: scrape -> sentiment -> filter by confidence -> execute trades.
    Uses first qualifying headline per signal; symbol can be extended later to map from headline.
    """
    cfg = load_config()
    symbol = symbol or cfg.get("TRADING_SYMBOL", "RELIANCE")
    exchange = exchange or cfg.get("TRADING_EXCHANGE", "NSE")
    threshold = cfg["CONFIDENCE_THRESHOLD"]

    headlines_items: list[NewsItem] = scrape_headlines()
    if not headlines_items:
        logging.getLogger(__name__).info("No headlines scraped this cycle.")
        return

    texts = [n.headline for n in headlines_items]
    results: list[SentimentResult] = analyze_sentiment(texts)
    filtered = filter_by_confidence(results, threshold=threshold)

    if not filtered:
        logging.getLogger(__name__).info(
            "No headlines above confidence threshold %.2f.", threshold
        )
        return

    kite = create_kite()
    for idx, res in filtered:
        if res.signal == 0:
            continue
        # Trade the chosen symbol (in production, could map headline -> symbol)
        outcome = execute_trade(kite, symbol=symbol, exchange=exchange, signal=res.signal)
        if outcome:
            logging.getLogger(__name__).info(
                "Trade executed: %s signal=%s order_id=%s",
                symbol, res.signal, outcome.get("order_id"),
            )


def main() -> None:
    """Loop: run cycle every SCRAPE_INTERVAL_MINS."""
    setup_logging()
    log = logging.getLogger(__name__)
    cfg = load_config()
    interval_secs = cfg["SCRAPE_INTERVAL_MINS"] * 60

    log.info("Starting AI Stock Trader; interval=%s min", cfg["SCRAPE_INTERVAL_MINS"])
    while True:
        try:
            run_cycle()
        except Exception as e:
            log.exception("Cycle failed: %s", e)
        time.sleep(interval_secs)


if __name__ == "__main__":
    main()
