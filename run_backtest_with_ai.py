"""
Run backtest using Zerodha historical OHLC and AI sentiment on headlines.
Produces trades with headlines for training. Optionally fine-tunes the model from backtest outcomes.
Usage:
  python run_backtest_with_ai.py --headlines data/headlines.json [--train]
Headlines JSON: list of {"timestamp": "ISO datetime", "headline": "text"}.
OHLC is fetched from Kite (config: BACKTEST_START_DATE, BACKTEST_END_DATE, TRADING_SYMBOL).
"""

import argparse
import json
import logging
from pathlib import Path

from src.config_loader import load_config
from src.broker import create_kite
from src.kite_historical import fetch_ohlc_for_symbol
from src.ai_engine import analyze_sentiment
from src.backtest import run_backtest, format_report, save_trade_log_csv
from src.train_from_backtest import train_from_report

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_headlines(path: Path) -> list[dict]:
    """Load list of {timestamp, headline} from JSON."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return data.get("headlines", data.get("items", []))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backtest with AI sentiment and Zerodha OHLC; optionally train model"
    )
    parser.add_argument("--headlines", required=True, help="JSON file with [{timestamp, headline}]")
    parser.add_argument("--train", action="store_true", help="Fine-tune model from backtest outcomes")
    parser.add_argument("--out-csv", default=None, help="Save trade log CSV")
    parser.add_argument("--symbol", default=None, help="Override config TRADING_SYMBOL")
    parser.add_argument("--from", dest="from_date", default=None, help="Override BACKTEST_START_DATE")
    parser.add_argument("--to", dest="to_date", default=None, help="Override BACKTEST_END_DATE")
    args = parser.parse_args()

    cfg = load_config()
    symbol = args.symbol or cfg["TRADING_SYMBOL"]
    exchange = cfg["TRADING_EXCHANGE"]
    from_date = args.from_date or cfg["BACKTEST_START_DATE"]
    to_date = args.to_date or cfg["BACKTEST_END_DATE"]

    headlines_list = load_headlines(Path(args.headlines))
    if not headlines_list:
        logger.error("No headlines in %s", args.headlines)
        return

    texts = [h.get("headline", h.get("text", "")) for h in headlines_list]
    results = analyze_sentiment(texts)
    threshold = cfg["CONFIDENCE_THRESHOLD"]
    signals = []
    for i, (h, res) in enumerate(zip(headlines_list, results)):
        if res.score < threshold or res.signal == 0:
            continue
        ts = h.get("timestamp", "")
        if not ts:
            continue
        signals.append({
            "timestamp": ts,
            "signal": res.signal,
            "headline": texts[i],
        })

    if not signals:
        logger.warning("No signals above confidence threshold %.2f", threshold)
        return

    kite = create_kite()
    bars = fetch_ohlc_for_symbol(kite, symbol, exchange, from_date, to_date)
    if not bars:
        logger.error("No OHLC from Kite for %s %s–%s", symbol, from_date, to_date)
        return

    report = run_backtest(bars, signals, symbol=symbol)
    print(format_report(report))

    if args.out_csv:
        save_trade_log_csv(report, args.out_csv)
        logger.info("Trade log saved to %s", args.out_csv)

    if args.train:
        trades_with_headlines = [t for t in report.trades if t.headline and t.headline.strip()]
        if not trades_with_headlines:
            logger.warning("No trades with headlines; skip training")
        else:
            out_path = train_from_report(
                report,
                epochs=cfg.get("TRAIN_EPOCHS", 3),
                batch_size=cfg.get("TRAIN_BATCH_SIZE", 8),
                learning_rate=cfg.get("TRAIN_LEARNING_RATE", 2e-5),
                val_ratio=cfg.get("TRAIN_VAL_RATIO", 0.15),
            )
            logger.info("Model fine-tuned and saved to %s", out_path)


if __name__ == "__main__":
    main()
