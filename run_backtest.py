"""
Run backtest from command line.
Usage:
  With Zerodha historical API (recommended):
    python run_backtest.py --kite [--symbol RELIANCE] [--from 2024-01-01] [--to 2024-01-31] [--signals path/to/signals.json]
  With CSV:
    python run_backtest.py --ohlc path/to/ohlc_1min.csv [--signals path/to/signals.json]
Signals JSON: list of {"timestamp": "ISO datetime", "signal": 1|-1|0, "headline": "optional"}.
"""

import argparse
import json
from pathlib import Path

from src.backtest import (
    load_ohlc_csv,
    run_backtest,
    format_report,
    save_trade_log_csv,
    OHLCBar,
)
from src.config_loader import load_config


def load_signals_json(path: Path) -> list[dict]:
    """Load signals from JSON file."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("signals", [])


def get_bars_kite(symbol: str, exchange: str, from_date: str, to_date: str) -> list[OHLCBar]:
    """Fetch 1-minute OHLC from Zerodha Kite; uses config for API credentials."""
    from src.broker import create_kite
    from src.kite_historical import fetch_ohlc_for_symbol

    kite = create_kite()
    return fetch_ohlc_for_symbol(kite, symbol, exchange, from_date, to_date)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run backtest with OHLC and signals")
    parser.add_argument("--ohlc", default=None, help="Path to 1-min OHLC CSV (omit if using --kite)")
    parser.add_argument("--kite", action="store_true", help="Fetch OHLC from Zerodha historical API")
    parser.add_argument("--signals", default=None, help="Path to signals JSON (optional)")
    parser.add_argument("--symbol", default=None, help="Symbol (default from config TRADING_SYMBOL)")
    parser.add_argument("--from", dest="from_date", default=None, help="Backtest start date (yyyy-mm-dd)")
    parser.add_argument("--to", dest="to_date", default=None, help="Backtest end date (yyyy-mm-dd)")
    parser.add_argument("--out-csv", default=None, help="Save trade log to this CSV path")
    args = parser.parse_args()

    cfg = load_config()
    symbol = args.symbol or cfg.get("TRADING_SYMBOL", "RELIANCE")
    exchange = cfg.get("TRADING_EXCHANGE", "NSE")
    from_date = args.from_date or cfg.get("BACKTEST_START_DATE", "2024-01-01")
    to_date = args.to_date or cfg.get("BACKTEST_END_DATE", "2024-12-31")

    if args.kite:
        bars = get_bars_kite(symbol, exchange, from_date, to_date)
    elif args.ohlc:
        bars = load_ohlc_csv(args.ohlc)
    else:
        parser.error("Provide either --ohlc <path> or --kite to fetch from Zerodha")

    if not bars:
        print("No OHLC bars available.")
        return

    if args.signals:
        signals = load_signals_json(Path(args.signals))
    else:
        # Demo: one Buy at first bar, one Sell at 10th bar
        signals = [
            {"timestamp": bars[0].timestamp.isoformat(), "signal": 1},
            {"timestamp": bars[min(10, len(bars) - 1)].timestamp.isoformat(), "signal": -1},
        ]

    report = run_backtest(bars, signals, symbol=symbol)
    print(format_report(report))
    if args.out_csv:
        save_trade_log_csv(report, args.out_csv)
        print(f"\nTrade log saved to {args.out_csv}")


if __name__ == "__main__":
    main()
