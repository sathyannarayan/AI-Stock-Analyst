"""
Zerodha Kite Connect historical data for backtesting.
Fetches 1-minute OHLC via historical_data API and returns list[OHLCBar].
Note: Kite allows minute data only for the last 60 days per request.
"""

import logging
from datetime import datetime, timedelta
from typing import Any

from kiteconnect import KiteConnect

from src.backtest import OHLCBar

logger = logging.getLogger(__name__)


def get_instrument_token(kite: KiteConnect, symbol: str, exchange: str = "NSE") -> int:
    """
    Resolve instrument_token from exchange and tradingsymbol.

    Args:
        kite: KiteConnect instance.
        symbol: Trading symbol (e.g. RELIANCE, TATAMOTORS).
        exchange: Exchange (NSE, BSE).

    Returns:
        instrument_token for use with historical_data.

    Raises:
        ValueError: If instrument not found.
    """
    instruments: list[dict[str, Any]] = kite.instruments(exchange)
    symbol_upper = (symbol or "").strip().upper()
    for inst in instruments:
        if (inst.get("tradingsymbol") or "").strip().upper() == symbol_upper:
            return int(inst["instrument_token"])
    raise ValueError(f"Instrument not found: {exchange}:{symbol}")


def fetch_ohlc_bars(
    kite: KiteConnect,
    instrument_token: int,
    from_date: datetime | str,
    to_date: datetime | str,
    interval: str = "minute",
) -> list[OHLCBar]:
    """
    Fetch historical candles from Kite and convert to list[OHLCBar].

    Args:
        kite: KiteConnect instance.
        instrument_token: From get_instrument_token().
        from_date: Start datetime (or 'yyyy-mm-dd HH:MM:SS').
        to_date: End datetime (or 'yyyy-mm-dd HH:MM:SS').
        interval: 'minute' or 'minute' (Kite: minute, 3minute, 5minute, day, etc.).

    Returns:
        List of OHLCBar sorted by timestamp. Kite returns date, open, high, low, close, volume.
    """
    if isinstance(from_date, str):
        from_date = datetime.strptime(from_date.strip()[:19], "%Y-%m-%d %H:%M:%S")
    if isinstance(to_date, str):
        to_date = datetime.strptime(to_date.strip()[:19], "%Y-%m-%d %H:%M:%S")

    raw = kite.historical_data(
        instrument_token,
        from_date,
        to_date,
        interval=interval,
    )
    bars: list[OHLCBar] = []
    for r in raw:
        ts = r["date"]
        if hasattr(ts, "to_pydatetime"):
            ts = ts.to_pydatetime()
        elif hasattr(ts, "timestamp"):
            ts = datetime.fromtimestamp(ts.timestamp())
        bars.append(
            OHLCBar(
                timestamp=ts,
                open=float(r["open"]),
                high=float(r["high"]),
                low=float(r["low"]),
                close=float(r["close"]),
            )
        )
    bars.sort(key=lambda b: b.timestamp)
    return bars


def fetch_ohlc_for_symbol(
    kite: KiteConnect,
    symbol: str,
    exchange: str,
    from_date: datetime | str,
    to_date: datetime | str,
    interval: str = "minute",
    max_days_per_chunk: int = 60,
) -> list[OHLCBar]:
    """
    Fetch 1-minute OHLC for a symbol by resolving token and chunking if needed.
    Kite limits minute data to 60 days per request; we chunk by max_days_per_chunk.

    Args:
        kite: KiteConnect instance.
        symbol: Trading symbol.
        exchange: Exchange.
        from_date: Start date.
        to_date: End date.
        interval: Candle interval.
        max_days_per_chunk: Split requests into chunks of this many days.

    Returns:
        Combined list of OHLCBar sorted by timestamp.
    """
    token = get_instrument_token(kite, symbol, exchange)
    if isinstance(from_date, str):
        from_date = datetime.strptime(from_date.strip()[:10], "%Y-%m-%d")
    if isinstance(to_date, str):
        to_date = datetime.strptime(to_date.strip()[:10], "%Y-%m-%d")
    # Ensure we have datetime for .replace()
    if not hasattr(from_date, "hour"):
        from_date = datetime.combine(from_date, datetime.min.time())
    if not hasattr(to_date, "hour"):
        to_date = datetime.combine(to_date, datetime.min.time())

    all_bars: list[OHLCBar] = []
    current = from_date
    while current < to_date:
        chunk_end = min(current + timedelta(days=max_days_per_chunk), to_date)
        from_ts = current.replace(hour=9, minute=15, second=0, microsecond=0)
        to_ts = chunk_end.replace(hour=15, minute=30, second=0, microsecond=0)
        try:
            bars = fetch_ohlc_bars(kite, token, from_ts, to_ts, interval=interval)
            all_bars.extend(bars)
            logger.info("Fetched %s bars for %s from %s to %s", len(bars), symbol, from_ts, to_ts)
        except Exception as e:
            logger.warning("Chunk failed %s to %s: %s", from_ts, to_ts, e)
        current = chunk_end
    all_bars.sort(key=lambda b: b.timestamp)
    return all_bars
