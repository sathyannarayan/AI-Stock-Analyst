"""
Custom backtesting framework for AI-driven trading.
Simulates trades from historical news timestamps + 1-minute OHLC data,
with slippage and Zerodha brokerage. Outputs Win Rate, Max Drawdown, Net Profit, trade log.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config_loader import load_config

logger = logging.getLogger(__name__)


@dataclass
class OHLCBar:
    """Single 1-minute OHLC bar."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float


@dataclass
class BacktestTrade:
    """One simulated trade."""

    entry_time: datetime
    exit_time: datetime
    side: str  # "BUY" | "SELL"
    symbol: str
    quantity: int
    entry_price: float
    exit_price: float
    exit_reason: str  # "SL" | "TP" | "EOD" etc.
    pnl: float
    brokerage: float
    slippage_cost: float
    net_pnl: float
    headline: str | None = None  # Optional: for training from backtest outcomes


@dataclass
class BacktestReport:
    """Aggregate backtest results."""

    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    net_profit: float
    max_drawdown: float
    max_drawdown_pct: float
    trades: list[BacktestTrade] = field(default_factory=list)


def _get_config() -> dict[str, Any]:
    return load_config()


def load_ohlc_csv(
    path: str | Path,
    timestamp_col: str = "timestamp",
    open_col: str = "open",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
) -> list[OHLCBar]:
    """
    Load 1-minute OHLC from CSV. Expects columns: timestamp, open, high, low, close.
    timestamp can be parseable datetime string or Unix ms.

    Returns:
        List of OHLCBar sorted by timestamp.
    """
    import pandas as pd

    df = pd.read_csv(path)
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    bars: list[OHLCBar] = []
    for _, row in df.iterrows():
        bars.append(
            OHLCBar(
                timestamp=row[timestamp_col].to_pydatetime(),
                open=float(row[open_col]),
                high=float(row[high_col]),
                low=float(row[low_col]),
                close=float(row[close_col]),
            )
        )
    bars.sort(key=lambda b: b.timestamp)
    return bars


def _find_bar_at_or_after(bars: list[OHLCBar], t: datetime) -> OHLCBar | None:
    """Return first bar with timestamp >= t."""
    for b in bars:
        if b.timestamp >= t:
            return b
    return None


def _bar_index(bars: list[OHLCBar], bar: OHLCBar) -> int:
    """Return index of bar by timestamp (robust when bar is from same list)."""
    for i, b in enumerate(bars):
        if b.timestamp == bar.timestamp:
            return i
    return 0


def _apply_slippage(price: float, pct: float, is_buy: bool) -> float:
    """Apply slippage: buy gets worse (higher), sell gets worse (lower)."""
    if is_buy:
        return price * (1 + pct / 100)
    return price * (1 - pct / 100)


def run_backtest(
    bars: list[OHLCBar],
    signals: list[dict[str, Any]],
    symbol: str = "SYMBOL",
    slippage_pct: float | None = None,
    brokerage_per_order: float | None = None,
    stop_loss_pct: float | None = None,
    take_profit_pct: float | None = None,
    max_allocation_pct: float | None = None,
    max_budget: float | None = None,
) -> BacktestReport:
    """
    Run backtest: for each signal, align to next bar, enter, then exit on SL/TP or EOD.

    signals: list of dicts with keys:
        - timestamp: datetime or str (news/signal time)
        - signal: 1 (Buy), -1 (Sell), 0 (Hold)
        - confidence: float (optional; caller can pre-filter by threshold)
        - headline: str (optional; stored in BacktestTrade for training)

    Entry: first bar at or after signal timestamp; entry_price = open (with slippage).
    Exit: same bar or subsequent bars: check if SL or TP hit (using high/low), else EOD.
    SL/TP computed from entry_price and config percentages.
    """
    cfg = _get_config()
    slip = slippage_pct if slippage_pct is not None else cfg["BACKTEST_SLIPPAGE_PCT"]
    brokerage = brokerage_per_order if brokerage_per_order is not None else cfg["BACKTEST_BROKERAGE_PER_ORDER"]
    sl_pct = stop_loss_pct if stop_loss_pct is not None else cfg["STOP_LOSS_PCT"]
    tp_pct = take_profit_pct if take_profit_pct is not None else cfg["TAKE_PROFIT_PCT"]
    budget = max_budget or cfg["MAX_BUDGET"]
    alloc_pct = max_allocation_pct or cfg["MAX_ALLOCATION_PER_TRADE"]

    trades: list[BacktestTrade] = []
    equity_curve: list[float] = [0.0]
    peak = 0.0
    max_dd = 0.0
    max_dd_pct = 0.0

    for sig in signals:
        ts = sig.get("timestamp")
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        signal = int(sig.get("signal", 0))
        if signal == 0:
            continue

        entry_bar = _find_bar_at_or_after(bars, ts)
        if not entry_bar:
            continue

        is_buy = signal == 1
        entry_price = _apply_slippage(entry_bar.open, slip, is_buy)
        capital = budget * (alloc_pct / 100.0)
        quantity = max(1, int(capital / entry_price))

        if is_buy:
            sl_price = entry_price * (1 - sl_pct / 100)
            tp_price = entry_price * (1 + tp_pct / 100)
        else:
            sl_price = entry_price * (1 + sl_pct / 100)
            tp_price = entry_price * (1 - tp_pct / 100)

        exit_price: float | None = None
        exit_time: datetime | None = None
        exit_reason = "EOD"

        # Scan bars from entry_bar onward for SL/TP hit
        idx = _bar_index(bars, entry_bar)
        for i in range(idx, len(bars)):
            b = bars[i]
            if is_buy:
                if b.low <= sl_price:
                    exit_price = sl_price
                    exit_time = b.timestamp
                    exit_reason = "SL"
                    break
                if b.high >= tp_price:
                    exit_price = tp_price
                    exit_time = b.timestamp
                    exit_reason = "TP"
                    break
            else:
                if b.high >= sl_price:
                    exit_price = sl_price
                    exit_time = b.timestamp
                    exit_reason = "SL"
                    break
                if b.low <= tp_price:
                    exit_price = tp_price
                    exit_time = b.timestamp
                    exit_reason = "TP"
                    break

        if exit_price is None or exit_time is None:
            # EOD exit at last bar's close
            exit_bar = bars[-1]
            exit_price = _apply_slippage(exit_bar.close, slip, not is_buy)
            exit_time = exit_bar.timestamp

        # PnL
        if is_buy:
            pnl = (exit_price - entry_price) * quantity
        else:
            pnl = (entry_price - exit_price) * quantity
        slippage_cost = abs(entry_price * quantity * (slip / 100)) + abs(exit_price * quantity * (slip / 100))
        broker_cost = brokerage * 2  # entry + exit
        net_pnl = pnl - slippage_cost - broker_cost

        headline = sig.get("headline") if isinstance(sig.get("headline"), str) else None
        trades.append(
            BacktestTrade(
                entry_time=entry_bar.timestamp,
                exit_time=exit_time,
                side="BUY" if is_buy else "SELL",
                symbol=symbol,
                quantity=quantity,
                entry_price=entry_price,
                exit_price=exit_price,
                exit_reason=exit_reason,
                pnl=pnl,
                brokerage=broker_cost,
                slippage_cost=slippage_cost,
                net_pnl=net_pnl,
                headline=headline,
            )
        )
        equity_curve.append(equity_curve[-1] + net_pnl)
        peak = max(peak, equity_curve[-1])
        dd = peak - equity_curve[-1]
        if peak > 0:
            dd_pct = 100.0 * dd / peak
        else:
            dd_pct = 0.0
        max_dd = max(max_dd, dd)
        max_dd_pct = max(max_dd_pct, dd_pct)

    total = len(trades)
    winners = sum(1 for t in trades if t.net_pnl > 0)
    losers = total - winners
    win_rate = (100.0 * winners / total) if total else 0.0
    net_profit = sum(t.net_pnl for t in trades)

    return BacktestReport(
        total_trades=total,
        winning_trades=winners,
        losing_trades=losers,
        win_rate_pct=win_rate,
        net_profit=net_profit,
        max_drawdown=max_dd,
        max_drawdown_pct=max_dd_pct,
        trades=trades,
    )


def format_report(report: BacktestReport) -> str:
    """Produce a detailed performance report string."""
    lines = [
        "========== BACKTEST REPORT ==========",
        f"Total Trades:     {report.total_trades}",
        f"Winning Trades:   {report.winning_trades}",
        f"Losing Trades:    {report.losing_trades}",
        f"Win Rate:         {report.win_rate_pct:.2f}%",
        f"Net Profit:       INR {report.net_profit:.2f}",
        f"Max Drawdown:     INR {report.max_drawdown:.2f} ({report.max_drawdown_pct:.2f}%)",
        "",
        "---------- Trade Log ----------",
    ]
    for i, t in enumerate(report.trades, 1):
        lines.append(
            f"  {i}. {t.entry_time} | {t.side} {t.quantity} @ {t.entry_price:.2f} -> "
            f"exit {t.exit_price:.2f} ({t.exit_reason}) | Net PnL: {t.net_pnl:.2f}"
        )
    return "\n".join(lines)


def save_trade_log_csv(report: BacktestReport, path: str | Path) -> None:
    """Save granular trade log to CSV."""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "entry_time", "exit_time", "side", "symbol", "quantity",
                "entry_price", "exit_price", "exit_reason", "pnl", "brokerage",
                "slippage_cost", "net_pnl", "headline",
            ]
        )
        for t in report.trades:
            w.writerow(
                [
                    t.entry_time.isoformat(), t.exit_time.isoformat(), t.side, t.symbol,
                    t.quantity, t.entry_price, t.exit_price, t.exit_reason,
                    t.pnl, t.brokerage, t.slippage_cost, t.net_pnl,
                    (t.headline or ""),
                ]
            )
