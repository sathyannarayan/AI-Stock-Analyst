"""
Zerodha Kite Connect execution module.
Authenticate, size positions, enforce MAX_BUDGET, place MIS market orders with SL/TP.
"""

import logging
from typing import Any

from kiteconnect import KiteConnect

from src.config_loader import load_config

logger = logging.getLogger(__name__)


def _get_config() -> dict[str, Any]:
    return load_config()


def create_kite(
    api_key: str | None = None,
    access_token: str | None = None,
) -> KiteConnect:
    """
    Create and return an authenticated KiteConnect instance.

    Args:
        api_key: Override config API key if provided.
        access_token: Override config access token if provided.

    Returns:
        Logged-in KiteConnect instance.

    Raises:
        Exception: On auth or network failure.
    """
    cfg = _get_config()
    key = api_key or cfg["ZERODHA_API_KEY"]
    token = access_token or cfg["ZERODHA_ACCESS_TOKEN"]
    if not key or not token:
        raise ValueError("ZERODHA_API_KEY and ZERODHA_ACCESS_TOKEN must be set in config")
    kite = KiteConnect(api_key=key)
    kite.set_access_token(token)
    return kite


def get_current_price(kite: KiteConnect, symbol: str, exchange: str = "NSE") -> float:
    """
    Fetch last traded price for the instrument.

    Args:
        kite: KiteConnect instance.
        symbol: Trading symbol (e.g. RELIANCE, TATAMOTORS).
        exchange: Exchange (default NSE).

    Returns:
        Last price as float.
    """
    key = f"{exchange}:{symbol}"
    quote = kite.quote([key])
    if key not in quote:
        raise ValueError(f"No quote for {key}")
    return float(quote[key]["last_price"])


def compute_quantity(
    current_price: float,
    max_budget: float | None = None,
    max_allocation_pct: float | None = None,
) -> int:
    """
    Compute position size (number of shares) from budget and allocation.

    Quantity = floor((MAX_BUDGET * MAX_ALLOCATION_PER_TRADE / 100) / current_price).
    Minimum 1 if allocation allows any size.

    Args:
        current_price: Current stock price.
        max_budget: Override from config if provided.
        max_allocation_pct: Override from config if provided.

    Returns:
        Integer quantity >= 0.
    """
    cfg = _get_config()
    budget = max_budget if max_budget is not None else cfg["MAX_BUDGET"]
    pct = max_allocation_pct if max_allocation_pct is not None else cfg["MAX_ALLOCATION_PER_TRADE"]
    if current_price <= 0:
        return 0
    capital_for_trade = budget * (pct / 100.0)
    qty = int(capital_for_trade / current_price)
    return max(0, qty)


def get_total_position_value(kite: KiteConnect) -> float:
    """
    Sum notional value of all open positions (long + short).
    Used to enforce MAX_BUDGET.

    Returns:
        Total absolute exposure in INR (sum of |quantity * avg_price| or use LTP).
    """
    positions = kite.positions()
    total = 0.0
    # positions can be {"net": [...]} or list
    if isinstance(positions, dict) and "net" in positions:
        positions = positions["net"]
    for p in positions:
        qty = int(p.get("quantity", 0) or 0)
        if qty == 0:
            continue
        # Use average price; if not present use last_price from quote
        avg = float(p.get("average_price") or p.get("last_price") or 0)
        if avg <= 0:
            try:
                avg = get_current_price(kite, p.get("tradingsymbol", ""), p.get("exchange", "NSE"))
            except Exception:
                continue
        total += abs(qty * avg)
    return total


def can_place_trade(kite: KiteConnect, additional_value: float) -> bool:
    """
    Hard check: (current total position value + additional_value) <= MAX_BUDGET.

    Args:
        kite: KiteConnect instance.
        additional_value: INR value of the new trade (qty * price).

    Returns:
        True if placing this trade keeps total <= MAX_BUDGET.
    """
    cfg = _get_config()
    max_budget = cfg["MAX_BUDGET"]
    current = get_total_position_value(kite)
    return (current + additional_value) <= max_budget


def place_mis_market_order(
    kite: KiteConnect,
    symbol: str,
    exchange: str,
    transaction_type: str,
    quantity: int,
    stop_loss_pct: float | None = None,
    take_profit_pct: float | None = None,
) -> dict[str, Any]:
    """
    Place intraday (MIS) market order and attach SL and TP as separate orders.

    Args:
        kite: KiteConnect instance.
        symbol: Trading symbol.
        exchange: Exchange (e.g. NSE).
        transaction_type: BUY or SELL.
        quantity: Number of shares.
        stop_loss_pct: Stop loss percentage (from config if None).
        take_profit_pct: Take profit percentage (from config if None).

    Returns:
        Dict with order_id (entry), sl_order_id, tp_order_id (if placed).
    """
    cfg = _get_config()
    sl_pct = stop_loss_pct if stop_loss_pct is not None else cfg["STOP_LOSS_PCT"]
    tp_pct = take_profit_pct if take_profit_pct is not None else cfg["TAKE_PROFIT_PCT"]

    price = get_current_price(kite, symbol, exchange)
    entry_order_id = kite.place_order(
        tradingsymbol=symbol,
        exchange=exchange,
        transaction_type=transaction_type,
        quantity=quantity,
        product=KiteConnect.PRODUCT_MIS,
        variety=KiteConnect.VARIETY_REGULAR,
        order_type=KiteConnect.ORDER_TYPE_MARKET,
        validity=KiteConnect.VALIDITY_DAY,
    )
    result: dict[str, Any] = {"order_id": entry_order_id, "sl_order_id": None, "tp_order_id": None}

    exit_side = "SELL" if transaction_type == "BUY" else "BUY"
    # SL: trigger and price below entry for long, above entry for short
    if transaction_type == "BUY":
        sl_price = round(price * (1 - sl_pct / 100), 2)
        tp_price = round(price * (1 + tp_pct / 100), 2)
    else:
        sl_price = round(price * (1 + sl_pct / 100), 2)
        tp_price = round(price * (1 - tp_pct / 100), 2)

    try:
        sl_order_id = kite.place_order(
            tradingsymbol=symbol,
            exchange=exchange,
            transaction_type=exit_side,
            quantity=quantity,
            product=KiteConnect.PRODUCT_MIS,
            variety=KiteConnect.VARIETY_REGULAR,
            order_type=KiteConnect.ORDER_TYPE_SL,
            trigger_price=sl_price,
            price=sl_price,
            validity=KiteConnect.VALIDITY_DAY,
        )
        result["sl_order_id"] = sl_order_id
    except Exception as e:
        logger.warning("SL order failed: %s", e)

    try:
        tp_order_id = kite.place_order(
            tradingsymbol=symbol,
            exchange=exchange,
            transaction_type=exit_side,
            quantity=quantity,
            product=KiteConnect.PRODUCT_MIS,
            variety=KiteConnect.VARIETY_REGULAR,
            order_type=KiteConnect.ORDER_TYPE_LIMIT,
            price=tp_price,
            validity=KiteConnect.VALIDITY_DAY,
        )
        result["tp_order_id"] = tp_order_id
    except Exception as e:
        logger.warning("TP order failed: %s", e)

    return result


def execute_trade(
    kite: KiteConnect,
    symbol: str,
    exchange: str,
    signal: int,
    quantity: int | None = None,
) -> dict[str, Any] | None:
    """
    Execute a single trade if budget allows. Signal: 1=Buy, -1=Sell, 0=Hold (no trade).

    Args:
        kite: KiteConnect instance.
        symbol: Trading symbol.
        exchange: Exchange.
        signal: 1 (Buy), -1 (Sell), 0 (Hold).
        quantity: Override; if None, computed from config and current price.

    Returns:
        Order result dict from place_mis_market_order, or None if no trade (Hold or budget/size check failed).
    """
    if signal == 0:
        return None

    try:
        price = get_current_price(kite, symbol, exchange)
    except Exception as e:
        logger.error("Failed to get price for %s: %s", symbol, e)
        return None

    qty = quantity if quantity is not None else compute_quantity(price)
    if qty < 1:
        logger.warning("Computed quantity 0 for %s at %s", symbol, price)
        return None

    value = qty * price
    if not can_place_trade(kite, value):
        logger.warning("Trade would exceed MAX_BUDGET: %s %s INR", symbol, value)
        return None

    transaction_type = "BUY" if signal == 1 else "SELL"
    return place_mis_market_order(
        kite=kite,
        symbol=symbol,
        exchange=exchange,
        transaction_type=transaction_type,
        quantity=qty,
    )
