# AI Stock Analyst

An automated, AI-driven stock trading bot for Indian markets. It scrapes live news from MoneyControl, scores sentiment with a local FinBERT-India model (Apple Silicon–friendly), executes trades via Zerodha Kite Connect, and supports backtesting with Zerodha historical data and model training from backtest outcomes.

---

## Features

- **News scraping** – MoneyControl Business/Stocks (and archive) with Safari-like headers
- **AI sentiment** – FinBERT-India (Vansh180/FinBERT-India-v1) on MPS/CPU; outputs Buy (1), Sell (-1), Hold (0)
- **Zerodha execution** – MIS orders with dynamic position sizing, budget cap, and SL/TP
- **Backtesting** – 1-minute OHLC from Zerodha historical API; slippage and brokerage; Win Rate, Max Drawdown, Net Profit, trade log
- **Training from backtest** – Fine-tune the sentiment model on backtest outcomes (headline → PnL → label)
- **Archive headlines** – Fetch real MoneyControl archive headlines (with optional publish dates) for backtesting

All parameters are driven by **`config.yaml`** (no hardcoded trading logic).

---

## Requirements

- Python 3.10+
- Apple Silicon Mac (MPS) or any machine (CPU)
- Zerodha Kite Connect API key and access token (for live trading and historical data)

---

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/sathyannarayan/AI-Stock-Analyst.git
   cd AI-Stock-Analyst
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python3 -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure**
   - Copy or edit `config.yaml`.
   - Set `ZERODHA_API_KEY`, `ZERODHA_ACCESS_TOKEN`, and `ZERODHA_API_SECRET` for live trading and historical backtests.
   - Set `TRADING_SYMBOL` and `TRADING_EXCHANGE` (e.g. RELIANCE, NSE).
   - Adjust `MAX_BUDGET`, `CONFIDENCE_THRESHOLD`, `STOP_LOSS_PCT`, `TAKE_PROFIT_PCT`, and backtest dates as needed.

---

## How to Run

### 1. Live trading bot (scrape → sentiment → trade)

Runs on an interval (e.g. every 15 minutes), scrapes headlines, runs AI sentiment, and places Zerodha MIS orders when confidence is above threshold.

```bash
python main.py
```

**Expected results:** Logs in console and in `logs/ai_stock_trader.log`. When headlines cross the confidence threshold, you’ll see trade messages (e.g. “Trade executed: RELIANCE signal=1 order_id=…”). Ensure Zerodha credentials and market hours for real orders.

---

### 2. Backtest with Zerodha historical OHLC

Uses Kite historical API for 1-minute bars (no CSV needed). Optional signals JSON; without it, a small demo signal set is used.

```bash
python run_backtest.py --kite --symbol RELIANCE --from 2024-01-01 --to 2024-01-31 --out-csv reports/trades.csv
```

**Expected results:** Printed backtest report (Total Trades, Win Rate, Net Profit, Max Drawdown) and a trade log CSV at `reports/trades.csv`. Minute data is limited to the last 60 days per request from Kite.

---

### 3. Fetch archive headlines for backtesting

Pulls real MoneyControl headlines and optionally their publish dates.

```bash
python run_fetch_archive_headlines.py --out data/headlines.json --max-pages 20 --fetch-dates --from 2024-01-01 --to 2024-01-31
```

**Expected results:** `data/headlines.json` with `[{ "timestamp", "headline", "url" }, ...]`. Use `--fetch-dates` when you need dates for filtering (slower).

---

### 4. Backtest with AI + archive headlines (and optional training)

Uses headlines JSON, runs sentiment, fetches OHLC from Kite, runs backtest, and can fine-tune the model from outcomes.

```bash
python run_backtest_with_ai.py --headlines data/headlines.json --train --out-csv logs/trades.csv
```

**Expected results:** Backtest report in the console, `logs/trades.csv` with a per-trade log (including headline). With `--train`, a fine-tuned model is saved under `FINETUNED_MODEL_PATH` in config; the next runs (and `main.py`) can use it automatically if that path exists.

---

### 5. Backtest from CSV OHLC (no Kite)

If you have your own 1-minute OHLC CSV (`timestamp`, `open`, `high`, `low`, `close`):

```bash
python run_backtest.py --ohlc path/to/ohlc.csv --signals path/to/signals.json --out-csv reports/trades.csv
```

**Expected results:** Same style backtest report and CSV. Signals JSON: `[{ "timestamp": "ISO datetime", "signal": 1|-1|0, "headline": "optional" }]`.

---

## Project layout

| Path | Purpose |
|------|--------|
| `config.yaml` | All trading, backtest, and API parameters |
| `main.py` | Live bot loop: scrape → sentiment → Zerodha trades |
| `run_backtest.py` | Backtest CLI (Kite or CSV OHLC) |
| `run_backtest_with_ai.py` | Backtest with headlines + AI; optional training |
| `run_fetch_archive_headlines.py` | Fetch MoneyControl archive → JSON for backtest |
| `src/config_loader.py` | Load and validate config |
| `src/scraper.py` | MoneyControl live headlines |
| `src/moneycontrol_archive.py` | MoneyControl archive listing + optional article dates |
| `src/ai_engine.py` | FinBERT-India sentiment (MPS/CPU); optional finetuned model |
| `src/broker.py` | Zerodha auth, position sizing, MIS orders with SL/TP |
| `src/kite_historical.py` | Zerodha 1-minute OHLC for backtest |
| `src/backtest.py` | Backtest engine, report, trade log |
| `src/train_from_backtest.py` | Fine-tune model from backtest outcomes |

---

## License

Use and modify as needed. Trading and scraping are at your own risk; ensure compliance with Zerodha and MoneyControl terms.
