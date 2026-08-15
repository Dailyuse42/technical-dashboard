# Technical Analysis Dashboard

Enter any ticker, get a full technical read: trend structure, RSI, MACD,
ADX/DI, EMA stack, weekly trend, volume/OBV, ATR, relative strength vs
sector and S&P 500, support/resistance levels, and a risk/reward
calculator you drive yourself.

Data comes from Yahoo Finance via `yfinance` (free, no API key needed) —
the same data source `../snaptrade-backend/market_data.py` already uses.

## What this deliberately does NOT do

No buy/sell/hold calls, no price targets, no "enter now" verdicts, no
position-sizing recommendations, no ranked trade scenarios. Every number
on the page is a standard, disclosed calculation from historical price
data — RSI, MACD, ADX, moving averages, ATR, swing-point structure,
relative-strength returns. The "Technical Condition Score" is a
composite of those same numbers, presented as a description of current
conditions, not a rating of quality or a signal to act on. The
risk/reward calculator only computes the ratio for whatever entry/stop/
target *you* type in — it never suggests levels.

This boundary is intentional, not a placeholder to fill in later: it
mirrors the same principle already established in
`../snaptrade-backend/market_data.py` and `risk_analytics.py`.

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Or via the `.claude/launch.json` preview config (`technical-dashboard`).

## Files

- `app.py` — Streamlit UI: ticker search, all chart/metric sections
- `indicators.py` — RSI, MACD, ADX/DI, ATR, EMA/SMA/WMA, OBV, swing-point
  structure detection, relative-strength table, R/R calculator, and the
  technical condition score
- `data.py` — yfinance data access (OHLCV history, snapshot, sector→ETF
  mapping, benchmark closes), cached 1hr via `st.cache_data`
