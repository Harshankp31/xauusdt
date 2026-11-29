# XAUUSD Trading Strategy & Dashboard

## Strategy Rules
- **Trend Filter:** 1H `51 EMA` (`close > ema51` for BUY bias, `close < ema51` for SELL bias)
- **Execution:** 15m `51 EMA` pullback and breakout
- **Stop-Loss (SL):** Candle high/low, capped at max `20` points
- **Target (TG):** `40` points
- **Daily Risk Limit:** Max `3` full SL trades per day

## Files
- `requirements.txt` — Python dependencies (`streamlit`, `pandas`, `numpy`, `requests`)
- `app.py` / `xauusd_app.py` — Streamlit dashboard for backtesting and live paper monitoring
