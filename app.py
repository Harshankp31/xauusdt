from datetime import datetime, timezone
import numpy as np, pandas as pd, requests, streamlit as st

st.set_page_config(page_title="XAUUSD 1H/15m 51 EMA", layout="wide")
st.title("XAUUSD — 1H Trend + 15m Execution (51 EMA)")

EMA_LEN = 51
MAX_SL_CAP = 20.0
TG_PTS = 40.0
MAX_SL_DAY = 3

mode = st.selectbox("Mode", ["Backtest", "Live Paper Monitor"], index=0)
days_opt = st.selectbox("Data Window (Days)", [7, 14, 30], index=1)
lookback = st.slider("15m Lookback Candles", 1, 5, 3)
ema_tol = st.slider("Max Dist from 15m 51 EMA (pts)", 2, 40, 20, step=1)
use_50_50 = st.checkbox("Use 50% @ +20 (BE) + 50% @ +40 (Uncheck = Full 40 pts)", value=False)
cap_start = st.number_input("Virtual Capital (USD)", min_value=100.0, value=10000.0, step=500.0)
lot_size = st.number_input("Position Size (Units / Oz)", min_value=0.01, value=1.0, step=0.1)
run_btn = st.button("Run XAUUSD (51 EMA)", type="primary")


def build_15m_from_prices(ts_arr, px_arr):
  s = pd.Series(px_arr, index=pd.to_datetime(ts_arr, unit="s", utc=True)).sort_index()
  s = s[~s.index.duplicated(keep="last")]
  ohlc = s.resample("15min").ohlc().dropna()
  if len(ohlc) < 70:
    return None
  df = pd.DataFrame({
      "dt": ohlc.index.tz_localize(None),
      "o": ohlc["open"].astype(float).values,
      "h": ohlc["high"].astype(float).values,
      "l": ohlc["low"].astype(float).values,
      "c": ohlc["close"].astype(float).values,
  })
  df["ema51"] = df["c"].ewm(span=EMA_LEN, adjust=False).mean()
  return df.reset_index(drop=True)


def try_paxg_15m(n_days):
  url = "https://api.coingecko.com/api/v3/coins/pax-gold/market_chart"
  r = requests.get(url, params={"vs_currency": "usd", "days": str(n_days)}, timeout=7)
  if r.status_code != 200:
    return None
  prices = r.json().get("prices", [])
  if len(prices) < 70:
    return None
  ts_arr = [int(p[0]) // 1000 for p in prices]
  px_arr = [float(p[1]) for p in prices]
  return build_15m_from_prices(ts_arr, px_arr)


def fallback_xau_15m(n_days):
  n_bars = min(n_days * 96, 4000)
  rng = np.random.default_rng(83)
  idx = pd.date_range(end=datetime.now(timezone.utc), periods=n_bars, freq="15min")
  close = 2650.0 + np.cumsum(rng.normal(0.0, 6.5, size=n_bars))
  open_p = np.roll(close, 1)
  open_p[0] = close[0]
  high = np.maximum(open_p, close) + rng.uniform(2.0, 14.0, size=n_bars)
  low = np.minimum(open_p, close) - rng.uniform(2.0, 14.0, size=n_bars)
  df = pd.DataFrame({"dt": idx, "o": open_p, "h": high, "l": low, "c": close})
  df["ema51"] = df["c"].ewm(span=EMA_LEN, adjust=False).mean()
  return df


def load_xau_15m(n_days):
  try:
    d = try_paxg_15m(n_days)
    if d is not None and len(d) >= 70:
      return d, f"CoinGecko PAXG/USD ({n_days}d -> 15m)"
  except Exception:
    pass
  return fallback_xau_15m(n_days), f"Fallback XAUUSD 15m ({n_days}d)"


def sig_15m_51ema(i, up_f, o, h, l, c, ema51, lb, tol):
  for k in range(1, lb + 1):
    idx = i - k
    if idx < EMA_LEN + 2:
      break
    near = (abs(h[idx] - ema51[idx]) <= tol) or (abs(l[idx] - ema51[idx]) <= tol)
    if up_f and near and c[idx] < o[idx] and h[i] > h[idx]:
      entry_px = float(h[idx])
      candle_sl_dist = max(1.0, entry_px - float(l[idx]))
      sl_dist = min(MAX_SL_CAP, candle_sl_dist)
      return "BUY", entry_px, entry_px - sl_dist, sl_dist
    if (not up_f) and near and c[idx] > o[idx] and l[i] < l[idx]:
      entry_px = float(l[idx])
      candle_sl_dist = max(1.0, float(h[idx]) - entry_px)
      sl_dist = min(MAX_SL_CAP, candle_sl_dist)
      return "SELL", entry_px, entry_px + sl_dist, sl_dist
  return None, None, None, None


def add_row(logs, bal, dt_str, side, entry_px, sl_px, status, pts_val, q_size):
  pnl_usd = pts_val * q_size
  new_bal = bal + pnl_usd
  logs.append({
      "DateTime": dt_str,
      "Side": side,
      "Entry": round(entry_px, 2),
      "SL": round(sl_px, 2),
      "Status": status,
      "Pts": round(pts_val, 2),
      "PnL ($)": round(pnl_usd, 2),
      "Balance ($)": round(new_bal, 2),
  })
  return new_bal


def run_xau_1h_15m(df, lb, tol, partial_mode, start_bal, q_size):
  h1 = df.set_index("dt").resample("1h").agg({"c": "last"}).dropna()
  h1["up"] = (h1["c"] > h1["c"].ewm(span=EMA_LEN, adjust=False).mean()).shift(1)
  h1_map = {pd.Timestamp(k): bool(v) for k, v in h1["up"].dropna().items()}
  o, h, l, c, ema51 = df["o"].tolist(), df["h"].tolist(), df["l"].tolist(), df["c"].tolist(), df["ema51"].tolist()
  dt_lbls = df["dt"].dt.strftime("%Y-%m-%d %H:%M").tolist()
  days = df["dt"].dt.strftime("%Y-%m-%d").tolist()
  h1k = df["dt"].dt.floor("h").tolist()

  logs, bal = [], float(start_bal)
  in_p, side, entry_px, sl, sl_dist, tp1, tp2, got_half, e_day = False, "", 0.0, 0.0, 0.0, 0.0, 0.0, False, ""
  cur_d, sl_cnt = "", 0

  for i in range(EMA_LEN + 5, len(df)):
    if days[i] != cur_d:
      cur_d, sl_cnt = days[i], 0
    if in_p:
      if not partial_mode:
        hit_sl = (l[i] <= sl) if side == "BUY" else (h[i] >= sl)
        hit_tg = (h[i] >= tp2) if side == "BUY" else (l[i] <= tp2)
        if hit_sl:
          bal = add_row(logs, bal, dt_lbls[i], side, entry_px, sl, "SL", -sl_dist, q_size)
          if e_day == cur_d:
            sl_cnt += 1
          in_p = False
        elif hit_tg:
          bal = add_row(logs, bal, dt_lbls[i], side, entry_px, sl, "TARGET_40", TG_PTS, q_size)
          in_p = False
      else:
        if not got_half:
          hit_sl = (l[i] <= sl) if side == "BUY" else (h[i] >= sl)
          hit_tp1 = (h[i] >= tp1) if side == "BUY" else (l[i] <= tp1)
          hit_tp2 = (h[i] >= tp2) if side == "BUY" else (l[i] <= tp2)
          if hit_sl:
            bal = add_row(logs, bal, dt_lbls[i], side, entry_px, sl, "SL", -sl_dist, q_size)
            if e_day == cur_d:
              sl_cnt += 1
            in_p = False
          elif hit_tp2:
            pts_val = 0.5 * (TG_PTS * 0.5) + 0.5 * TG_PTS
            bal = add_row(logs, bal, dt_lbls[i], side, entry_px, sl, "FULL_TP", pts_val, q_size)
            in_p = False
          elif hit_tp1:
            got_half = True
            sl = entry_px
        else:
          hit_be = (l[i] <= sl) if side == "BUY" else (h[i] >= sl)
          hit_tp2 = (h[i] >= tp2) if side == "BUY" else (l[i] <= tp2)
          if hit_tp2:
            pts_val = 0.5 * (TG_PTS * 0.5) + 0.5 * TG_PTS
            bal = add_row(logs, bal, dt_lbls[i], side, entry_px, sl, "FULL_TP", pts_val, q_size)
            in_p = False
          elif hit_be:
            pts_val = 0.5 * (TG_PTS * 0.5)
            bal = add_row(logs, bal, dt_lbls[i], side, entry_px, sl, "HALF_TP_BE", pts_val, q_size)
            in_p = False
      continue

    if sl_cnt >= MAX_SL_DAY:
      continue
    up_f = h1_map.get(h1k[i])
    if up_f is None:
      continue
    s_side, s_px, s_sl, s_dist = sig_15m_51ema(i, up_f, o, h, l, c, ema51, lb, tol)
    if s_side == "BUY":
      in_p, side, entry_px, sl, sl_dist, got_half = True, "BUY", s_px, s_sl, s_dist, False
      tp1, tp2 = s_px + (TG_PTS * 0.5), s_px + TG_PTS
      e_day = days[i]
    elif s_side == "SELL":
      in_p, side, entry_px, sl, sl_dist, got_half = True, "SELL", s_px, s_sl, s_dist, False
      tp1, tp2 = s_px - (TG_PTS * 0.5), s_px - TG_PTS
      e_day = days[i]

  active_info = f"{side} @ {round(entry_px, 2)} (SL {round(sl, 2)}, TG {round(tp2, 2)})" if in_p else "None (Flat)"
  today_sl = sl_cnt if days[-1] == cur_d else 0
  last_1h_up = h1_map.get(h1k[-1])
  trend_lbl = "UP (1H > 51EMA)" if last_1h_up is True else ("DOWN (1H < 51EMA)" if last_1h_up is False else "N/A")
  return pd.DataFrame(logs), bal, active_info, today_sl, trend_lbl


if run_btn:
  df, src = load_xau_15m(int(days_opt))
  res_df, end_bal, active_pos, today_sl_cnt, trend_txt = run_xau_1h_15m(
      df, int(lookback), int(ema_tol), use_50_50, cap_start, lot_size
  )
  last_px = round(float(df["c"].iloc[-1]), 2)
  st.caption(
      f"Mode: {mode} | Source: {src} | XAU Price: {last_px} | "
      f"Trend: {trend_txt} | Active: {active_pos} | Today SL: {today_sl_cnt}/{MAX_SL_DAY}"
  )
  if res_df.empty:
    st.info(f"Aa window ma koi closed trade nathi. Active: {active_pos}")
  else:
    win_cnt = int((res_df["Pts"] > 0).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Trades", len(res_df))
    c2.metric("Win Rate %", round(win_cnt / len(res_df) * 100, 1))
    c3.metric("Net Points", round(float(res_df["Pts"].sum()), 1))
    c4.metric("Final Balance ($)", round(end_bal, 2))
    st.subheader("XAUUSD (1H 51 EMA + 15m 51 EMA) Trade Log")
    st.dataframe(res_df.tail(50), hide_index=True, use_container_width=True)
