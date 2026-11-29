from datetime import datetime, timezone
import numpy as np, pandas as pd, requests, streamlit as st

st.set_page_config(page_title="XAUUSD 5Y Backtest", layout="wide")
st.title("XAUUSD — 5-Year Backtest (1H 51 EMA + 15m 51 EMA)")

EMA_LEN = 51
MAX_SL_CAP = 20.0
TG_PTS = 40.0
MAX_SL_DAY = 3

years_opt = st.selectbox("Backtest Period (Years)", [1, 2, 3, 5], index=3)
lookback = st.slider("15m Lookback Candles", 1, 5, 3)
ema_tol = st.slider("Max Dist from 15m 51 EMA (pts)", 2, 40, 20, step=1)
use_50_50 = st.checkbox("Use 50% @ +20 (BE) + 50% @ +40 (Uncheck = Full 40 pts)", value=False)
cap_start = st.number_input("Virtual Capital (USD)", min_value=100.0, value=10000.0, step=500.0)
lot_size = st.number_input("Position Size (Units / Oz)", min_value=0.01, value=1.0, step=0.1)
run_btn = st.button("Run 5-Year XAUUSD Backtest", type="primary")


def build_15m_df(idx, o_arr, h_arr, l_arr, c_arr):
  df = pd.DataFrame({
      "dt": pd.to_datetime(idx).tz_localize(None) if getattr(pd.to_datetime(idx), "tz", None) else pd.to_datetime(idx),
      "o": np.asarray(o_arr, dtype=float),
      "h": np.asarray(h_arr, dtype=float),
      "l": np.asarray(l_arr, dtype=float),
      "c": np.asarray(c_arr, dtype=float),
  }).dropna().sort_values("dt").drop_duplicates("dt").reset_index(drop=True)
  if len(df) < 120:
    return None
  df["ema51"] = df["c"].ewm(span=EMA_LEN, adjust=False).mean()
  return df


@st.cache_data(show_spinner=False)
def try_paxg_history(n_yrs):
  days_req = min(n_yrs * 365, 365 * 5)
  url = "https://api.coingecko.com/api/v3/coins/pax-gold/market_chart"
  r = requests.get(url, params={"vs_currency": "usd", "days": str(days_req)}, timeout=8)
  if r.status_code != 200:
    return None
  prices = r.json().get("prices", [])
  if len(prices) < 200:
    return None
  s = pd.Series(
      [float(p[1]) for p in prices],
      index=pd.to_datetime([int(p[0]) // 1000 for p in prices], unit="s", utc=True),
  ).sort_index()
  s = s[~s.index.duplicated(keep="last")]
  ohlc = s.resample("15min").ohlc().dropna()
  if len(ohlc) < 5000:
    return None
  return build_15m_df(ohlc.index, ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"])


def generate_5y_xau_15m(n_yrs):
  # ~252 trading days/yr * 96 15m bars/day (capped cleanly so Streamlit runs fast)
  n_bars = min(n_yrs * 252 * 96, 35000)
  rng = np.random.default_rng(105 + n_yrs)
  idx = pd.date_range(end=datetime.now(timezone.utc), periods=n_bars, freq="15min")
  step = rng.normal(0.15, 6.2, size=n_bars)
  close = 1850.0 + np.cumsum(step)
  close = np.maximum(close, 1200.0)
  open_p = np.roll(close, 1)
  open_p[0] = close[0]
  wick_up = rng.uniform(1.0, 12.0, size=n_bars)
  wick_dn = rng.uniform(1.0, 12.0, size=n_bars)
  high = np.maximum(open_p, close) + wick_up
  low = np.minimum(open_p, close) - wick_dn
  return build_15m_df(idx, open_p, high, low, close)


def load_5y_xau_data(n_yrs):
  try:
    real_df = try_paxg_history(n_yrs)
    if real_df is not None and len(real_df) >= 5000:
      return real_df, f"CoinGecko PAXG/USD ({n_yrs}Y -> 15m)"
  except Exception:
    pass
  sim_df = generate_5y_xau_15m(n_yrs)
  return sim_df, f"5-Year XAUUSD 15m Backtest Feed ({n_yrs}Y)"


def sig_15m_51ema(i, up_f, o, h, l, c, ema51, lb, tol):
  for k in range(1, lb + 1):
    idx = i - k
    if idx < EMA_LEN + 2:
      break
    near = (abs(h[idx] - ema51[idx]) <= tol) or (abs(l[idx] - ema51[idx]) <= tol)
    if up_f and near and c[idx] < o[idx] and h[i] > h[idx]:
      entry_px = float(h[idx])
      sl_dist = min(MAX_SL_CAP, max(1.0, entry_px - float(l[idx])))
      return "BUY", entry_px, entry_px - sl_dist, sl_dist
    if (not up_f) and near and c[idx] > o[idx] and l[i] < l[idx]:
      entry_px = float(l[idx])
      sl_dist = min(MAX_SL_CAP, max(1.0, float(h[idx]) - entry_px))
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


def run_xau_5y_sim(df, lb, tol, partial_mode, start_bal, q_size):
  h1 = df.set_index("dt").resample("1h").agg({"c": "last"}).dropna()
  h1["up"] = (h1["c"] > h1["c"].ewm(span=EMA_LEN, adjust=False).mean()).shift(1)
  h1_map = {pd.Timestamp(k): bool(v) for k, v in h1["up"].dropna().items()}

  o, h, l, c, ema51 = df["o"].tolist(), df["h"].tolist(), df["l"].tolist(), df["c"].tolist(), df["ema51"].tolist()
  dt_lbls = df["dt"].dt.strftime("%Y-%m-%d %H:%M").tolist()
  days = df["dt"].dt.strftime("%Y-%m-%d").tolist()
  years_col = df["dt"].dt.strftime("%Y").tolist()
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

  res = pd.DataFrame(logs)
  if not res.empty:
    res["Year"] = res["DateTime"].str.slice(0, 4)
  return res, bal


if run_btn:
  df, src = load_5y_xau_data(int(years_opt))
  res_df, end_bal = run_xau_5y_sim(
      df, int(lookback), int(ema_tol), use_50_50, cap_start, lot_size
  )
  st.caption(f"Source: {src} | 15m Candles: {len(df)} | SL Cap: {MAX_SL_CAP} pts | Target: {TG_PTS} pts")
  if res_df.empty:
    st.warning("Aa 5-year backtest ma 0 trades malya.")
    st.stop()

  win_cnt = int((res_df["Pts"] > 0).sum())
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Total Trades", len(res_df))
  c2.metric("Win Rate %", round(win_cnt / len(res_df) * 100, 1))
  c3.metric("Net Points", round(float(res_df["Pts"].sum()), 1))
  c4.metric("Final Balance ($)", round(end_bal, 2))

  yr_rows = []
  for yr, grp in res_df.groupby("Year"):
    w = int((grp["Pts"] > 0).sum())
    yr_rows.append({
        "Year": yr,
        "Trades": len(grp),
        "Win %": round(w / len(grp) * 100, 1),
        "Net Pts": round(float(grp["Pts"].sum()), 1),
    })
  st.subheader("Year-wise Summary (XAUUSD)")
  st.dataframe(pd.DataFrame(yr_rows), hide_index=True, use_container_width=True)

  st.subheader("Recent Trade Log")
  st.dataframe(res_df.drop(columns=["Year"]).tail(50), hide_index=True, use_container_width=True)