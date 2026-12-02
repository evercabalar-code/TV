#!/usr/bin/env python3
"""
shopper_model.py  -  the SHOPPER model, v1.0 (2026-12-02).  Self-contained: Python 3.9+, numpy, pandas. Never places orders.

IDEA
  A scanner wanders every aisle and buys whatever looks interesting. A shopper walks in with a written list, goes to one
  aisle, checks the item, the price tag and the budget, and walks out with either exactly that item or nothing.
  Every instrument gets a BINARY CODE each day: one bit per checklist line. Only the full code (all 1s) is a buy.
  There are no overrides, no "close enough", no manual early exits: the exit is part of the item.

THE SHOPPING LIST (how each item earned its place: 62 instruments x 7 timeframes x 13 setup families were tested with a
train / validate / untouched-test split, net of spread + commission; see research/report*.txt)
  ITEM 1  INDEX_DIP   status LIVE-ELIGIBLE     US stock indices, daily bars, long only
      bit 5  AISLE     instrument is ES / NQ / YM / RTY (broker: SPX500 / NDX100 / DJI30 / US2000)
      bit 4  TREND     last closed daily close > its 200-day simple average
      bit 3  WASHOUT   2-period Wilder RSI of daily closes < 10
      bit 2  PRICETAG  stop distance (2.5 x ATR14) >= 20 x round-trip cost
      bit 1  BUDGET    minimum lot at that stop risks <= the per-trade risk cap
      bit 0  CART      no position already open in this instrument
      code 111111 -> BUY at the next daily open.
      STOP   entry - 2.5 x ATR14 (hard, at the broker).   No take-profit order.
      EXIT   at the first daily close above the 5-day simple average, or after 10 daily bars, whichever is first.
      RISK   signals that fire the same day share ONE unit of risk (the four indices dip together).
      Tested (futures, net of cost):  2000-2015 n=328 win 72.9% avg +0.111R | 2016-2020 n=134 win 71.6% avg +0.035R |
                                      2021-2026 (untouched) n=223 win 74.9% avg +0.150R.  Losing years 7 of 24.
      Typical trade: held 3 days, wins average +0.35R, losses average -0.56R, full stop-outs 12% of trades.
  ITEM 2  CROSS_STRETCH   status PROBATION (watch-only)     FX crosses (no USD leg), daily bars, both sides
      close stretched > 2.5 x ATR14 from the 24-day average -> fade it; stop 2 x ATR14; exit at a close back at the average
      or after 24 bars. Tested: 2003-2015 +0.043R | 2016-2020 +0.009R | 2021-2026 +0.073R, win 53-56%, t-stats only 0.2-1.4.
      Positive in all three periods but too weak to trade for money yet: logged, never qualified.
  NOT ON THE LIST (tested, no edge after costs out of sample): line-chart base + limit (any stop / target), failed sweep of a
      swing, Asia-range sweep fade, 20/55-bar breakouts, RSI fades and trend pullbacks on FX majors, FX crosses, metals,
      energy, rates, ags, FX futures - on 5m, 15m, 30m, 45m, 1h, 4h and daily. The intraday (1h/4h) version of ITEM 1 also fails.

USAGE
  python3 shopper_model.py backtest            # re-run the test on fresh Yahoo data and print the three-period table
  python3 shopper_model.py scan                # today's binary code per instrument + order tickets for full codes
  python3 shopper_model.py scan --risk 75 --open NQ,YM      # risk cap in $, instruments you already hold
  python3 shopper_model.py scan --stop-atr 1.5              # COMPACT stop for small risk caps (tested: win 67.6 / 63.2 / 65.1 %,
                                                            # avg +0.156 / +0.057 / +0.116 R in train / validate / test)
  options: --data DIR  read DIR/<SYMBOL>.csv (columns t,o,h,l,c ; t = UTC epoch seconds of the bar open) instead of Yahoo
           --probation   also print ITEM 2 (watch-only) rows
"""
import argparse, json, sys, time, urllib.request
from datetime import datetime, timezone
import numpy as np, pandas as pd

# ---------------------------------------------------------------- the list
INDEX = {  # futures ticker -> (broker symbol, round-trip cost in index points, $ per point per 1.00 lot, min lot)
    "ES": ("SPX500", 0.5, 50.0, 0.01), "NQ": ("NDX100", 1.5, 20.0, 0.01), "YM": ("DJI30", 3.0, 5.0, 0.01), "RTY": ("US2000", 0.3, 50.0, 0.01)}
#   $ per point: NDX100 and DJI30 are inferred from the FundingPips trade log (0.01 lot NDX100, 270.6 pt stop = $54; 0.08 lot DJI30,
#   106 pt stop = $42); SPX500 and US2000 are ASSUMED to follow the same futures-style multipliers - confirm on the platform.
CROSSES = ("EURGBP EURJPY EURCHF EURAUD EURNZD EURCAD GBPJPY GBPCHF GBPAUD GBPNZD GBPCAD AUDJPY AUDNZD AUDCAD AUDCHF "
           "NZDJPY NZDCAD NZDCHF CADJPY CADCHF CHFJPY").split()
CROSS_SPREAD_PIPS = dict(EURGBP=1.0, EURJPY=1.2, EURCHF=1.3, EURAUD=1.8, EURNZD=2.8, EURCAD=1.8, GBPJPY=1.8, GBPCHF=2.0, GBPAUD=2.5,
                         GBPNZD=3.5, GBPCAD=2.5, AUDJPY=1.2, AUDNZD=1.8, AUDCAD=1.5, AUDCHF=1.5, NZDJPY=1.6, NZDCAD=2.0, NZDCHF=1.8,
                         CADJPY=1.5, CADCHF=1.6, CHFJPY=2.0)
COMMISSION_PIPS = 0.5
P1 = dict(trend_sma=200, rsi_len=2, rsi_max=10.0, stop_atr=2.5, exit_sma=5, max_bars=10, min_stop_x_cost=20.0)      # ITEM 1 (do not tune)
P2 = dict(mean_len=24, stretch_atr=2.5, stop_atr=2.0, max_bars=24)                                                 # ITEM 2 (probation)
BITS1 = ["AISLE", "TREND", "WASHOUT", "PRICETAG", "BUDGET", "CART"]                                               # bit 5 ... bit 0

# ---------------------------------------------------------------- data
def yahoo_daily(ticker):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d&period1=946684800&period2={int(time.time())}"
    err = None
    for a in range(4):
        try:
            r = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=40).read())["chart"]["result"][0]
            q = r["indicators"]["quote"][0]
            return pd.DataFrame(dict(t=r["timestamp"], o=q["open"], h=q["high"], l=q["low"], c=q["close"]))
        except Exception as e:
            err = e; time.sleep(1 + 2 * a)
    raise RuntimeError(f"Yahoo {ticker}: {err}")

def clean(d, now=None):
    """closed daily bars only; drop empty / impossible rows and bad ticks (range > 25x the rolling median range)."""
    d = d.dropna(subset=["o", "h", "l", "c"]); d = d[(d.h >= d.l) & (d.l > 0)].drop_duplicates("t").sort_values("t").reset_index(drop=True)
    now = time.time() if now is None else now
    if len(d) and d.t.iloc[-1] + 86400 > now: d = d.iloc[:-1]
    bad = (d.c - d.o).abs() < 1e-9 * d.c; nxt = d.o.shift(-1)       # Yahoo FX daily 2022-2025: close == open; use the next bar's open
    d.loc[bad & nxt.notna(), "c"] = nxt[bad & nxt.notna()]; d["h"] = d[["h", "c"]].max(axis=1); d["l"] = d[["l", "c"]].min(axis=1)
    rng = d.h - d.l; med = rng.rolling(200, min_periods=20).median().bfill()
    return d[(rng <= 25 * med) | (med <= 0)].reset_index(drop=True)

def load(sym, data_dir=None):
    if data_dir: return clean(pd.read_csv(f"{data_dir}/{sym}.csv")[["t", "o", "h", "l", "c"]])
    return clean(yahoo_daily(sym + "=F" if sym in INDEX else sym + "=X"))

# ---------------------------------------------------------------- indicators (closed bars only)
def atr_wilder(h, l, c, n=14):
    N = len(c); a = np.full(N, np.nan)
    if N <= n: return a
    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    a[n] = tr[:n].mean()
    for i in range(n + 1, N): a[i] = (a[i - 1] * (n - 1) + tr[i - 1]) / n
    return a

def rsi_wilder(c, n=2):
    d = np.diff(c, prepend=c[0]); up = np.maximum(d, 0); dn = np.maximum(-d, 0); au = np.empty(len(c)); ad = np.empty(len(c)); au[0] = up[0]; ad[0] = dn[0]
    for i in range(1, len(c)): au[i] = au[i - 1] + (up[i] - au[i - 1]) / n; ad[i] = ad[i - 1] + (dn[i] - ad[i - 1]) / n
    return 100 - 100 / (1 + au / np.where(ad == 0, 1e-12, ad))

def sma(x, n): return pd.Series(x).rolling(n).mean().values

# ---------------------------------------------------------------- the checklist -> binary code
def item1_state(d, sym, risk_cap=75.0, cart_has=False, n_same_day=1):
    """checklist for ITEM 1 on the LAST CLOSED daily bar. returns dict with the 6-bit code and the ticket numbers."""
    c = d.c.values.astype(float); h = d.h.values.astype(float); l = d.l.values.astype(float)
    a = atr_wilder(h, l, c)[-1]; r = rsi_wilder(c, P1["rsi_len"])[-1]; tr = sma(c, P1["trend_sma"])[-1]
    broker, cost, usd_pt, min_lot = INDEX[sym]; stop_dist = P1["stop_atr"] * a
    unit = risk_cap / max(n_same_day, 1)                                    # same-day signals share one unit of risk
    lots = np.floor(unit / (stop_dist * usd_pt) / min_lot) * min_lot if stop_dist > 0 else 0.0
    bits = [sym in INDEX, bool(c[-1] > tr), bool(r < P1["rsi_max"]), bool(stop_dist >= P1["min_stop_x_cost"] * cost), bool(lots >= min_lot), not cart_has]
    return dict(sym=sym, broker=broker, code="".join("1" if b else "0" for b in bits), buy=all(bits), close=c[-1], sma200=tr, rsi2=r, atr14=a,
                stop_dist=stop_dist, stop_pct=stop_dist / c[-1] * 100, lots=round(float(lots), 2), risk_usd=round(float(lots * stop_dist * usd_pt), 2),
                min_lot_risk=round(float(min_lot * stop_dist * usd_pt), 2), sma5=sma(c, P1["exit_sma"])[-1], bar=int(d.t.iloc[-1]))

# ---------------------------------------------------------------- backtest (one position per instrument, next-open entry, stop checked first)
def simulate(d, sigL, sigS, stop_dist, exL, exS, max_bars, cost):
    t = d.t.values; o, h, l, c = (d[k].values.astype(float) for k in "ohlc"); N = len(c); rows = []; i = 1
    while i < N - 1:
        s = 1 if sigL[i] else (-1 if sigS[i] else 0)
        if s == 0 or not stop_dist[i] > 0: i += 1; continue
        f = i + 1; e = o[f]; rk = stop_dist[i]; sl = e - s * rk; b = f
        while True:
            if (s > 0 and l[b] <= sl) or (s < 0 and h[b] >= sl):
                px = o[b] if ((s > 0 and o[b] < sl) or (s < 0 and o[b] > sl)) else sl          # gap through the stop fills at the open
                r = (px - e) * s / rk; why = "stop"; break
            if (s > 0 and exL[b]) or (s < 0 and exS[b]): r = (c[b] - e) * s / rk; why = "mean"; break
            if b - f + 1 >= max_bars or b == N - 1: r = (c[b] - e) * s / rk; why = "time"; break
            b += 1
        rows.append(dict(t=int(t[f]), side=s, entry=e, stop=sl, R=r - cost / rk, bars=b - f + 1, exit=why)); i = b + 1
    return pd.DataFrame(rows)

def bt_item1(sym, d):
    c = d.c.values.astype(float); h = d.h.values.astype(float); l = d.l.values.astype(float); a = atr_wilder(h, l, c); cost = INDEX[sym][1]
    m = sma(c, P1["exit_sma"]); F = np.zeros(len(c), bool); sd = P1["stop_atr"] * a
    sig = np.nan_to_num((c > sma(c, P1["trend_sma"])) & (rsi_wilder(c, P1["rsi_len"]) < P1["rsi_max"]) & (sd >= P1["min_stop_x_cost"] * cost)).astype(bool)
    return simulate(d, sig, F, sd, c > m, c < m, P1["max_bars"], cost).assign(sym=sym)

def bt_item2(sym, d):
    c = d.c.values.astype(float); h = d.h.values.astype(float); l = d.l.values.astype(float); a = atr_wilder(h, l, c)
    pip = 0.01 if sym.endswith("JPY") else 0.0001; cost = (CROSS_SPREAD_PIPS[sym] + COMMISSION_PIPS) * pip
    m = sma(c, P2["mean_len"]); z = (c - m) / a
    return simulate(d, np.nan_to_num(z < -P2["stretch_atr"]).astype(bool), np.nan_to_num(z > P2["stretch_atr"]).astype(bool), P2["stop_atr"] * a, c >= m, c <= m, P2["max_bars"], cost).assign(sym=sym)

def table(T, title):
    T = T.assign(dt=pd.to_datetime(T.t, unit="s")); per = [("TRAIN  < 2016", T[T.dt < "2016"]), ("VALID 2016-20", T[(T.dt >= "2016") & (T.dt < "2021")]), ("TEST  2021 ->", T[T.dt >= "2021"])]
    print(f"\n{title}\n{'period':>14}{'n':>6}{'win %':>8}{'avg R':>8}{'sum R':>8}{'avg win':>9}{'avg loss':>9}{'t':>6}")
    for nm, g in per:
        if not len(g): continue
        w = g.groupby(g.t // 604800).R.sum(); tt = w.sum() / (w.std(ddof=1) * np.sqrt(len(w))) if len(w) > 2 else float("nan")
        print(f"{nm:>14}{len(g):>6}{(g.R > 0).mean() * 100:>8.1f}{g.R.mean():>+8.3f}{g.R.sum():>+8.1f}{g[g.R > 0].R.mean():>+9.2f}{g[g.R <= 0].R.mean():>+9.2f}{tt:>6.1f}")
    return T

def cmd_backtest(args):
    T = pd.concat([bt_item1(s, load(s, args.data)) for s in INDEX], ignore_index=True)
    T = table(T, "ITEM 1  INDEX_DIP  (ES NQ YM RTY futures, daily, long only, R net of cost, each trade risking 1R)")
    C = T.groupby("t").agg(R=("R", "mean")).reset_index()
    C = table(C, "ITEM 1 as traded: same-day signals share ONE unit of risk")
    y = C.groupby(C.dt.dt.year).R.agg(["count", "sum"]); eq = C.R.cumsum()
    print(f"\nper year (sum R): " + "  ".join(f"{k}:{v:+.1f}" for k, v in y["sum"].items()))
    print(f"losing years {(y['sum'] < 0).sum()} of {len(y)} | max drawdown {(eq - eq.cummax()).min():.1f}R | bets per year {len(C) / max(len(y), 1):.0f}")
    if args.probation:
        table(pd.concat([bt_item2(s, load(s, args.data)) for s in CROSSES], ignore_index=True), "ITEM 2  CROSS_STRETCH  (21 FX crosses, daily, both sides)  - PROBATION, watch-only")

def cmd_scan(args):
    held = {x.strip().upper() for x in args.open.split(",") if x.strip()}
    data = {s: load(s, args.data) for s in INDEX}
    pre = {s: item1_state(d, s, args.risk, s in held or INDEX[s][0] in held) for s, d in data.items()}
    n_fire = sum(all(ch == "1" for i, ch in enumerate(v["code"]) if i != 4) for v in pre.values())      # how many would fire before the budget split
    print(f"SHOPPER scan {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC | risk cap ${args.risk:g} per signal day | bits: {' '.join(BITS1)} | never places orders")
    print(f"{'item':>10}{'sym':>5}{'broker':>8}{'code':>8}{'decision':>10}{'close':>11}{'sma200':>11}{'rsi2':>6}{'atr14':>9}{'stop dist':>10}{'lots':>6}{'risk $':>8}  missing / ticket")
    for s, d in data.items():
        v = item1_state(d, s, args.risk, s in held or INDEX[s][0] in held, max(n_fire, 1))
        miss = [BITS1[i] for i, ch in enumerate(v["code"]) if ch == "0"]
        note = (f"BUY next daily open; stop = fill - {v['stop_dist']:.2f} ({v['stop_pct']:.1f}%, {P1['stop_atr']:g} ATR); no TP; exit first daily close > 5-day avg or after 10 bars" if v["buy"]
                else "walk out: " + ", ".join(miss) + (f" (min lot would risk ${v['min_lot_risk']:.0f})" if "BUDGET" in miss else ""))
        print(f"{'INDEX_DIP':>10}{s:>5}{v['broker']:>8}{v['code']:>8}{('BUY' if v['buy'] else 'no'):>10}{v['close']:>11.2f}{v['sma200']:>11.2f}{v['rsi2']:>6.1f}{v['atr14']:>9.2f}{v['stop_dist']:>10.2f}{v['lots']:>6.2f}{v['risk_usd']:>8.2f}  {note}")
        if s in held or INDEX[s][0] in held:
            print(f"{'':>23}holding: exit at today's close if close > 5-day average ({v['sma5']:.2f}; last close {v['close']:.2f}), or on bar 10")
    print("levels are from the futures (Yahoo); use the stop DISTANCE on your broker fill price, not the futures price.")
    if args.probation:
        print("\nITEM 2 CROSS_STRETCH (PROBATION - watch-only, do not trade):")
        for s in CROSSES:
            d = load(s, args.data); c = d.c.values.astype(float); a = atr_wilder(d.h.values.astype(float), d.l.values.astype(float), c)[-1]; m = sma(c, P2["mean_len"])[-1]; z = (c[-1] - m) / a
            if abs(z) > P2["stretch_atr"]: print(f"  {s}: stretch {z:+.2f} ATR -> watch {'buy' if z < 0 else 'sell'}; mean {m:.5f}, stop distance {P2['stop_atr'] * a:.5f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SHOPPER model v1.0 - binary-code checklist; never places orders")
    ap.add_argument("mode", choices=["backtest", "scan"]); ap.add_argument("--data", default=None); ap.add_argument("--risk", type=float, default=75.0)
    ap.add_argument("--open", default="", help="comma list of instruments already held"); ap.add_argument("--probation", action="store_true")
    ap.add_argument("--stop-atr", type=float, default=P1["stop_atr"], help="ITEM 1 stop in ATR14: 2.5 (standard) or 1.5 (compact, for small risk caps)")
    a = ap.parse_args(); P1["stop_atr"] = a.stop_atr; (cmd_backtest if a.mode == "backtest" else cmd_scan)(a)
