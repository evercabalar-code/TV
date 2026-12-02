#!/usr/bin/env python3
"""
day_model.py - DAY MODEL v1 (2026-12-02): a continuously-learning gate for a day-based account. Python 3.9+, numpy, pandas. Never places orders.

WHAT IT IS
  It does not contain a pattern. Patterns (Points Boxes P3, origin/first-return, line base, AMD, anything new) are INPUTS.
  The model keeps a LEDGER of every signal each pattern produces, traded or not, with its day-flat result in R.
  From the ledger it learns, week by week, which pattern / market / session cells have EARNED trading - and switches them
  off again when the evidence fades. A new signal is tradable only if every bit of its code is 1:

      bit  name     test
      1    STOP     stop distance >= 20 x spread                      (cost at most 5% of the risk)
      2    REACH    target distance <= 0.5 x average daily range      (reachable before the forced close)
      3    TIME     >= 3 hours left before the 13:45 Pacific flat, and not inside 13:45-15:00 Pacific (rollover)
      4    BUDGET   risk at the stop <= the per-trade cap
      5    LEARNED  the signal's cell is in status TRADE in the ledger

  LEARNED, per cell (pattern | class | session, class = FX / metals / indices):
      TRADE      n >= 60 closed signals, mean R minus 1.645 standard errors > 0 (errors clustered by week),
                 and the parent cell (pattern | class) has a shrunk mean sum(R)/(n+40) > 0
      PROBATION  shrunk mean > 0 but not yet TRADE          -> keep logging, do not trade
      OFF        everything else
  Results are always day-flat R net of costs: stop, target, or the price at the forced close, whichever comes first.

USAGE
  python3 day_model.py score --ledger ledger.csv [--asof 2026-12-01]     # current status of every cell
  python3 day_model.py walk  --ledger ledger.csv                         # honest replay: what the learner would have traded, week by week
  python3 day_model.py gate  --ledger ledger.csv --pattern P3 --sym XAUUSD --side buy --entry 3600 --stop 3588 --target 3615 \\
                             --spread 0.30 --adr 45 --risk-usd 60 --cap 75 [--now "2026-12-02 06:30"]   (now = Pacific time)
  python3 day_model.py log   --ledger ledger.csv --pattern P3 --sym XAUUSD --side buy --t "2026-12-02 14:30" --R 0.42 [--traded 1]

LEDGER (csv): t (UTC time of entry), pattern, sym, side (1/-1), R (day-flat, net; empty while open), traded (0/1)
"""
import argparse, sys
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd

PT = ZoneInfo("America/Los_Angeles")
METALS = {"XAUUSD", "XAGUSD", "GC_F", "SI_F", "HG_F", "PL_F", "PA_F"}
INDICES = {"NAS100", "NDX100", "US30", "DJI30", "SPX500", "US2000", "NQ_F", "YM_F", "ES_F", "RTY_F"}
N_MIN, Z, K_SHRINK = 60, 1.645, 40
MIN_STOP_X, MAX_TGT_ADR, MIN_HOURS = 20.0, 0.5, 3.0
FLAT_MIN, ROLL_END_MIN = 13 * 60 + 45, 15 * 60

def klass(sym): return "metals" if sym in METALS else "indices" if sym in INDICES else "FX"
def session(ts_utc):
    h = pd.to_datetime(ts_utc, utc=True).tz_convert(PT).hour
    return "asia" if (h >= 15 or h < 0) else "london" if h < 5 else "ny" if h < 14 else "late"

def load(path):
    d = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    d["t"] = pd.to_datetime(d.t, utc=True); d = d.sort_values("t").reset_index(drop=True)
    d["cls"] = d.sym.map(klass); h = d.t.dt.tz_convert(PT).dt.hour
    d["sess"] = np.select([h >= 15, h < 5, h < 14], ["asia", "london", "ny"], "late")
    d["wk"] = (((d.t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() - 4 * 86400) // (7 * 86400)).astype(int)
    return d

def cell_stats(d):
    """per cell: n, mean, week-clustered standard error, lower bound, shrunk mean."""
    g = d.groupby(["pattern", "cls", "sess"])
    out = g.R.agg(n="count", mean="mean", total="sum").reset_index()
    wk = d.groupby(["pattern", "cls", "sess", "wk"]).R.agg(["sum", "count"]).reset_index()
    se = {}
    for key, w in wk.groupby(["pattern", "cls", "sess"]):
        n = w["count"].sum(); m = w["sum"].sum() / n; r = w["sum"] - m * w["count"]; G = len(w)
        se[key] = np.sqrt((r ** 2).sum() * G / (G - 1)) / n if G > 1 else np.nan
    out["se"] = [se.get((a, b, c), np.nan) for a, b, c in zip(out.pattern, out.cls, out.sess)]
    out["lower"] = out["mean"] - Z * out.se; out["shrunk"] = out.total / (out.n + K_SHRINK)
    par = d.groupby(["pattern", "cls"]).R.agg(pn="count", ptotal="sum").reset_index(); par["pshrunk"] = par.ptotal / (par.pn + K_SHRINK)
    out = out.merge(par[["pattern", "cls", "pshrunk"]], on=["pattern", "cls"])
    out["status"] = np.where((out.n >= N_MIN) & (out.lower > 0) & (out.pshrunk > 0), "TRADE", np.where(out.shrunk > 0, "PROBATION", "OFF"))
    return out

def cmd_score(a):
    d = load(a.ledger); d = d[d.R.notna()]
    if a.asof: d = d[d.t < pd.Timestamp(a.asof, tz="UTC")]
    s = cell_stats(d).sort_values(["status", "lower"], ascending=[True, False]); order = {"TRADE": 0, "PROBATION": 1, "OFF": 2}
    s = s.sort_values(by=["status", "lower"], key=lambda c: c.map(order) if c.name == "status" else -c)
    print(f"ledger: {len(d)} closed signals, {d.t.min():%Y-%m-%d} to {d.t.max():%Y-%m-%d}. cells: {(s.status == 'TRADE').sum()} TRADE, {(s.status == 'PROBATION').sum()} PROBATION, {(s.status == 'OFF').sum()} OFF")
    print(f"{'pattern':<12}{'class':<9}{'session':<8}{'n':>6}{'mean R':>8}{'lower':>8}{'shrunk':>8}{'parent':>8}  status")
    for r in s.itertuples():
        print(f"{r.pattern:<12}{r.cls:<9}{r.sess:<8}{r.n:>6}{r.mean:>+8.3f}{r.lower:>+8.3f}{r.shrunk:>+8.3f}{r.pshrunk:>+8.3f}  {r.status}")

def cmd_walk(a):
    d = load(a.ledger); d = d[d.R.notna()]; weeks = np.sort(d.wk.unique()); rows = []; hist = []
    for w in weeks[a.warm:]:
        s = cell_stats(d[d.wk < w]); live = s[s.status == "TRADE"][["pattern", "cls", "sess"]]
        cur = d[d.wk == w].merge(live, on=["pattern", "cls", "sess"]); rows.append(cur); hist.append((w, len(live), len(cur), cur.R.sum()))
    T = pd.concat(rows) if rows else d.iloc[:0]; H = pd.DataFrame(hist, columns=["wk", "cells", "n", "R"]); base = d[d.wk >= weeks[a.warm]]
    print(f"walk-forward over {len(H)} weeks (first {a.warm} weeks only observed). Each week uses ONLY signals closed before it.")
    print(f"take everything : {len(base):>7} signals, avg {base.R.mean():+.3f}R, win {100 * (base.R > 0).mean():.1f}%")
    if len(T):
        t = H.R.sum() / (H.R.std(ddof=1) * np.sqrt(len(H))) if H.R.std() > 0 else float("nan")
        print(f"learner traded  : {len(T):>7} signals ({len(T) / len(H):.1f} a week), avg {T.R.mean():+.3f}R, win {100 * (T.R > 0).mean():.1f}%, total {T.R.sum():+.1f}R, t {t:+.1f}; weeks with nothing to trade: {100 * (H.n == 0).mean():.0f}%; TRADE cells on average {H.cells.mean():.1f}")
        print("by pattern | class | session actually traded:")
        for k, g in T.groupby(["pattern", "cls", "sess"]): print(f"   {' | '.join(k):<34} n={len(g):>5} avg {g.R.mean():+.3f}R  total {g.R.sum():+.1f}R")
        h = len(H) // 2; a1 = T[T.wk < H.wk.iloc[h]]; a2 = T[T.wk >= H.wk.iloc[h]]
        print(f"first half of the replay avg {a1.R.mean() if len(a1) else float('nan'):+.3f}R (n={len(a1)}), second half {a2.R.mean() if len(a2) else float('nan'):+.3f}R (n={len(a2)})")
    else:
        print("learner traded  : nothing - no cell ever reached TRADE status.")

def cmd_gate(a):
    s = 1 if a.side.lower().startswith("b") else -1; risk = (a.entry - a.stop) * s; tgt = (a.target - a.entry) * s
    now = datetime.strptime(a.now, "%Y-%m-%d %H:%M").replace(tzinfo=PT) if a.now else datetime.now(PT); m = now.hour * 60 + now.minute
    left = (FLAT_MIN - m) / 60 if m < FLAT_MIN else (FLAT_MIN + 1440 - m) / 60
    d = load(a.ledger); d = d[d.R.notna()]; st = cell_stats(d); cl = klass(a.sym)
    h = now.hour; ss = "asia" if h >= 15 else "london" if h < 5 else "ny" if h < 14 else "late"
    row = st[(st.pattern == a.pattern) & (st.cls == cl) & (st.sess == ss)]; status = row.status.iloc[0] if len(row) else "NO HISTORY"
    bits = [("STOP", risk > 0 and risk >= MIN_STOP_X * a.spread, f"stop is {risk / a.spread:.0f}x spread (need {MIN_STOP_X:.0f}x)"),
            ("REACH", tgt > 0 and tgt <= MAX_TGT_ADR * a.adr, f"target is {tgt / a.adr:.2f} of the daily range (max {MAX_TGT_ADR})"),
            ("TIME", left >= MIN_HOURS and not (FLAT_MIN <= m < ROLL_END_MIN), f"{left:.1f} h to the flat (need {MIN_HOURS:.0f})"),
            ("BUDGET", a.risk_usd <= a.cap, f"risk ${a.risk_usd:.0f} vs cap ${a.cap:.0f}"),
            ("LEARNED", status == "TRADE", f"cell {a.pattern} | {cl} | {ss} is {status}" + (f" (n={int(row.n.iloc[0])}, mean {row['mean'].iloc[0]:+.3f}R, lower {row.lower.iloc[0]:+.3f}R)" if len(row) else ""))]
    code = "".join("1" if b[1] else "0" for b in bits)
    print(f"{a.pattern} {a.sym} {a.side.upper()}  code {code}  ->  {'TRADE' if code == '11111' else 'NO TRADE'}   planned {tgt / risk:.2f}R" if risk > 0 else f"code {code} -> NO TRADE (stop on the wrong side)")
    for nm, ok, why in bits: print(f"   {'1' if ok else '0'} {nm:<8} {why}")

def cmd_log(a):
    try: d = pd.read_csv(a.ledger)
    except FileNotFoundError: d = pd.DataFrame(columns=["t", "pattern", "sym", "side", "R", "traded"])
    side = 1 if str(a.side).lower().startswith("b") else -1
    d.loc[len(d)] = [pd.Timestamp(a.t, tz="UTC").isoformat(), a.pattern, a.sym, side, a.R, a.traded]; d.to_csv(a.ledger, index=False); print(f"logged; ledger now has {len(d)} rows")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="DAY MODEL v1 - continuously-learning gate; never places orders"); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score"); p.add_argument("--ledger", required=True); p.add_argument("--asof", default=None); p.set_defaults(f=cmd_score)
    p = sub.add_parser("walk"); p.add_argument("--ledger", required=True); p.add_argument("--warm", type=int, default=26); p.set_defaults(f=cmd_walk)
    p = sub.add_parser("gate"); p.add_argument("--ledger", required=True)
    for k in ("pattern", "sym", "side"): p.add_argument("--" + k, required=True)
    for k in ("entry", "stop", "target", "spread", "adr"): p.add_argument("--" + k, type=float, required=True)
    p.add_argument("--risk-usd", type=float, default=50.0); p.add_argument("--cap", type=float, default=50.0); p.add_argument("--now", default=None); p.set_defaults(f=cmd_gate)
    p = sub.add_parser("log"); p.add_argument("--ledger", required=True)
    for k in ("pattern", "sym", "side", "t"): p.add_argument("--" + k, required=True)
    p.add_argument("--R", type=float, default=np.nan); p.add_argument("--traded", type=int, default=0); p.set_defaults(f=cmd_log)
    a = ap.parse_args(); a.f(a)
