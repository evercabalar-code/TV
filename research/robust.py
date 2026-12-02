#!/usr/bin/env python3
"""robust.py - is the index dip-buy a knife-edge fit? parameter neighbourhood, per symbol, per year, clustered portfolio. -> report3.txt"""
import numpy as np, pandas as pd
from lab import atr_wilder, cost_px, load
from lab2 import sim2, sma, rsi
out = []; P = lambda *a: (out.append(" ".join(str(x) for x in a)), print(*a))
IDX = ["ES_F", "NQ_F", "YM_F", "RTY_F"]
def run(syms, thr=10, n_sma=200, k=2.5, mb=10, ex=5, n_rsi=2, short=False, tf="1d"):
    fr = []
    for s in syms:
        d = load(s, tf); t = d.t.values.astype(np.int64); o, h, l, c = (d[x].values.astype(float) for x in "ohlc")
        a = atr_wilder(h, l, c, 14); r = rsi(c, n_rsi); m = sma(c, ex); tr = sma(c, n_sma); F = np.zeros(len(c), bool)
        sig = np.nan_to_num((c > tr) & (r < thr)).astype(bool)
        ei, sd, R, rk, nb = sim2(o, h, l, c, sig, F, k * a, np.nan, c > m, c < m, mb)
        fr.append(pd.DataFrame(dict(sym=s, t=t[ei], R=R - cost_px(s) / rk, bars=nb, stop_pct=rk / o[ei] * 100)))
    T = pd.concat(fr); T["dt"] = pd.to_datetime(T.t, unit="s"); T["sp"] = np.where(T.dt < "2016-01-01", 0, np.where(T.dt < "2021-01-01", 1, 2)); return T
def row(T):
    return " | ".join(f"{len(g):>4} {(g.R>0).mean()*100:5.1f}% {g.R.mean():+.3f}" for g in (T[T.sp == 0], T[T.sp == 1], T[T.sp == 2]))
P("INDEX DIP-BUY robustness (US index futures ES NQ YM RTY, daily, long only, net of cost)   columns: n win% avgR  for TRAIN<2016 | VALIDATE 2016-20 | TEST 2021-26")
P(f"BASELINE rsi2<10, >SMA200, stop 2.5 ATR, exit close>SMA5 or 10 bars: {row(run(IDX))}")
P("\nparameter neighbourhood (one change at a time):")
for nm, kw in [("rsi2 < 5", dict(thr=5)), ("rsi2 < 15", dict(thr=15)), ("rsi2 < 20", dict(thr=20)), ("rsi2 < 30", dict(thr=30)), ("rsi3 < 15", dict(n_rsi=3, thr=15)),
               ("trend SMA100", dict(n_sma=100)), ("trend SMA150", dict(n_sma=150)), ("trend SMA50", dict(n_sma=50)), ("stop 1.5 ATR", dict(k=1.5)), ("stop 2 ATR", dict(k=2)),
               ("stop 3 ATR", dict(k=3)), ("stop 4 ATR", dict(k=4)), ("exit > SMA3", dict(ex=3)), ("exit > SMA10", dict(ex=10)), ("max 5 bars", dict(mb=5)), ("max 20 bars", dict(mb=20))]:
    P(f"  {nm:>14}: {row(run(IDX, **kw))}")
B = run(IDX)
P("\nper symbol:"); [P(f"  {s:>6}: {row(g)}") for s, g in B.groupby("sym")]
P("\nper year (all four):"); y = B.groupby(B.dt.dt.year).R.agg(["count", "mean", "sum", lambda x: (x > 0).mean() * 100]).round(3); y.columns = ["n", "avgR", "sumR", "win%"]; P(y.to_string())
P(f"\nlosing years: {(y.sumR < 0).sum()} of {len(y)}   worst year {y.sumR.min():+.2f}R   best {y.sumR.max():+.2f}R")
P(f"trade stats: median hold {B.bars.median():.0f} days, avg win {B[B.R>0].R.mean():+.2f}R, avg loss {B[B.R<=0].R.mean():+.2f}R, full -1R stop-outs {(B.R<=-0.95).mean()*100:.1f}% of trades, median stop distance {B.stop_pct.median():.1f}% of price")
# cluster: the four indices dip together -> treat same-entry-day trades as ONE bet (risk split equally)
C = B.groupby("t").agg(R=("R", "mean"), n=("R", "size"), dt=("dt", "first"), sp=("sp", "first")).reset_index()
P(f"\nCLUSTERED (same-day signals share one unit of risk): {row(C)}")
te = C[C.sp == 2]; eq = te.R.cumsum(); dd = (eq - eq.cummax()).min()
P(f"  TEST 2021-26: {len(te)} bets = {len(te)/5.9:.0f}/yr, total {te.R.sum():+.1f}R = {te.R.sum()/5.9:+.1f}R/yr, max drawdown {dd:.1f}R, longest losing streak {max((len(list(g)) for k, g in __import__('itertools').groupby(te.R <= 0) if k), default=0)}")
al = C; eq = al.R.cumsum(); P(f"  ALL 2000-26: {len(al)} bets, total {al.R.sum():+.1f}R, max drawdown {(eq - eq.cummax()).min():.1f}R")
P("\nsame rule on other groups (daily, long only) - does it only work on stock indices?")
for nm, ss in [("gold GC", ["GC_F"]), ("metals", ["GC_F", "SI_F", "HG_F", "PL_F", "PA_F"]), ("energy", ["CL_F", "BZ_F", "NG_F", "RB_F", "HO_F"]), ("rates", ["ZB_F", "ZN_F", "ZF_F", "ZT_F"]),
               ("bitcoin", ["BTC_F"]), ("JPY crosses", ["USDJPY", "EURJPY", "GBPJPY", "AUDJPY", "NZDJPY", "CADJPY", "CHFJPY"])]:
    P(f"  {nm:>12}: {row(run(ss))}")
P("\nintraday versions of the same rule on the indices (2.8 yrs of data; periods = 2024-02..2025-06 | 2025-07..2026-02 | 2026-03..12)")
for tf in ("4h", "1h"):
    T = run(IDX, tf=tf); T["sp"] = np.where(T.dt < "2025-07-01", 0, np.where(T.dt < "2026-03-01", 1, 2)); P(f"  {tf}: {row(T)}")
open("report3.txt", "w").write("\n".join(out))
