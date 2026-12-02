#!/usr/bin/env python3
"""lab2.py - pre-specified 'shopping list' strategies with textbook parameters (NOT tuned), every instrument, daily (20+ yrs) and 1h (2.8 yrs).
One position per symbol per strategy, entry next bar open, hard stop in ATR, costs charged.  -> data/trades2.parquet + report2.txt"""
import sys, numpy as np, pandas as pd
from numba import njit
from dl_yahoo import FX, FUT
from lab import atr_wilder, cost_px, load
DATA = "data"
GROUP = {**{k + "_F": g for g, ks in dict(IDX="ES NQ YM RTY", METAL="GC SI HG PL PA", ENERGY="CL BZ NG RB HO", RATES="ZB ZN ZF ZT",
            AGS="ZC ZS ZW KC SB CT CC LE HE", FXFUT="6E 6B 6J 6A 6C 6S", CRYPTO="BTC").items() for k in ks.split()},
         **{s: ("FX_MAJ" if "USD" in s else "FX_CROSS") for s in FX}}
def sma(x, n): return pd.Series(x).rolling(n).mean().values
def rsi(c, n=2):
    d = np.diff(c, prepend=c[0]); up = pd.Series(np.maximum(d, 0)).ewm(alpha=1 / n, adjust=False).mean(); dn = pd.Series(np.maximum(-d, 0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, 1e-12))).values
def prev_ext(x, n, mx=True):
    s = pd.Series(x).shift(1).rolling(n); return (s.max() if mx else s.min()).values

@njit(cache=True)
def sim2(o, h, l, c, sigL, sigS, sd, tpR, exL, exS, maxbars):
    """sigL/sigS: bool signal at bar close; enter next open; stop = entry -/+ sd[i]; optional fixed target tpR (nan=none); exL/exS exit-at-close flags."""
    N = len(c); ei = np.empty(N, np.int64); sd_ = np.empty(N, np.int64); R = np.empty(N); rk_ = np.empty(N); nb = np.empty(N, np.int64); m = 0; i = 1
    while i < N - 1:
        s = 1 if sigL[i] else (-1 if sigS[i] else 0)
        if s == 0 or not sd[i] > 0: i += 1; continue
        f = i + 1; e = o[f]; rk = sd[i]; sl = e - s * rk; r = np.nan; b = f
        while b < N:
            if (s > 0 and l[b] <= sl) or (s < 0 and h[b] >= sl):
                px = sl
                if (s > 0 and o[b] < sl) or (s < 0 and o[b] > sl): px = o[b]
                r = (px - e) * s / rk; break
            if tpR == tpR and ((s > 0 and h[b] >= e + tpR * rk) or (s < 0 and l[b] <= e - tpR * rk)): r = tpR; break
            if (s > 0 and exL[b]) or (s < 0 and exS[b]) or b - f + 1 >= maxbars or b == N - 1: r = (c[b] - e) * s / rk; break
            b += 1
        ei[m] = f; sd_[m] = s; R[m] = r; rk_[m] = rk; nb[m] = b - f + 1; m += 1; i = b + 1
    return ei[:m], sd_[:m], R[:m], rk_[:m], nb[:m]

def daily_trend_for(sym, t_end):
    """+1/-1: last CLOSED daily close vs its 200-day SMA, mapped to intraday bar end times (no look-ahead)."""
    d = pd.read_parquet(f"{DATA}/1d/{sym}.parquet"); c = d.c.values; s = np.sign(c - sma(c, 200)); s50 = np.sign(c - sma(c, 50))
    idx = np.searchsorted(d.t.values + 86400, t_end, "right") - 1; ok = idx >= 0
    return np.where(ok, s[np.clip(idx, 0, None)], 0), np.where(ok, s50[np.clip(idx, 0, None)], 0)

def strategies(sym, tf):
    d = load(sym, tf); t = d.t.values.astype(np.int64); o, h, l, c = (d[k].values.astype(float) for k in "ohlc"); N = len(c)
    if N < 400: return []
    a = atr_wilder(h, l, c, 14); r2 = rsi(c, 2); s5 = sma(c, 5); F = np.zeros(N, bool); out = []
    if tf == "1d":
        up = c > sma(c, 200); dn = c < sma(c, 200); slow = 24
    else:
        tr, tr50 = daily_trend_for(sym, t + 3600); up = tr > 0; dn = tr < 0; slow = 24
    sm = sma(c, slow); z = (c - sm) / a
    def add(name, sigL, sigS, k, tp, exL, exS, mb):
        ei, sd, R, rk, nb = sim2(o, h, l, c, np.nan_to_num(sigL).astype(bool), np.nan_to_num(sigS).astype(bool), k * a, tp, exL, exS, mb)
        if len(ei): out.append(pd.DataFrame(dict(sym=sym, tf=tf, strat=name, t=t[ei], side=sd, R=R, costR=cost_px(sym) / rk, bars=nb)))
    # DIP   : buy a 2-period-RSI washout inside an uptrend (sell a spike inside a downtrend); exit on close back through the 5-bar mean
    add("DIP", up & (r2 < 10), dn & (r2 > 90), 2.5, np.nan, c > s5, c < s5, 10)
    # DIPL  : long side of DIP only        DIPS: short side only
    add("DIP_LONG", up & (r2 < 10), F, 2.5, np.nan, c > s5, c < s5, 10)
    add("DIP_SHORT", F, dn & (r2 > 90), 2.5, np.nan, c > s5, c < s5, 10)
    # FADE  : fade any 2-period-RSI extreme, no trend filter
    add("FADE", r2 < 5, r2 > 95, 2.5, np.nan, c > s5, c < s5, 10)
    # STRETCH: fade a close stretched >2.5 ATR from the 24-bar mean, exit at the mean
    add("STRETCH", z < -2.5, z > 2.5, 2.0, np.nan, c >= sm, c <= sm, 24)
    # TREND : 55-bar close breakout with the trend, trail on the 20-bar opposite extreme
    hh = prev_ext(h, 55); ll = prev_ext(l, 55, False); l20 = prev_ext(l, 20, False); h20 = prev_ext(h, 20)
    add("TREND", up & (c > hh), dn & (c < ll), 2.5, np.nan, c < l20, c > h20, 250)
    # MOMO2R: 20-bar close breakout with the trend, fixed 2R target (the classic retail breakout)
    hh = prev_ext(h, 20); ll = prev_ext(l, 20, False)
    add("MOMO2R", up & (c > hh), dn & (c < ll), 2.0, 2.0, F, F, 60)
    return out

if __name__ == "__main__":
    syms = FX + [k + "_F" for k in FUT]; fr = []
    for tf in ("1d", "1h", "4h"):
        for s in syms:
            try: fr += strategies(s, tf)
            except Exception as e: print("ERR", s, tf, type(e).__name__, e)
    T = pd.concat(fr, ignore_index=True); T["grp"] = T.sym.map(GROUP); T["Rn"] = T.R - T.costR; T["Rn2"] = T.R - 2 * T.costR; T["dt"] = pd.to_datetime(T.t, unit="s")
    T["sp"] = np.where(T.tf == "1d", np.where(T.dt < "2016-01-01", 0, np.where(T.dt < "2021-01-01", 1, 2)), np.where(T.dt < "2025-07-01", 0, np.where(T.dt < "2026-03-01", 1, 2)))
    T.to_parquet(f"{DATA}/trades2.parquet")
    out = []; P = lambda *a: (out.append(" ".join(str(x) for x in a)), print(*a))
    def st(g):
        if len(g) < 5: return f"{len(g):>6}{'':>7}{'':>8}{'':>6}"
        w = g.groupby(g.t // (7 * 86400)).Rn.sum(); tt = w.sum() / (w.std(ddof=1) * np.sqrt(len(w))) if len(w) > 2 and w.std() > 0 else np.nan
        return f"{len(g):>6}{(g.Rn>0).mean()*100:>7.1f}{g.Rn.mean():>8.3f}{tt:>6.1f}"
    P("PRE-SPECIFIED STRATEGIES, net of 1x cost.  columns per period: n, win%, avgR, t-stat (weekly-clustered)")
    P("daily: TRAIN 2000-2015 | VALIDATE 2016-2020 | TEST 2021-2026      1h/4h: TRAIN 2024-02..2025-06 | VALIDATE 2025-07..2026-02 | TEST 2026-03..12")
    rows = []
    for tf in ("1d", "4h", "1h"):
        P(f"\n--- {tf} ---   {'strategy':>10}{'group':>10} |{'TRAIN':>27} |{'VALIDATE':>27} |{'TEST':>27} | test@2x cost  bars")
        for (s, g), x in T[T.tf == tf].groupby(["strat", "grp"]):
            a, b, c_ = (x[x.sp == k] for k in (0, 1, 2))
            keep = len(a) >= 100 and len(b) >= 40 and a.Rn.mean() > 0 and b.Rn.mean() > 0
            P(f"{'KEEP' if keep else '    '} {tf:>4}{s:>12}{g:>10} |{st(a)} |{st(b)} |{st(c_)} | {c_.Rn2.mean() if len(c_) else float('nan'):>9.3f} {x.bars.median():>5.0f}")
            rows.append(dict(tf=tf, strat=s, grp=g, keep=keep, n_tr=len(a), avg_tr=a.Rn.mean(), n_va=len(b), avg_va=b.Rn.mean(), n_te=len(c_), win_te=(c_.Rn > 0).mean() * 100, avg_te=c_.Rn.mean(), avg_te2=c_.Rn2.mean()))
    K = pd.DataFrame(rows); K.to_csv("picks2.csv", index=False); k = K[K.keep]
    P(f"\nKEPT (train>0 and validate>0): {len(k)} of {len(K)} cells.  TEST of kept cells: avgR {(k.avg_te*k.n_te).sum()/k.n_te.sum():+.3f} on {int(k.n_te.sum())} trades, {(k.avg_te>0).sum()}/{len(k)} positive."
      f"   TEST of NOT-kept cells: avgR {(K[~K.keep].avg_te*K[~K.keep].n_te).sum()/K[~K.keep].n_te.sum():+.3f}")
    open("report2.txt", "w").write("\n".join(out))
