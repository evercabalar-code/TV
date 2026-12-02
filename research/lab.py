#!/usr/bin/env python3
"""lab.py - research lab. Generates every candidate setup for 6 entry archetypes on every symbol x timeframe, tags each with a
9-bit binary condition code (all known BEFORE entry), and simulates several exits net of costs.  Output: data/cands.parquet
Archetypes:
  BASE     line-chart base (6 closes inside 1 ATR) + impulse close, LIMIT at the base edge (your live_scan_line lane), natural stop
  BASE40   same, stop widened to >= 40x spread (the live 'widen40' setting)
  SWEEP    failed sweep: bar wicks through the latest confirmed swing and closes back (v28 / AMD idea), market next open
  ASIA     Asia range (00-07 UTC) swept in London (07-12 UTC) and closed back inside -> fade (session AMD), market next open
  BREAKOUT first close beyond the 20-bar high/low, market next open, 2 ATR stop (momentum control)
  RANDOM   coin-flip entries, 1.5 ATR stop (the no-edge control)
No look-ahead: signals use closed bars only, HTF trend uses HTF bars closed at the signal bar's close.
Conservative fills: stop checked before target inside a bar; gaps through the stop fill at the open."""
import sys, os, numpy as np, pandas as pd
from numba import njit
from dl_yahoo import FX, FUT

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
PIP = lambda s: 0.01 if s.endswith("JPY") else 0.0001
FX_SPREAD_PIPS = dict(EURUSD=.6, GBPUSD=.9, USDJPY=.7, AUDUSD=.7, NZDUSD=1.0, USDCAD=1.0, USDCHF=1.0, EURGBP=1.0, EURJPY=1.2, EURCHF=1.3,
                      EURAUD=1.8, EURNZD=2.8, EURCAD=1.8, GBPJPY=1.8, GBPCHF=2.0, GBPAUD=2.5, GBPNZD=3.5, GBPCAD=2.5, AUDJPY=1.2,
                      AUDNZD=1.8, AUDCAD=1.5, AUDCHF=1.5, NZDJPY=1.6, NZDCAD=2.0, NZDCHF=1.8, CADJPY=1.5, CADCHF=1.6, CHFJPY=2.0)
FX_COMM_PIPS = 0.5                                   # $5/lot round trip ~ 0.5 pip
FUT_COST = dict(ES=.5, NQ=1.5, YM=3, RTY=.3, GC=.4, SI=.02, HG=.002, PL=1.5, PA=4, CL=.03, BZ=.04, NG=.004, RB=.002, HO=.002, ZB=.047,
                ZN=.023, ZF=.012, ZT=.006, ZC=.5, ZS=.75, ZW=.75, KC=.3, SB=.02, CT=.05, CC=8, LE=.1, HE=.1, **{"6E": .0001, "6B": .0002,
                "6J": .000001, "6A": .0001, "6C": .0001, "6S": .0002}, BTC=40)      # ~2 ticks + commission, price units
def cost_px(sym):
    return (FX_SPREAD_PIPS[sym] + FX_COMM_PIPS) * PIP(sym) if sym in FX_SPREAD_PIPS else FUT_COST[sym[:-2]]
def spread_px(sym):
    return FX_SPREAD_PIPS[sym] * PIP(sym) if sym in FX_SPREAD_PIPS else FUT_COST[sym[:-2]] * 0.7

TFSEC = {"5m": 300, "15m": 900, "30m": 1800, "45m": 2700, "1h": 3600, "4h": 14400, "1d": 86400}
HOLD = {"5m": 288, "15m": 192, "30m": 240, "45m": 160, "1h": 120, "4h": 60, "1d": 40}      # max bars in a trade
TPS = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
ARCH = ["BASE", "BASE40", "SWEEP", "ASIA", "BREAKOUT", "RANDOM"]
BITS = ["trendA", "trendB", "session", "quiet", "location", "cheap", "momentum", "room", "strongclose"]

@njit(cache=True)
def atr_wilder(h, l, c, n=14):
    N = len(c); a = np.full(N, np.nan)
    if N <= n: return a
    s = 0.0
    for i in range(1, N):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        if i <= n:
            s += tr
            if i == n: a[i] = s / n
        else: a[i] = (a[i - 1] * (n - 1) + tr) / n
    return a

@njit(cache=True)
def trend_state(c):
    """+1 after a close above the last confirmed 2/2 close-swing high, -1 after a close below the last swing low (as in live_scan_line)."""
    N = len(c); st = np.zeros(N); sH = np.nan; sL = np.nan; cur = 0.0
    for i in range(N):
        j = i - 2
        if j >= 2:
            if c[j] > c[j-1] and c[j] > c[j-2] and c[j] > c[j+1] and c[j] > c[j+2]: sH = c[j]
            if c[j] < c[j-1] and c[j] < c[j-2] and c[j] < c[j+1] and c[j] < c[j+2]: sL = c[j]
        if sH == sH and c[i] > sH: cur = 1.0
        if sL == sL and c[i] < sL: cur = -1.0
        st[i] = cur
    return st

@njit(cache=True)
def roll_max(x, n):
    N = len(x); o = np.full(N, np.nan)
    for i in range(N):
        m = x[i]
        for j in range(max(0, i - n + 1), i): m = max(m, x[j])
        o[i] = m
    return o

@njit(cache=True)
def gen_base(c, a, K, rk, ik, nimp):
    N = len(c); q_ = np.empty(N, np.int64); s_ = np.empty(N, np.int64); lo_ = np.empty(N); hi_ = np.empty(N); m = 0; nxt = 0
    for i in range(K, N - 1):
        if i < nxt or not a[i] > 0: continue
        hi = c[i - K + 1]; lo = hi
        for j in range(i - K + 1, i + 1): hi = max(hi, c[j]); lo = min(lo, c[j])
        if hi - lo > rk * a[i]: continue
        for q in range(i + 1, min(N, i + 1 + nimp)):
            if c[q] >= hi + ik * a[i]: q_[m] = q; s_[m] = 1; lo_[m] = lo; hi_[m] = hi; m += 1; nxt = q; break
            if c[q] <= lo - ik * a[i]: q_[m] = q; s_[m] = -1; lo_[m] = lo; hi_[m] = hi; m += 1; nxt = q; break
    return q_[:m], s_[:m], lo_[:m], hi_[:m]

@njit(cache=True)
def gen_sweep(h, l, c, a, k):
    """signal bar i: wick through the latest confirmed k/k swing low (high) and close back above (below). returns idx, side, stop."""
    N = len(c); i_ = np.empty(N, np.int64); s_ = np.empty(N, np.int64); st_ = np.empty(N); m = 0
    lowL = np.nan; highL = np.nan
    for i in range(2 * k + 1, N - 1):
        j = i - k - 1                                    # pivot j confirmed at close of bar j+k = i-1, usable at bar i
        isL = True; isH = True
        for q in range(j - k, j + k + 1):
            if q == j: continue
            if l[q] <= l[j]: isL = False
            if h[q] >= h[j]: isH = False
        if isL: lowL = l[j]
        if isH: highL = h[j]
        if not a[i] > 0: continue
        if lowL == lowL and l[i] < lowL:
            if c[i] > lowL: i_[m] = i; s_[m] = 1; st_[m] = l[i] - 0.1 * a[i]; m += 1
            lowL = np.nan
        if highL == highL and h[i] > highL:
            if c[i] < highL: i_[m] = i; s_[m] = -1; st_[m] = h[i] + 0.1 * a[i]; m += 1
            highL = np.nan
    return i_[:m], s_[:m], st_[:m]

@njit(cache=True)
def gen_asia(t, h, l, c, a, dur):
    N = len(c); i_ = np.empty(N, np.int64); s_ = np.empty(N, np.int64); st_ = np.empty(N); m = 0
    day = -1; AH = np.nan; AL = np.nan; nA = 0; state = 0; ext = np.nan; done = False
    for i in range(N - 1):
        d = t[i] // 86400; sod = t[i] % 86400
        if d != day: day = d; AH = -1e300; AL = 1e300; nA = 0; state = 0; done = False
        if sod + dur <= 7 * 3600:
            AH = max(AH, h[i]); AL = min(AL, l[i]); nA += 1; continue
        if done or nA < 3 or sod >= 12 * 3600 or not a[i] > 0: continue
        if state == 0:
            up = h[i] > AH; dn = l[i] < AL
            if up and dn: done = True; continue
            if up: state = 1; ext = h[i]
            elif dn: state = -1; ext = l[i]
        if state == 1:
            ext = max(ext, h[i])
            if c[i] < AH: i_[m] = i; s_[m] = -1; st_[m] = ext + 0.1 * a[i]; m += 1; done = True
        elif state == -1:
            ext = min(ext, l[i])
            if c[i] > AL: i_[m] = i; s_[m] = 1; st_[m] = ext - 0.1 * a[i]; m += 1; done = True
    return i_[:m], s_[:m], st_[:m]

@njit(cache=True)
def gen_breakout(h, l, c, a, n):
    N = len(c); i_ = np.empty(N, np.int64); s_ = np.empty(N, np.int64); st_ = np.empty(N); m = 0; last = -100
    for i in range(n + 1, N - 1):
        if not a[i] > 0 or i - last < 10: continue
        hh = h[i - n]; ll = l[i - n]
        for j in range(i - n, i): hh = max(hh, h[j]); ll = min(ll, l[j])
        if c[i] > hh: i_[m] = i; s_[m] = 1; st_[m] = c[i] - 2 * a[i]; m += 1; last = i
        elif c[i] < ll: i_[m] = i; s_[m] = -1; st_[m] = c[i] + 2 * a[i]; m += 1; last = i
    return i_[:m], s_[:m], st_[:m]

@njit(cache=True)
def gen_random(c, a, step, seed):
    N = len(c); i_ = np.empty(N, np.int64); s_ = np.empty(N, np.int64); st_ = np.empty(N); m = 0; np.random.seed(seed)
    for i in range(120, N - 1, step):
        if not a[i] > 0: continue
        s = 1 if np.random.random() < 0.5 else -1
        i_[m] = i; s_[m] = s; st_[m] = c[i] - s * 1.5 * a[i]; m += 1
    return i_[:m], s_[:m], st_[:m]

@njit(cache=True)
def simulate(t, o, h, l, c, sig, side, limit, level, stop, H, wlim, dur, tps):
    """limit=1: buy/sell LIMIT at `level`, valid wlim bars after the signal bar, cancelled if +2R trades first; limit=0: market at next open.
    returns entry_idx(-1 = no fill), entry, risk, R per TP (stop first inside a bar), R with a 21:40 UTC session-flat exit at TP 2R, mfe, mae, bars."""
    M = len(sig); K = len(tps); N = len(c)
    eidx = np.full(M, -1, np.int64); entry = np.full(M, np.nan); risk = np.full(M, np.nan); R = np.full((M, K), np.nan)
    Rflat = np.full(M, np.nan); mfe = np.full(M, np.nan); mae = np.full(M, np.nan); bars = np.zeros(M, np.int64)
    for m in range(M):
        i = sig[m]; s = side[m]; sl = stop[m]
        if limit:
            e = level[m]; rk = (e - sl) * s
            if not rk > 0: continue
            f = -1
            for b in range(i + 1, min(N, i + 1 + wlim)):
                if (s > 0 and l[b] <= e) or (s < 0 and h[b] >= e): f = b; break
                if (s > 0 and h[b] >= e + 2 * rk) or (s < 0 and l[b] <= e - 2 * rk): break
            if f < 0: continue
            if (s > 0 and o[f] < e) or (s < 0 and o[f] > e): e = o[f]; rk = (e - sl) * s      # gapped through the limit: fill at the open
            if not rk > 0: continue
        else:
            f = i + 1
            if f >= N: continue
            e = o[f]; rk = (e - sl) * s
            if not rk > 0: continue
        eidx[m] = f; entry[m] = e; risk[m] = rk
        done = np.zeros(K, np.bool_); nd = 0; fdone = False; hi = 0.0; lo = 0.0; end = min(N, f + H); last = f
        for b in range(f, end):
            last = b
            # stop first (gap through the stop fills at the open)
            hit = (s > 0 and l[b] <= sl) or (s < 0 and h[b] >= sl)
            if hit:
                px = sl
                if (s > 0 and o[b] < sl) or (s < 0 and o[b] > sl): px = o[b]
                r = (px - e) * s / rk
                for k in range(K):
                    if not done[k]: R[m, k] = r; done[k] = True
                if not fdone: Rflat[m] = r; fdone = True
                lo = min(lo, r); break
            fav = ((h[b] - e) if s > 0 else (e - l[b])) / rk; adv = ((l[b] - e) if s > 0 else (e - h[b])) / rk
            hi = max(hi, fav); lo = min(lo, adv)
            if not (limit and b == f):                  # on a limit fill bar the target is not credited (cannot know the order)
                for k in range(K):
                    if not done[k] and fav >= tps[k]: R[m, k] = tps[k]; done[k] = True
                if not fdone and fav >= 2.0: Rflat[m] = 2.0; fdone = True
            if not fdone and dur < 86400:
                sod = (t[b] + dur) % 86400
                if sod >= 78000 and sod < 78000 + max(dur, 3600): Rflat[m] = (c[b] - e) * s / rk; fdone = True
            nd = 0
            for k in range(K): nd += done[k]
            if nd == K and fdone: break
        r = (c[last] - e) * s / rk
        for k in range(K):
            if not done[k]: R[m, k] = r
        if not fdone: Rflat[m] = r
        mfe[m] = hi; mae[m] = lo; bars[m] = last - f + 1
    return eidx, entry, risk, R, Rflat, mfe, mae, bars

def load(sym, tf):
    if tf == "4h":
        d = pd.read_parquet(f"{DATA}/1h/{sym}.parquet"); g = d.t // 14400
        d = d.assign(g=g).groupby("g").agg(t=("t", "first"), o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last")); d["t"] = d.index * 14400
        return d.reset_index(drop=True)
    if tf == "45m":
        d = pd.read_parquet(f"{DATA}/15m/{sym}.parquet"); g = d.t // 2700
        d = d.assign(g=g).groupby("g").agg(t=("t", "first"), o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size"))
        d["t"] = d.index * 2700
        return d[d.n == 3].drop(columns="n").reset_index(drop=True)
    d = pd.read_parquet(f"{DATA}/{tf}/{sym}.parquet")[["t", "o", "h", "l", "c"]]
    if tf != "1d": d["t"] = d.t // TFSEC[tf] * TFSEC[tf]
    d = d.drop_duplicates("t").reset_index(drop=True)
    if tf == "1d":      # Yahoo FX daily bars in 2022-2025 carry close == open; repair such closes with the next bar's open
        bad = (d.c - d.o).abs() < 1e-9 * d.c; nxt = d.o.shift(-1)
        d.loc[bad & nxt.notna(), "c"] = nxt[bad & nxt.notna()]; d["h"] = d[["h", "c"]].max(axis=1); d["l"] = d[["l", "c"]].min(axis=1)
    # bad-tick guard: a bar whose range is > 25x the rolling median range is a data error on Yahoo FX
    rng = (d.h - d.l); med = rng.rolling(200, min_periods=20).median().bfill()
    return d[(rng <= 25 * med) | (med <= 0)].reset_index(drop=True)

def htf_trend(src, key, src_dur):
    """close-swing trend of the src bars grouped by `key`; returns (end_time_of_group, trend)."""
    g = src.assign(g=key).groupby("g").agg(t=("t", "last"), c=("c", "last"))
    return (g.t.values + src_dur).astype(np.int64), trend_state(g.c.values.astype(float))

def map_trend(ends, st, bar_end):
    idx = np.searchsorted(ends, bar_end, "right") - 1
    return np.where(idx >= 0, st[np.clip(idx, 0, len(st) - 1)], 0.0)

def run_symbol(sym, tf):
    d = load(sym, tf)
    if len(d) < 300: return None
    t = d.t.values.astype(np.int64); o, h, l, c = (d[k].values.astype(float) for k in "ohlc"); dur = TFSEC[tf]; N = len(c)
    a = atr_wilder(h, l, c, 14); a100 = atr_wilder(h, l, c, 100)
    # HTF trends (A = slow, B = fast)
    if tf == "1d":
        dt = pd.to_datetime(d.t, unit="s"); A = htf_trend(d, (dt.dt.year * 12 + dt.dt.month).values, 86400); B = htf_trend(d, ((d.t + 3 * 86400) // (7 * 86400)).values, 86400)
    else:
        s1 = load(sym, "1h")
        if tf == "4h": A = htf_trend(s1, ((s1.t + 3 * 86400 + 7200) // (7 * 86400)).values, 3600); B = htf_trend(s1, ((s1.t + 7200) // 86400).values, 3600)
        else: A = htf_trend(s1, ((s1.t + 7200) // 86400).values, 3600); B = htf_trend(s1, (s1.t // 14400).values, 3600)   # D (22:00 UTC roll) + 4H
    be = t + dur; tA = map_trend(*A, be); tB = map_trend(*B, be)
    mx100 = roll_max(h, 100); mn100 = -roll_max(-l, 100); mx50 = roll_max(h, 50); mn50 = -roll_max(-l, 50)
    sod = t % 86400; cp = cost_px(sym); sp = spread_px(sym); out = []
    def emit(arch, sig, side, limit, level, stop):
        if not len(sig): return
        eidx, entry, risk, R, Rflat, mfe, mae, bars = simulate(t, o, h, l, c, sig, side, limit, level, stop, HOLD[tf], 20, dur, TPS)
        ok = (eidx >= 0) & (risk >= 5 * cp)                      # hard floor: cost may never exceed 20% of the stop
        if not ok.any(): return
        i = sig[ok]; s = side[ok]; e = entry[ok]; rk = risk[ok]
        ref = np.where(limit, level[ok], c[i])                    # price known when the order is decided
        rr = np.where(limit, np.abs(level[ok] - stop[ok]), np.abs(c[i] - stop[ok]))
        pos = (ref - mn100[i]) / np.where(mx100[i] > mn100[i], mx100[i] - mn100[i], np.nan)
        br = (h[i] - l[i]); cl = np.where(br > 0, (c[i] - l[i]) / np.where(br > 0, br, 1), 0.5)
        m20 = c[i] - c[np.maximum(i - 20, 0)]
        bits = ((tA[i] == s) * 1 | (tB[i] == s) * 2 | ((sod[i] >= 7 * 3600) & (sod[i] < 17 * 3600) if dur < 14400 else np.ones(len(i), bool)) * 4
                | (a[i] <= a100[i]) * 8 | np.where(s > 0, pos <= 0.35, pos >= 0.65) * 16 | (rr >= 20 * cp) * 32 | (np.sign(m20) == s) * 64
                | np.where(s > 0, mx50[i] - ref >= 2 * rr, ref - mn50[i] >= 2 * rr) * 128 | np.where(s > 0, cl >= 0.7, cl <= 0.3) * 256)
        df = pd.DataFrame(dict(sym=sym, tf=tf, arch=arch, t=t[eidx[ok]], tsig=t[i], side=s, entry=e, risk=rk, costR=cp / rk, stop_x_spread=rk / sp,
                               atrR=a[i] / rk, bits=bits.astype(np.int32), Rflat2=Rflat[ok], mfe=mfe[ok], mae=mae[ok], bars=bars[ok]))
        for k, tp in enumerate(TPS): df[f"R{tp:g}"] = R[ok, k]
        out.append(df)
    q, s, lo, hi = gen_base(c, a, 6, 1.0, 0.5, 3)
    if len(q):
        edge = np.where(s > 0, hi, lo); base = np.where(s > 0, lo, hi); st = base - s * 0.1 * a[q]
        emit("BASE", q, s, True, edge, st)
        emit("BASE40", q, s, True, edge, edge - s * np.maximum(np.abs(edge - st), 40 * sp))
    z = np.zeros(1)
    i_, s_, st_ = gen_sweep(h, l, c, a, 3); emit("SWEEP", i_, s_, False, np.zeros(len(i_)), st_)
    if dur <= 3600:
        i_, s_, st_ = gen_asia(t, h, l, c, a, dur); emit("ASIA", i_, s_, False, np.zeros(len(i_)), st_)
    i_, s_, st_ = gen_breakout(h, l, c, a, 20); emit("BREAKOUT", i_, s_, False, np.zeros(len(i_)), st_)
    i_, s_, st_ = gen_random(c, a, 7, abs(hash(sym + tf)) % 100000); emit("RANDOM", i_, s_, False, np.zeros(len(i_)), st_)
    return pd.concat(out, ignore_index=True) if out else None

if __name__ == "__main__":
    syms = FX + [k + "_F" for k in FUT]; frames = []
    for tf in TFSEC:
        n = 0
        for sym in syms:
            try:
                r = run_symbol(sym, tf)
                if r is not None: frames.append(r); n += len(r)
            except Exception as e:
                print("ERR", sym, tf, type(e).__name__, e)
        print(tf, n, flush=True)
    df = pd.concat(frames, ignore_index=True); df["cls"] = np.where(df.sym.str.endswith("_F"), "FUT", "FX")
    df.to_parquet(f"{DATA}/cands.parquet"); print(len(df), "candidates ->", f"{DATA}/cands.parquet")
    print(df.groupby(["arch", "tf"]).size().unstack().fillna(0).astype(int))
