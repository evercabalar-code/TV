#!/usr/bin/env python3
"""lab5_v28.py - replay of George's v28 ORIGIN-BASE / FIRST-RETURN / FAILED-SWEEP process. pivots2(), origins() and the trigger logic of
signals_pair() are copied from live_scan_v28.py; the gates of build() are applied at the trigger bar, historically, one by one.
Shows (1) how many triggers each parameter rejects, (2) what the rejected trades would have done, (3) one-at-a-time relaxations. -> report6.txt
Assumptions (helper modules were not uploaded): spread table from lab.py, HTF bars anchored 22:00 UTC, market entry at the trigger close,
2R target, stop first inside a bar, cost = spread + commission."""
import numpy as np, pandas as pd
from zoneinfo import ZoneInfo
from dl_yahoo import FX
from lab import atr_wilder, cost_px, spread_px, load
out = []; P = lambda *a: (out.append(" ".join(str(x) for x in a)), print(*a))
UNI = FX + ["GC_F", "SI_F", "NQ_F", "YM_F"]
PAIRS = {"1h-5m": ("1h", "5m", 576), "4h-15m": ("4h", "15m", 672), "d-30m": ("D", "30m", 480), "d-1h": ("D", "1h", 240), "w-4h": ("W", "4h", 336)}
SEC = {"5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "D": 86400, "W": 604800}; MAXB = 20; BUF = 0.1

def pivots2(h, l):
    n = len(h); ph = np.zeros(n, bool); pl = np.zeros(n, bool)
    for j in range(2, n - 2):
        ph[j] = h[j] > max(h[j-2], h[j-1], h[j+1], h[j+2]); pl[j] = l[j] < min(l[j-2], l[j-1], l[j+1], l[j+2])
    return ph, pl

def origins(h, l, c, a, ph, pl, M, hl):
    n = len(c); out_ = []; lastPH = lastPL = np.nan
    for p in range(2, n - 2):
        j = p - 1
        if j >= 2:
            if ph[j]: lastPH = h[j]
            if pl[j]: lastPL = l[j]
        ai = a[p]
        if not ai > 0: continue
        for side in (1, -1):
            if side > 0:
                if not (pl[p] and lastPH == lastPH): continue
                if hl and not (lastPL == lastPL and l[p] > lastPL): continue
                Pv = l[p]; ext = h[p]
            else:
                if not (ph[p] and lastPL == lastPL): continue
                if hl and not (lastPH == lastPH and h[p] < lastPH): continue
                Pv = h[p]; ext = l[p]
            for q in range(p + 1, min(n, p + 1 + MAXB)):
                if (side > 0 and c[q] < Pv) or (side < 0 and c[q] > Pv): break
                ext = max(ext, h[q]) if side > 0 else min(ext, l[q]); run = (ext - Pv) if side > 0 else (Pv - ext)
                brk = (c[q] > lastPH) if side > 0 else (c[q] < lastPL)
                if brk and run >= M * ai: out_.append((side, p, Pv, max(q, p + 2), ai)); break
    return out_

def bos_series(h, l, c):
    """direction of the last close beyond a confirmed 2/2 swing, after each bar (struct_state 'bos', as a time series)."""
    ph, pl = pivots2(h, l); n = len(c); SH = SL = np.nan; bos = 0; o = np.zeros(n)
    for k in range(n):
        j = k - 2
        if j >= 2:
            if ph[j]: SH = h[j]
            if pl[j]: SL = l[j]
        if SH == SH and c[k] > SH: bos = 1; SH = np.nan
        elif SL == SL and c[k] < SL: bos = -1; SL = np.nan
        o[k] = bos
    return o

def htf(sym, name):
    s = load(sym, "1h"); step = SEC[name]; off = 7200 if name != "W" else 7200 + 3 * 86400       # 22:00 UTC day roll; week from Sunday 22:00
    if name == "1h": g = s.copy(); g["end"] = g.t + 3600; return g
    key = (s.t + off) // step; g = s.assign(k=key).groupby("k").agg(t=("t", "first"), o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), last=("t", "last"))
    g["t"] = g.index * step - off; g["end"] = g["last"] + 3600; return g.reset_index(drop=True)

PT = ZoneInfo("America/Los_Angeles")
def run_pair(sym, pair, M=1.5, hl=True, tolk=0.25):
    bias, tf, W = PAIRS[pair]
    T = load(sym, tf) if tf != "4h" else load(sym, "4h")
    if len(T) < 200: return []
    B = htf(sym, bias); Dd = htf(sym, "D"); H4 = htf(sym, "4h")
    if len(B) < 40: return []
    bh, bl, bc = (B[k].values.astype(float) for k in "hlc"); ab = atr_wilder(bh, bl, bc); ph, pl = pivots2(bh, bl)
    orgs = origins(bh, bl, bc, ab, ph, pl, M, hl)
    t = T.t.values.astype(np.int64); o, h, l, c = (T[k].values.astype(float) for k in "ohlc"); n = len(c); dur = SEC[tf]; at_ = atr_wilder(h, l, c)
    rmax = pd.Series(h).rolling(100, min_periods=50).max().values; rmin = pd.Series(l).rolling(100, min_periods=50).min().values
    bD = bos_series(*(Dd[k].values.astype(float) for k in "hlc")); b4 = bos_series(*(H4[k].values.astype(float) for k in "hlc"))
    Bend = B.end.values; Bt = B.t.values; Bo = B.o.values.astype(float); sp = spread_px(sym); cp = cost_px(sym); rows = []
    ptt = pd.to_datetime(t + dur, unit="s", utc=True).tz_convert(PT); pth = ptt.hour.values; ptm = pth * 60 + ptt.minute.values; pto = pd.to_datetime(t, unit="s", utc=True).tz_convert(PT).hour.values
    for (s, p, Pv, arm, ai) in orgs:
        tol = tolk * ai; k0 = int(np.searchsorted(t, Bend[arm], "left")); r = None
        if k0 >= n or Bend[arm] < t[0]: continue
        for k in range(k0, min(n, k0 + W)):
            if s > 0 and l[k] <= Pv + tol: r = ("swept" if c[k] < Pv else "entry", k); break
            if s < 0 and h[k] >= Pv - tol: r = ("swept" if c[k] > Pv else "entry", k); break
        if r is None: continue
        k = r[1]; at = at_[k]
        if r[0] == "swept" or not at > 0 or k + 1 >= n:
            rows.append(dict(sym=sym, pair=pair, t=int(t[k]), stage="swept" if r[0] == "swept" else "nodata")); continue
        e = c[k]; rr = rmax[k] - rmin[k]; pos = (e - rmin[k]) / rr if rr > 0 else 0.5
        wick = l[k] if s > 0 else h[k]; sl = wick - s * BUF * at; risk = abs(e - sl); mn = 3.0 * sp
        if risk < mn: sl = e - s * mn; risk = mn
        tc = t[k] + dur; ib = int(np.searchsorted(Bt, t[k], "right")) - 1; ho = Bo[ib] if ib >= 0 else e
        iD = int(np.searchsorted(Dd.end.values, tc, "right")) - 1; i4 = int(np.searchsorted(H4.end.values, tc, "right")) - 1
        g = dict(amd=bool((e <= ho) if s > 0 else (e >= ho)), outer=bool((pos <= 0.2) if s > 0 else (pos >= 0.8)),
                 htf=bool(iD >= 0 and i4 >= 0 and bD[iD] == s and b4[i4] == s), stop40=bool(risk >= 40 * sp), cost5=bool(sp <= 0.05 * risk),
                 roll=bool(not (tf in ("5m", "15m", "30m", "1h") and pto[k] == 14)))
        def sim(sl, tpR):
            rk = (e - sl) * s; tp = e + s * tpR * rk; Rrun = np.nan; Rflat = np.nan; mfe = 0.0
            for b in range(k + 1, min(n, k + 1 + 2000)):
                if (s > 0 and l[b] <= sl) or (s < 0 and h[b] >= sl):
                    px = o[b] if ((s > 0 and o[b] < sl) or (s < 0 and o[b] > sl)) else sl; rv = (px - e) * s / rk
                    if Rrun != Rrun: Rrun = rv
                    if Rflat != Rflat: Rflat = rv
                    break
                mfe = max(mfe, ((h[b] - e) if s > 0 else (e - l[b])) / rk)
                if (s > 0 and h[b] >= tp) or (s < 0 and l[b] <= tp):
                    if Rrun != Rrun: Rrun = tpR
                    if Rflat != Rflat: Rflat = tpR
                    break
                if Rflat != Rflat and 13 * 60 + 45 <= ptm[b] < 13 * 60 + 45 + max(dur // 60, 15): Rflat = (c[b] - e) * s / rk
            if Rrun != Rrun: Rrun = (c[min(n, k + 2001) - 1] - e) * s / rk
            if Rflat != Rflat: Rflat = Rrun
            return Rrun, Rflat, mfe
        Rrun, Rflat, mfe = sim(sl, 2.0)
        # REDESIGN: stop belongs to the LEVEL, not the candle: beyond the origin by 0.5 x ATR of the BIAS timeframe
        sl2 = Pv - s * 0.5 * ai; risk2 = (e - sl2) * s; S2 = {}
        if risk2 > 0:
            for tpR in (1.0, 2.0):
                r_, f_, m_ = sim(sl2, tpR); S2[f"s2run{tpR:g}"] = r_; S2[f"s2flat{tpR:g}"] = f_
            S2.update(s2x=risk2 / sp, s2cost=cp / risk2, s2mfe=m_)
        rows.append(dict(sym=sym, pair=pair, t=int(t[k]), stage="trigger", side=s, x_spread=risk / sp, risk_atr=risk / at, costR=cp / risk, Rrun=Rrun, Rflat=Rflat, mfe=mfe, **g, **S2))
    return rows

if __name__ == "__main__":
    rows = []
    for pair in PAIRS:
        for s in UNI:
            try: rows += run_pair(s, pair)
            except Exception as e: print("ERR", s, pair, type(e).__name__, e)
    A = pd.DataFrame(rows); A.to_parquet("data/v28.parquet"); X = A[A.stage == "trigger"].copy(); G = ["htf", "amd", "outer", "stop40", "cost5", "roll"]
    for g in G: X[g] = X[g].astype(bool)
    X["net"] = X.Rflat - X.costR; X["netrun"] = X.Rrun - X.costR; X["ok"] = X[G].all(axis=1); X["wk"] = X.t // 604800
    span = {p: (X[X.pair == p].t.max() - X[X.pair == p].t.min()) / 604800 for p in PAIRS}
    P("v28 REPLAY - 32 instruments (28 FX + gold, silver, Nasdaq, Dow). History: 15m/30m/5m entries = 60 trading days; 1h and 4h entries = 2.8 years.")
    P("\n1. THE FUNNEL: of every first-return probe candle (origin found, first return, wick in and close back), how many pass each gate ON ITS OWN, and all together")
    P(f"{'pair':>7}{'weeks':>6}{'probes':>7}{'swept':>7}{'triggers':>9} |" + "".join(f"{g:>8}" for g in G) + f" |{'ALL':>6}{'per week':>9}")
    for p in PAIRS:
        a = A[A.pair == p]; x = X[X.pair == p]
        P(f"{p:>7}{span[p]:>6.0f}{len(a):>7}{(a.stage=='swept').sum():>7}{len(x):>9} |" + "".join(f"{100*x[g].mean():>7.0f}%" for g in G) + f" |{x.ok.sum():>6}{x.ok.sum()/span[p]:>9.2f}")
    P("\n2. WHY stop40 REJECTS: the stop is the probe candle's wick + 0.1 ATR of the ENTRY timeframe; the rule demands 40x spread. Stop size in spreads at the trigger:")
    P(f"{'pair':>7}{'median':>8}{'25%':>7}{'75%':>7}{'90%':>7}{'>=40x':>7}{'>=20x':>7}{'>=10x':>7}   median stop in entry-TF ATR")
    for p in PAIRS:
        x = X[X.pair == p].x_spread; P(f"{p:>7}{x.median():>8.1f}{x.quantile(.25):>7.1f}{x.quantile(.75):>7.1f}{x.quantile(.9):>7.1f}{100*(x>=40).mean():>6.0f}%{100*(x>=20).mean():>6.0f}%{100*(x>=10).mean():>6.0f}%   {X[X.pair==p].risk_atr.median():.2f}")
    def st(x, col="net"):
        if len(x) < 5: return f"{len(x):>6}{'':>7}{'':>8}{'':>6}"
        w = x.groupby("wk")[col].sum(); t = w.sum() / (w.std(ddof=1) * np.sqrt(len(w))) if len(w) > 2 and w.std() > 0 else np.nan
        return f"{len(x):>6}{100*(x[col]>0).mean():>6.1f}%{x[col].mean():>+8.3f}{t:>+6.1f}"
    P("\n3. WHAT EACH GATE KEEPS OUT: result of the trades it passes vs the trades it rejects (2R target, 13:45 PT flat, net of cost; n, win%, avg R, t)")
    P(f"{'pair':>7}{'gate':>8} |{'PASSES':>27} |{'REJECTS':>27}")
    for p in PAIRS:
        x = X[X.pair == p]
        for g in G: P(f"{p:>7}{g:>8} |{st(x[x[g]])} |{st(x[~x[g]])}")
        P(f"{p:>7}{'ALL':>8} |{st(x[x.ok])} |{st(x[~x.ok])}   all triggers, no gates: {st(x)}")
    P("\n4. LIVE CONFIG and ONE-AT-A-TIME relaxations (trades per week across all 32 instruments; net avg R with 13:45 flat | letting it run)")
    def cfg(x, drop=(), s20=False, widen=None):
        gs = [g for g in G if g not in drop and not (s20 and g == "stop40")]; m = x[gs].all(axis=1)
        if s20: m &= x.x_spread >= 20
        return x[m]
    P(f"{'pair':>7} {'config':<34}{'n':>6}{'/week':>7}{'win%':>7}{'flat':>8}{'t':>6}{'run':>8}")
    for p in PAIRS:
        x = X[X.pair == p]
        for nm, kw in [("LIVE (all gates)", {}), ("stop >= 20x instead of 40x", dict(s20=True)), ("no stop40 (cost5 keeps >= 20x)", dict(drop=("stop40",))), ("no stop gates at all", dict(drop=("stop40", "cost5"))),
                       ("no outer-20% gate", dict(drop=("outer",))), ("no AMD gate", dict(drop=("amd",))), ("no D+4H structure gate", dict(drop=("htf",))), ("no gates", dict(drop=tuple(G)))]:
            y = cfg(x, **kw)
            if len(y) < 3: P(f"{p:>7} {nm:<34}{len(y):>6}{len(y)/span[p]:>7.2f}"); continue
            w = y.groupby("wk").net.sum(); t = w.sum() / (w.std(ddof=1) * np.sqrt(len(w))) if len(w) > 2 and w.std() > 0 else np.nan
            P(f"{p:>7} {nm:<34}{len(y):>6}{len(y)/span[p]:>7.2f}{100*(y.net>0).mean():>6.1f}%{y.net.mean():>+8.3f}{t:>+6.1f}{y.netrun.mean():>+8.3f}")
    P("\n5. Does the probe candle itself work? hit rate of +1R / +2R before the stop, all triggers, no session rule (coin flip: 50% / 33%)")
    for p in PAIRS:
        x = X[X.pair == p]; P(f"{p:>7}: reached +1R {100*(x.mfe>=1).mean():.1f}%   reached +2R {100*(x.Rrun>=2).mean():.1f}%   avg cost per trade {x.costR.mean():.3f}R   n={len(x)}")
    P("\n6. REDESIGN: same origin / first-return / probe candle, but the stop sits beyond the ORIGIN by 0.5 ATR of the bias timeframe (level-sized, not wick-sized)")
    P("   gates: D+4H structure, AMD, outer 20%, rollover, stop >= 20x spread.  n, trades/week, stop in spreads (median), then net avg R: 1R flat | 1R run | 2R flat | 2R run, t on 2R-run")
    for p in PAIRS:
        x = X[(X.pair == p) & X.s2x.notna()]
        for nm, m in (("all triggers, no gates", x.s2x > 0), ("stop >= 20x only", x.s2x >= 20), ("all gates + stop >= 20x", x[["htf", "amd", "outer", "roll"]].all(axis=1) & (x.s2x >= 20))):
            y = x[m]
            if len(y) < 3: P(f"{p:>7} {nm:<26}{len(y):>6}{len(y)/span[p]:>7.2f}"); continue
            n2 = y.s2run2 - y.s2cost; w = n2.groupby(y.wk).sum(); t = w.sum() / (w.std(ddof=1) * np.sqrt(len(w))) if len(w) > 2 and w.std() > 0 else np.nan
            P(f"{p:>7} {nm:<26}{len(y):>6}{len(y)/span[p]:>7.2f}{y.s2x.median():>7.0f}x{(y.s2flat1-y.s2cost).mean():>+8.3f}{(y.s2run1-y.s2cost).mean():>+8.3f}{(y.s2flat2-y.s2cost).mean():>+8.3f}{n2.mean():>+8.3f}{t:>+6.1f}"
              f"   win@1R {100*(y.s2run1>=1).mean():.0f}%  pass 20x: {100*(x.s2x>=20).mean():.0f}%  40x: {100*(x.s2x>=40).mean():.0f}%")
    open("report6.txt", "w").write("\n".join(out))
