#!/usr/bin/env python3
"""pb90v_indep.py - reviewer's INDEPENDENT re-implementation of the v90 live layer's P3 detector and the 1H-path entry / stop / target,
written from the Pine text (reference/points_boxes_v90.pine 1556-1590, 1635-1678, 1733-1795, 1840-1846) without using pb90_port code.
Plain Python lists, no numba. Reads the raw parquet itself.

Usage: python3 pb90v_indep.py            -> signal-by-signal comparison with data/pb90_trades.parquet (book == '1h')
"""
import os, sys
import numpy as np, pandas as pd

RAW = "data/1h/{}.parquet"
SRC = dict(XAUUSD="GC_F", XAGUSD="SI_F", NAS100="NQ_F", US30="YM_F")
NY = "America/New_York"


def bars(sym, drop_weekend_stub=True):
    """raw Yahoo 1H bars. t floored to the hour (24 half-hour-stamped futures bars exist). Optionally drop bars a TradingView OANDA chart
    does not have: anything from Friday 17:00 New York up to Sunday 17:00 New York."""
    d = pd.read_parquet(RAW.format(SRC.get(sym, sym)))[["t", "o", "h", "l", "c"]].copy()
    d["t"] = (d.t // 3600) * 3600
    d = d.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    ny = pd.to_datetime(d.t, unit="s", utc=True).dt.tz_convert(NY)
    wd, hr = ny.dt.dayofweek, ny.dt.hour                      # Monday = 0
    closed = ((wd == 4) & (hr >= 17)) | (wd == 5) | ((wd == 6) & (hr < 17))
    if drop_weekend_stub:
        d = d[~closed.values].reset_index(drop=True)
    return d


def pivots(h, l, n, tie):
    """ph[i], pl[i] = value of ta.pivothigh(high, n, n) / ta.pivotlow(low, n, n) on bar i (pivot bar is i - n), nan when none.
    tie 'A': centre strictly beyond the n bars to its right, beyond-or-equal to the n bars to its left   (the port's default)
    tie 'B': strictly beyond on both sides
    tie 'C': strictly beyond the left bars, beyond-or-equal to the right bars (the mirror reading)"""
    N = len(h); ph = [float("nan")] * N; pl = [float("nan")] * N
    for i in range(2 * n, N):
        c = i - n
        L = range(c - n, c); R = range(c + 1, c + n + 1)
        if tie == "A":
            hi = all(h[k] <= h[c] for k in L) and all(h[k] < h[c] for k in R)
            lo = all(l[k] >= l[c] for k in L) and all(l[k] > l[c] for k in R)
        elif tie == "B":
            hi = all(h[k] < h[c] for k in L) and all(h[k] < h[c] for k in R)
            lo = all(l[k] > l[c] for k in L) and all(l[k] > l[c] for k in R)
        else:
            hi = all(h[k] < h[c] for k in L) and all(h[k] <= h[c] for k in R)
            lo = all(l[k] > l[c] for k in L) and all(l[k] > l[c] - 0 for k in R) if False else \
                 (all(l[k] > l[c] for k in L) and all(l[k] >= l[c] for k in R))
        if hi: ph[i] = h[c]
        if lo: pl[i] = l[c]
    return ph, pl


def p3_births(h, l, n=2, tie="A"):
    """Pine 1556-1590, transcribed statement by statement. Returns list of (bar, dir, p3)."""
    ph, pl = pivots(h, l, n, tie)
    ty, pp, out = [], [], []
    for i in range(len(h)):
        new = False
        for side in (0, 1):
            p = ph[i] if side == 0 else pl[i]
            t = 1 if side == 0 else -1
            if p == p:                                        # not na
                new = True
                if ty and ty[-1] == t:
                    if (t == 1 and p > pp[-1]) or (t == -1 and p < pp[-1]):
                        pp[-1] = p
                else:
                    ty.append(t); pp.append(p)
                    if len(ty) > 8:
                        ty.pop(0); pp.pop(0)
        if new and len(ty) >= 3:
            k = len(ty) - 3
            t0, q1, q3 = ty[k], pp[k], pp[k + 2]
            if k >= 2:
                q0 = pp[k - 2]
                turn = q1 > q0 if t0 == 1 else q1 < q0
                if turn and ty[k + 1] == -t0 and ty[k + 2] == t0 and (q3 < q1 if t0 == 1 else q3 > q1):
                    out.append((i, -t0, q3))
    return out


def prior_levels(d):
    """Pine 1635-1678: prior week high/low and prior forex-day high/low as known ON each bar (week / day roll at 17:00 New York).
    Done with pandas group-bys (not the bar loop the Pine and the port use) so that it is a genuinely different computation."""
    ny = pd.to_datetime(d.t, unit="s", utc=True).dt.tz_convert(NY).dt.tz_localize(None) + pd.Timedelta(hours=7)
    day = ny.dt.normalize()
    week = day - pd.to_timedelta(ny.dt.dayofweek, unit="D")   # Monday of the shifted date == Pine's lvWkKey
    out = {}
    for name, key in (("pw", week), ("pd", day)):
        g = d.groupby(key.values).agg(h=("h", "max"), l=("l", "min")).sort_index()
        prev = g.shift(1)                                     # the previous key that EXISTS in the data, as the Pine's var logic does
        out[name + "H"] = prev.h.reindex(key.values).values
        out[name + "L"] = prev.l.reindex(key.values).values
    return out


def nearest(hi, lo, buy, ent):
    c = [x for x in (hi, lo) if x == x and (x > ent if buy else x < ent)]
    if not c: return float("nan")
    return min(c) if buy else max(c)


def target(sym, buy, ent, risk, pwH, pwL, pdH, pdL):
    """lvPlanTgt / lvPwTgt (Pine 1733-1795) for the 1H path."""
    sg = 1.0 if buy else -1.0
    R = lambda m: ent + sg * m * risk
    if sym == "EURNZD":
        b = nearest(pdH, pdL, buy, ent); return b if b == b else R(3.0)
    if sym == "EURAUD":
        b = nearest(pdH, pdL, buy, ent)
        if b == b and sg * (b - ent) / risk >= 1.5: return b
        w = nearest(pwH, pwL, buy, ent)
        return w if (w == w and sg * (w - ent) / risk >= 1.5) else R(3.0)
    if sym == "EURUSD":
        b = nearest(pdH, pdL, buy, ent); return b if b == b else R(1.5)
    if sym == "XAUUSD": return R(6.0)
    if sym == "XAGUSD": return R(3.0)
    if sym == "GBPAUD":
        b = nearest(pdH, pdL, buy, ent); return b if b == b else R(2.0)
    if sym in ("NAS100", "US30"): return R(1.5)
    w = nearest(pwH, pwL, buy, ent); return w if w == w else R(2.0)


def signals_1h(sym, tie="A", drop_weekend_stub=True):
    d = bars(sym, drop_weekend_stub)
    h, l, c, t = d.h.tolist(), d.l.tolist(), d.c.tolist(), d.t.tolist()
    lv = prior_levels(d)
    rows = []
    for i, dr, p3 in p3_births(h, l, 2, tie):
        buy = dr == 1; ent = c[i]; risk = abs(ent - p3)
        ok = risk > 0 and (ent - p3) * dr > 0
        tgt = target(sym, buy, ent, risk, lv["pwH"][i], lv["pwL"][i], lv["pdH"][i], lv["pdL"][i]) if risk > 0 else float("nan")
        rows.append(dict(sym=sym, t=t[i] + 3600, side=dr, ent=ent, stp=p3, tgt=tgt, okside=ok))
    return d, pd.DataFrame(rows)


def compare(syms):
    P = pd.read_parquet("data/pb90_trades.parquet"); P = P[P.book == "1h"]
    lines = []; tot = dict(port=0, mine=0, both=0, exact=0)
    lines.append(f"{'symbol':<8}{'port':>7}{'mine':>7}{'same bar+side':>15}{'exact 5-field':>15}{'port only':>11}{'mine only':>11}{'stop diff':>11}{'tgt diff':>10}{'ent diff':>10}")
    for s in syms:
        _, M = signals_1h(s)
        p = P[P.sym == s][["t", "side", "ent", "stp", "tgt", "okside", "qual"]]
        j = p.merge(M, on=["t", "side"], how="outer", suffixes=("_p", "_m"), indicator=True)
        both = j[j._merge == "both"]
        tol = 1e-9
        de = (both.ent_p - both.ent_m).abs() > tol; ds = (both.stp_p - both.stp_m).abs() > tol
        dt = ((both.tgt_p - both.tgt_m).abs() > tol) & ~(both.tgt_p.isna() & both.tgt_m.isna())
        exact = int((~de & ~ds & ~dt).sum())
        lines.append(f"{s:<8}{len(p):>7}{len(M):>7}{len(both):>15}{exact:>15}{int((j._merge == 'left_only').sum()):>11}{int((j._merge == 'right_only').sum()):>11}{int(ds.sum()):>11}{int(dt.sum()):>10}{int(de.sum()):>10}")
        tot["port"] += len(p); tot["mine"] += len(M); tot["both"] += len(both); tot["exact"] += exact
        bad = both[de | ds | dt]
        for _, r in bad.head(5).iterrows():
            lines.append(f"    mismatch {s} {pd.Timestamp(r.t, unit='s')} side {r.side:+d} ent {r.ent_p}/{r.ent_m} stp {r.stp_p}/{r.stp_m} tgt {r.tgt_p}/{r.tgt_m} okside {r.okside_p}")
        for _, r in j[j._merge != "both"].head(5).iterrows():
            lines.append(f"    {r._merge} {s} {pd.Timestamp(r.t, unit='s')} side {r.side:+d}")
    lines.append(f"{'TOTAL':<8}{tot['port']:>7}{tot['mine']:>7}{tot['both']:>15}{tot['exact']:>15}")
    return "\n".join(lines)


def variants(syms):
    """how much the two things the Pine text does not settle move the SIGNAL LIST: pivot tie rule, and the Friday-17:00 stub bars."""
    out = [f"{'symbol':<8}{'base n':>8}" + "".join(f"{x:>26}" for x in ("tie B (strict both)", "tie C (mirror)", "stub bars kept"))]
    for s in syms:
        _, A = signals_1h(s); ka = set(zip(A.t, A.side, A.stp.round(9)))
        row = f"{s:<8}{len(A):>8}"
        for kw in (dict(tie="B"), dict(tie="C"), dict(drop_weekend_stub=False)):
            _, V = signals_1h(s, **kw); kv = set(zip(V.t, V.side, V.stp.round(9)))
            row += f"{f'n {len(V)}  same {len(ka & kv)} ({100 * len(ka & kv) / len(ka):.1f}%)':>26}"
        out.append(row)
    return "\n".join(out)


if __name__ == "__main__":
    S = ["EURUSD", "GBPJPY", "XAUUSD", "NAS100", "GBPUSD", "EURNZD", "EURAUD", "GBPAUD", "XAGUSD", "AUDCAD"]
    txt = "INDEPENDENT 1H-PATH SIGNALS vs PORT (key = signal-bar close time + side; then entry, stop, target to 1e-9)\n" + compare(S)
    txt += "\n\nSIGNAL-LIST SENSITIVITY (my implementation; 'same' = same bar, side and stop as the base list)\n" + variants(S)
    print(txt); open("data/pb90v_indep_out.txt", "w").write(txt + "\n")
    sys.stdout.flush(); os._exit(0)
