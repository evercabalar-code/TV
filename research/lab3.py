#!/usr/bin/env python3
"""lab3.py - TIMING-first and CURRENCY-STRENGTH tests on all 28 FX pairs (1h bars, New York clock, 2.8 yrs; daily for strength, 20+ yrs).
Returns are in units of the pair's prior 14-day average daily range ("ATRd"), net of spread+commission. Fixed rules, nothing tuned. -> report4.txt"""
import numpy as np, pandas as pd
from dl_yahoo import FX
from lab import cost_px, load
out = []; P = lambda *a: (out.append(" ".join(str(x) for x in a)), print(*a))
CUR = ["EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "JPY"]
def table(sym):
    d = load(sym, "1h"); ny = pd.to_datetime(d.t, unit="s", utc=True).dt.tz_convert("America/New_York")
    d["date"] = ny.dt.date.values; d["hr"] = ny.dt.hour.values
    pv = {k: d.pivot_table(index="date", columns="hr", values=k, aggfunc="first").reindex(columns=range(24)) for k in "ohlc"}
    day = pd.DataFrame(dict(h=pv["h"].max(axis=1), l=pv["l"].min(axis=1), n=pv["o"].notna().sum(axis=1)))
    atr = (day.h - day.l).where(day.n >= 18).rolling(14, min_periods=8).mean().shift(1)
    return pv, day, atr
T = {s: table(s) for s in FX}
def split(idx):
    dt = pd.to_datetime(pd.Series(idx)); return np.where(dt < "2025-07-01", 0, np.where(dt < "2026-03-01", 1, 2))
def report(name, R):
    """R: DataFrame date x pair of net returns in ATRd (NaN = no trade)."""
    sp = split(R.index); s = f"{name:<58}"; keep = True
    for k in (0, 1, 2):
        x = R[sp == k]; v = x.stack().dropna(); dsum = x.sum(axis=1)[x.notna().any(axis=1)]
        t = dsum.sum() / (dsum.std(ddof=1) * np.sqrt(len(dsum))) if len(dsum) > 5 else np.nan
        s += f" |{len(v):>6} {100*(v>0).mean():5.1f}% {v.mean():+.3f} t{t:+5.1f}"
        if k < 2 and not v.mean() > 0: keep = False
    P(("KEEP " if keep else "     ") + s)
def tr(sym, side, ent, ext):
    """side (+1/-1/0 per date), entry and exit prices -> net return in ATRd."""
    atr = T[sym][2]; r = side * (ext - ent) / atr - cost_px(sym) / atr
    return r.where((side != 0) & atr.notna() & ent.notna() & ext.notna())
hdr = f"{'':5}{'rule (New York time)':<58} |{'TRAIN  n  win  avg  t':>27} |{'VALIDATE':>27} |{'TEST':>27}"

P("A. CLOCK-TRIGGERED RULES, every pair, every day (entry and exit at fixed New York hours)"); P(hdr)
def each(fn): return pd.DataFrame({s: fn(s, *T[s]) for s in FX})
for h0, h1 in ((3, 12), (8, 16)):
    report(f"midnight-open bias: at {h0:02d}:00 go WITH price vs 00:00 open, out {h1}:00", each(lambda s, pv, day, atr: tr(s, np.sign(pv["o"][h0] - pv["o"][0]), pv["o"][h0], pv["o"][h1])))
    report(f"midnight-open bias: at {h0:02d}:00 go AGAINST it, out {h1}:00", each(lambda s, pv, day, atr: tr(s, -np.sign(pv["o"][h0] - pv["o"][0]), pv["o"][h0], pv["o"][h1])))
def lon_ny(s, pv, day, atr, sgn):
    mv = (pv["o"][8] - pv["o"][3]) / atr; return tr(s, sgn * np.sign(mv).where(mv.abs() > 0.5, 0), pv["o"][8], pv["o"][16])
report("London move >0.5 ATRd (03-08): FADE it at 08:00, out 16:00", each(lambda *a: lon_ny(*a, -1)))
report("London move >0.5 ATRd (03-08): FOLLOW it at 08:00, out 16:00", each(lambda *a: lon_ny(*a, 1)))
def asia(s, pv, day, atr, sgn):
    eh = pd.concat([pv["h"][[19, 20, 21, 22, 23]].shift(1), pv["h"][[0, 1]]], axis=1).max(axis=1); el = pd.concat([pv["l"][[19, 20, 21, 22, 23]].shift(1), pv["l"][[0, 1]]], axis=1).min(axis=1)
    side = pd.Series(0.0, index=eh.index); ent = pd.Series(np.nan, index=eh.index)
    for h in (2, 3, 4, 5):
        c = pv["c"][h]; new = (side == 0) & ((c > eh) | (c < el)); side = side.where(~new, np.where(c > eh, 1.0, -1.0)); ent = ent.where(~new, pv["o"][h + 1])
    return tr(s, sgn * side, ent, pv["o"][12])
report("Asia range (19-02) broken on a 02-05 hourly close: FOLLOW, out 12:00", each(lambda *a: asia(*a, 1)))
report("Asia range (19-02) broken on a 02-05 hourly close: FADE, out 12:00", each(lambda *a: asia(*a, -1)))
def pdsweep(s, pv, day, atr, lo, hi, sgn):
    ph = day.h.shift(1); pl = day.l.shift(1); side = pd.Series(0.0, index=ph.index); ent = pd.Series(np.nan, index=ph.index)
    for h in range(lo, hi):
        up = (pv["h"][h] > ph) & (pv["c"][h] < ph); dn = (pv["l"][h] < pl) & (pv["c"][h] > pl); new = (side == 0) & (up | dn)
        side = side.where(~new, np.where(up, -1.0, 1.0)); ent = ent.where(~new, pv["o"][h + 1])
    return tr(s, sgn * side, ent, pv["o"][16])
report("prev-day high/low swept & closed back, London 03-07: REVERSE, out 16:00", each(lambda *a: pdsweep(*a, 3, 8, 1)))
report("prev-day high/low swept & closed back, NY 08-11: REVERSE, out 16:00", each(lambda *a: pdsweep(*a, 8, 12, 1)))
def pdbreak(s, pv, day, atr, lo, hi):
    ph = day.h.shift(1); pl = day.l.shift(1); side = pd.Series(0.0, index=ph.index); ent = pd.Series(np.nan, index=ph.index)
    for h in range(lo, hi):
        up = pv["c"][h] > ph; dn = pv["c"][h] < pl; new = (side == 0) & (up | dn); side = side.where(~new, np.where(up, 1.0, -1.0)); ent = ent.where(~new, pv["o"][h + 1])
    return tr(s, side, ent, pv["o"][16])
report("prev-day high/low broken on an hourly CLOSE 03-11: FOLLOW, out 16:00", each(lambda *a: pdbreak(*a, 3, 12)))
LOCAL = dict(EUR=(2, 11), GBP=(3, 11), CHF=(2, 11), USD=(8, 16), CAD=(8, 16), JPY=(19, 2), AUD=(18, 1), NZD=(16, 23))
def localhrs(s, pv, day, atr):
    b, q = s[:3], s[3:]; a0, a1 = LOCAL[b]; r = tr(s, pd.Series(-1.0, index=atr.index), pv["o"][a0], pv["o"][a1] if a1 > a0 else pv["o"][a1].shift(-1)); return r
report("sell the BASE currency during its own business hours (known anomaly)", each(localhrs))

P("\nB. HOUR-OF-DAY DRIFT by currency (basket of its 7 pairs, gross, in ATRd x100). Stable sign in all three periods = a clock edge.")
hr = {}
for c in CUR:
    acc = []
    for s in FX:
        if c not in s: continue
        pv, day, atr = T[s]; r = (pv["c"].sub(pv["o"])).div(atr, axis=0) * (1 if s[:3] == c else -1); acc.append(r)
    hr[c] = sum(a.fillna(0) for a in acc) / len(acc)
rows = []
for c in CUR:
    sp = split(hr[c].index); m = [hr[c][sp == k].mean() * 100 for k in (0, 1, 2)]; se = hr[c].std() / np.sqrt(len(hr[c])) * 100
    for h in range(24):
        if np.sign(m[0][h]) == np.sign(m[1][h]) == np.sign(m[2][h]): rows.append((c, h, m[0][h], m[1][h], m[2][h], hr[c][h].mean() * 100 / se[h]))
R = pd.DataFrame(rows, columns=["cur", "NY hour", "train", "valid", "test", "t_all"]); big = R[R.t_all.abs() > 3].sort_values("t_all")
P(f"currency-hours with the same sign in all three periods: {len(R)} of 192 (chance alone gives ~48). With |t| > 3: {len(big)}"); P(big.round(2).to_string(index=False))
P("typical one-way cost for comparison: about 5-10 (x100 ATRd) per trade on a single pair")

P("\nC. CURRENCY STRENGTH (8 currencies ranked; trade strongest vs weakest as ONE pair). Daily data, TRAIN<2016 | VALID 2016-20 | TEST 2021-26")
D = {}
for s in FX:
    d = load(s, "1d"); D[s] = pd.Series(d.c.values, index=pd.to_datetime(d.t, unit="s").dt.normalize()).groupby(level=0).last()
C = pd.DataFrame(D).dropna(how="all").ffill(limit=3); lr = np.log(C).diff(); vol = lr.rolling(20).std().shift(1)
S = pd.DataFrame({c: sum((lr[s] / vol[s]) * (1 if s[:3] == c else -1) for s in FX if c in s) / 7 for c in CUR})
def strength(look, hold, sgn, name):
    score = S.rolling(look).sum(); res = []
    for i in range(look + 21, len(C) - hold, hold):
        sc = score.iloc[i].dropna()
        if len(sc) < 8: continue
        a, b = (sc.idxmax(), sc.idxmin()) if sgn > 0 else (sc.idxmin(), sc.idxmax())
        if a == b: continue
        s = a + b if a + b in C else b + a; side = 1 if s[:3] == a else -1; v = vol[s].iloc[i + 1] * np.sqrt(hold)
        r = side * np.log(C[s].iloc[i + hold] / C[s].iloc[i]) / v - cost_px(s) / (C[s].iloc[i] * v); res.append((C.index[i], r))
    x = pd.Series(dict(res)).dropna(); dt = x.index; s_ = f"{name:<58}"; keep = True
    for m in (dt < "2016", (dt >= "2016") & (dt < "2021"), dt >= "2021"):
        v = x[m]; s_ += f" |{len(v):>6} {100*(v>0).mean():5.1f}% {v.mean():+.3f} t{v.mean()/v.std()*np.sqrt(len(v)):+5.1f}"; keep &= bool(v.mean() > 0) if m is not None else True
    P(("KEEP " if (x[dt < "2016"].mean() > 0 and x[(dt >= "2016") & (dt < "2021")].mean() > 0) else "     ") + s_)
P(f"{'':5}{'rule (return in units of the pair volatility over the hold)':<58} |{'TRAIN  n  win  avg  t':>27} |{'VALIDATE':>27} |{'TEST':>27}")
for look, hold in ((1, 1), (5, 5), (20, 5), (60, 20), (250, 20)):
    strength(look, hold, 1, f"FOLLOW strength: rank on {look}d, hold {hold}d"); strength(look, hold, -1, f"FADE strength: rank on {look}d, hold {hold}d")
P("\nD. INTRADAY STRENGTH: rank the 8 currencies 00:00->08:00 NY, trade strongest vs weakest 08:00->16:00 (1h data)"); P(hdr)
O0 = pd.DataFrame({s: T[s][0]["o"][0] for s in FX}); O8 = pd.DataFrame({s: T[s][0]["o"][8] for s in FX}); O16 = pd.DataFrame({s: T[s][0]["o"][16] for s in FX}); A = pd.DataFrame({s: T[s][2] for s in FX})
mv = (O8 - O0) / A; sc = pd.DataFrame({c: sum(mv[s] * (1 if s[:3] == c else -1) for s in FX if c in s) / 7 for c in CUR})
for sgn, nm in ((1, "FOLLOW"), (-1, "FADE")):
    Rr = pd.DataFrame(np.nan, index=sc.index, columns=FX)
    for d, row in sc.dropna().iterrows():
        a, b = row.idxmax(), row.idxmin()
        if a == b: continue
        s = a + b if a + b in FX else b + a; side = sgn * (1 if s[:3] == a else -1)
        Rr.loc[d, s] = side * (O16.loc[d, s] - O8.loc[d, s]) / A.loc[d, s] - cost_px(s) / A.loc[d, s]
    report(f"{nm} the morning's strongest-vs-weakest currency, 08:00-16:00", Rr)
open("report4.txt", "w").write("\n".join(out))
