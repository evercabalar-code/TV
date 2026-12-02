#!/usr/bin/env python3
"""pbbox_extra.py - two simpler signal sets from points_boxes_v55.pine, replayed like the box entries.  Writes data/pbbox_extra.parquet.

SWEEP  (lines 816-1010, alerts 'Bullish sweep' / 'Bearish sweep'), on the chart's own candles (run here on D, 4H, 1H):
       swing lows/highs with swN=5 candles each side (swND=13 on Daily), swBars=3, swMinAge=20, swRec=0.5, swSize=0, as the defaults.
       NOT ported: swAtBox (default ON: the sweep must happen at one of the 4 shown boxes of some timeframe) and the 'Box sweep'.
       So this set is the swing sweep with swAtBox OFF: a superset of what the default alert fires.
       Entry: close of the sweep candle (the alert needs barstate.isconfirmed).  Stop (my choice, declared before running): the extreme of the
       3 sweep candles (swLoN / swHiN).
P123   (pat123, lines 1028-1097, alert '1-2-3 break up/down'), hsN=2, hsLife=40, hsAtBox=false as the defaults.  Default hsTf = 1H; also run on
       4H and D candles (the script tracks those too but only alerts on hsTf).
       Entry: close of the Break candle.  Stop (my choice, declared before running): swing 1 (the pattern fails on a close past it).
Pivots: strict on both sides (ta.pivothigh/low tie handling may differ by one candle on equal highs/lows).
Stops S0 / S20 (>= 20 x spread), exits T1 T2 T3 X20, costs and FLIP / RAND controls exactly as in pbbox_replay.py."""
import numpy as np, pandas as pd
from multiprocessing import Pool
import pbbox_port as P
from pbbox_replay import sim, period, SYMS
import lab
from dl_yahoo import FX

def pivots(h, l, k):
    N = len(h); ph = np.zeros(N, bool); pl = np.zeros(N, bool)
    for j in range(k, N - k):
        hh = h[j]; ll = l[j]; a = True; b = True
        for q in range(j - k, j + k + 1):
            if q != j:
                if h[q] >= hh: a = False
                if l[q] <= ll: b = False
        ph[j] = a; pl[j] = b
    return ph, pl

def gen_sweep(h, l, c, k, swBars=3, swMinAge=20, swRec=0.5):
    N = len(c); ph, pl = pivots(h, l, k); loP = []; loB = []; hiP = []; hiB = []; out = []
    for i in range(N):
        j = i - k
        if j >= k and pl[j]:
            loP.append(l[j]); loB.append(j)
            if len(loP) > 40: loP.pop(0); loB.pop(0)
        if j >= k and ph[j]:
            hiP.append(h[j]); hiB.append(j)
            if len(hiP) > 40: hiP.pop(0); hiB.pop(0)
        if i < swBars + 1: continue
        swLoN = l[i - swBars + 1:i + 1].min(); swHiN = h[i - swBars + 1:i + 1].max(); c0 = c[i - swBars]
        dip = c[i - swBars + 1:i].min() < c0; pop = c[i - swBars + 1:i].max() > c0
        vUp = c[i] > c[i - 1] and dip and (c0 <= swLoN or c[i] - swLoN >= swRec * (c0 - swLoN))
        vDn = c[i] < c[i - 1] and pop and (c0 >= swHiN or swHiN - c[i] >= swRec * (swHiN - c0))
        b1 = i - swBars + 1; up = False; dn = False
        lv = [(p, b) for p, b in zip(loP, loB) if swLoN < p and b < b1]
        if lv:
            lvl = min(p for p, b in lv); b0 = min(b for p, b in lv)
            if c[i] > lvl and vUp and i - b0 >= swMinAge: up = True; out.append((i, 1, swLoN))
        hv = [(p, b) for p, b in zip(hiP, hiB) if swHiN > p and b < b1]
        if not up and hv:
            lvh = max(p for p, b in hv); b0 = min(b for p, b in hv)
            if c[i] < lvh and vDn and i - b0 >= swMinAge: dn = True; out.append((i, -1, swHiN))
        for r in range(len(loP) - 1, -1, -1):
            if loB[r] < b1 and (l[b1] < loP[r] or (up and swLoN < loP[r])): loP.pop(r); loB.pop(r)
        for r in range(len(hiP) - 1, -1, -1):
            if hiB[r] < b1 and (h[b1] > hiP[r] or (dn and swHiN > hiP[r])): hiP.pop(r); hiB.pop(r)
    return out

def gen_123(h, l, c, n=2, life=40):
    N = len(c); ph, pl = pivots(h, l, n); ty = []; pp = []; out = []; d = 0; q1 = q2 = 0.0; brk = False; born = 0
    for i in range(N):
        j = i - n; nw = False
        if j >= n:
            for t, flag, p in ((1, ph[j], h[j]), (-1, pl[j], l[j])):
                if flag:
                    nw = True
                    if ty and ty[-1] == t:
                        if (t == 1 and p > pp[-1]) or (t == -1 and p < pp[-1]): pp[-1] = p
                    else:
                        ty.append(t); pp.append(p)
                        if len(ty) > 8: ty.pop(0); pp.pop(0)
        if nw and len(ty) >= 3:
            k = len(ty) - 3; t0 = ty[k]; a1 = pp[k]; a2 = pp[k + 1]; a3 = pp[k + 2]
            turn = k >= 2 and (a1 > pp[k - 2] if t0 == 1 else a1 < pp[k - 2])
            if turn and ty[k + 1] == -t0 and ty[k + 2] == t0 and (a3 < a1 if t0 == 1 else a3 > a1):
                d = -t0; q1 = a1; q2 = a2; brk = False; born = i
        if d != 0 and brk and ((d == -1 and c[i] > q1) or (d == 1 and c[i] < q1)): d = 0
        elif d != 0 and not brk and i > born:
            if (d == -1 and c[i] > q1) or (d == 1 and c[i] < q1) or i - born > life: d = 0
            elif (d == -1 and c[i] < q2) or (d == 1 and c[i] > q2): brk = True; out.append((i, d, q1))
    return out

def run(job):
    sym, TF = job
    b, f, kid = P.bars(sym, TF)                                    # replay on the pattern's own candles
    o, h, l, c = (b[k].values.astype(float) for k in "ohlc"); t = b.t.values.astype(np.int64); N = len(c)
    if N < 100: return []
    cp = lab.cost_px(sym); sp = lab.spread_px(sym); rng = np.random.default_rng(SYMS.index(sym) * 10 + len(TF) + 777)
    per = np.array([period(TF, int(x)) for x in t]); rows = []
    for name, sigs in (("SWEEP", gen_sweep(h, l, c, 13 if TF == "D" else 5)), ("P123", gen_123(h, l, c))):
        for i, d, stp in sigs:
            if i >= N - 1: continue
            e = c[i]
            if (d > 0 and stp >= e) or (d < 0 and stp <= e): continue
            pool = np.nonzero(per == per[i])[0]; pool = pool[pool < N - 1]
            for sv in ("S0", "S20"):
                dist = abs(e - stp) if sv == "S0" else max(abs(e - stp), 20 * sp)
                r = dict(set=name, sym=sym, TF=TF, cls="FX" if sym in FX else "FUT", side=d, entno=1, t=int(t[i]), per=int(per[i]), ent="C", stop=sv, entry=e, dist=dist, cost_R=cp / dist)
                ex = (("T1", 1.0, -1), ("T2", 2.0, -1), ("T3", 3.0, -1), ("X20", 0.0, min(i + 20, N - 1)))
                for nm, tp, it in ex:
                    r[nm] = (sim(o, h, l, c, i + 1, d, e, dist, tp, it, False, False) - cp) / dist
                    r["F_" + nm] = (sim(o, h, l, c, i + 1, -d, e, dist, tp, it, False, False) - cp) / dist
                    r["R_" + nm] = 0.0
                for _ in range(5):
                    jr = int(pool[rng.integers(len(pool))]); dr = 1 if rng.random() < 0.5 else -1
                    for nm, tp, it in (("T1", 1.0, -1), ("T2", 2.0, -1), ("T3", 3.0, -1), ("X20", 0.0, min(jr + 20, N - 1))):
                        r["R_" + nm] += (sim(o, h, l, c, jr + 1, dr, c[jr], dist, tp, it, False, False) - cp) / dist / 5
                rows.append(r)
    return rows

if __name__ == "__main__":
    jobs = [(s, tf) for tf in ("D", "4H", "1H") for s in SYMS]
    with Pool(4) as p: res = p.map(run, jobs, chunksize=1)
    d = pd.DataFrame([r for rr in res for r in rr]); d.to_parquet("data/pbbox_extra.parquet")
    print(d.groupby(["set", "TF", "cls"]).size().unstack().to_string())
