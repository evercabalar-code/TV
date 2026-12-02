#!/usr/bin/env python3
"""pbbox_replay.py - replay every box entry alert of pbbox_port.py on all 62 instruments, 4 box timeframes.  Writes data/pbbox_trades.parquet
and data/pbbox_funnel.json.  Everything below was fixed BEFORE looking at any result; all 16 variants are reported, none picked.

ENTRY   L = limit at the box edge first touched (bear: box bottom, bull: box top); if the fine candle opens beyond the edge, fill at the open;
            if it opens beyond the far side of the box, no trade (counted).  This is what the alert corresponds to (it fires on the touch).
        C = at the close of the box-timeframe candle that returned; if that close is already past the stop, no trade (counted).
STOP    S0  = far side of the box.        S20 = far side of the box, widened to at least 20 x spread_px from the entry.
EXIT    T1/T2/T3 = target at 1R/2R/3R (else the stop; open at the end of data = marked at the last close).
        X20 = no target: stop, or the close of the 20th box-timeframe candle after the entry candle.
FILLS   replayed on finer candles where they exist (W boxes on daily, 4H boxes on 1h; D on daily, 1H on 1h).  Stop before target inside a
        candle; a gap through the stop fills at the open; a target fills at the target price (no gap credit).
        Entry candle of an L entry: the stop is checked (for the real trade that order is certain: price reaches the far side only after the
        edge); a target is NOT credited on the entry candle for the real trade (order unknown).  FLIP control on the entry candle: stop first
        (pessimistic, order unknown), else its target is credited (certain order).
COST    cost_px(sym) subtracted from every trade (real and control).   R = (pnl - cost) / stop distance.
CONTROLS, same stop distance / target / time rules:
        FLIP = the same entry with the direction reversed.
        RAND = 5 draws per real trade: random fine candle of the same instrument in the same report period, random direction, entry at close."""
import sys, json, numpy as np, pandas as pd
from multiprocessing import Pool
from numba import njit
import pbbox_port as P
import lab
from dl_yahoo import FX, FUT

SYMS = list(FX) + [k + "_F" for k in FUT]
TFS = ["W", "D", "4H", "1H"]
TPK = [1.0, 2.0, 3.0]

@njit(cache=True)
def sim(o, h, l, c, i0, d, entry, dist, tp, iT, lim, tp_on_entry):
    """d = +1 long / -1 short.  lim: i0 is the entry candle of a limit fill (special rules); else trading starts at candle i0 (entry was the
    previous close).  tp <= 0: no target.  iT: index of the candle whose close is the time exit (-1: none).  returns pnl in price units."""
    N = len(c); stop = entry - d * dist; tgt = entry + d * tp * dist; i = i0
    if lim:
        if (d > 0 and l[i] <= stop) or (d < 0 and h[i] >= stop): return -dist
        if tp > 0 and tp_on_entry and ((d > 0 and h[i] >= tgt) or (d < 0 and l[i] <= tgt)): return tp * dist
        if iT >= 0 and i >= iT: return d * (c[i] - entry)
        i += 1
    while i < N:
        if (d > 0 and o[i] <= stop) or (d < 0 and o[i] >= stop): return d * (o[i] - entry)
        if (d > 0 and l[i] <= stop) or (d < 0 and h[i] >= stop): return -dist
        if tp > 0 and ((d > 0 and h[i] >= tgt) or (d < 0 and l[i] <= tgt)): return tp * dist
        if iT >= 0 and i >= iT: return d * (c[i] - entry)
        i += 1
    return d * (c[N - 1] - entry)

def period(TF, t):
    if TF in ("W", "D"): return 0 if t < 1451606400 else 1 if t < 1609459200 else 2          # <2016 | 2016-2020 | 2021-2026
    return 0 if t < 1751328000 else 1 if t < 1772323200 else 2                               # <2025-07 | 2025-07..2026-02 | 2026-03+

def run(job):
    sym, TF = job
    try: b, f, kid = P.bars(sym, TF)
    except Exception as ex: return [], dict(err=str(ex)), (sym, TF)
    if len(b) < 60: return [], dict(err="short"), (sym, TF)
    sigs, F, log = P.run_engine(b.o.values, b.h.values, b.l.values, b.c.values, b.t.values)
    o, h, l, c = (f[k].values.astype(float) for k in "ohlc"); ft = f.t.values.astype(np.int64); nb = len(b)
    first = np.searchsorted(kid, np.arange(nb), "left"); last = np.searchsorted(kid, np.arange(nb), "right") - 1
    cp = lab.cost_px(sym); sp = lab.spread_px(sym); ratio = len(f) / len(b)
    rng = np.random.default_rng(SYMS.index(sym) * 10 + TFS.index(TF) + 12345)
    per_f = np.array([period(TF, int(x)) for x in ft])
    rows = []; F["skip_gap_past_box"] = 0; F["skip_close_past_stop"] = 0
    for s in sigs:
        T = s["T"]; d = s["side"]; edge = s["bot"] if d < 0 else s["top"]; far = s["top"] if d < 0 else s["bot"]
        # the fine candle inside box candle T that first touches the edge
        j = -1
        for q in range(first[T], last[T] + 1):
            if (d < 0 and h[q] >= edge) or (d > 0 and l[q] <= edge): j = q; break
        if j < 0: continue
        iT = last[T + 20] if T + 20 < nb else len(c) - 1
        base = dict(sym=sym, TF=TF, cls="FX" if sym in FX else "FUT", side=d, entno=s["entno"], t=int(ft[j]), per=period(TF, int(ft[j])), top=s["top"], bot=s["bot"])
        base["pen"] = ((h[j] - edge) if d < 0 else (edge - l[j])) / sp        # how far the first-touch candle traded through the edge, in spreads
        for ent in ("L", "C"):
            if ent == "L":
                e = max(edge, o[j]) if d < 0 else min(edge, o[j])
                if (d < 0 and e >= far) or (d > 0 and e <= far): F["skip_gap_past_box"] += 1; continue
                i0 = j; lim = True
            else:
                e = b.c.values[T]
                if (d < 0 and e >= far) or (d > 0 and e <= far): F["skip_close_past_stop"] += 1; continue
                i0 = last[T] + 1; lim = False
                if i0 >= len(c): continue
            for sv in ("S0", "S20"):
                dist = abs(e - far) if sv == "S0" else max(abs(e - far), 20 * sp)
                r = dict(base, ent=ent, stop=sv, entry=e, dist=dist, cost_R=cp / dist)
                for nm, tp, it in (("T1", 1.0, -1), ("T2", 2.0, -1), ("T3", 3.0, -1), ("X20", 0.0, iT)):
                    r[nm] = (sim(o, h, l, c, i0, d, e, dist, tp, it, lim, False) - cp) / dist
                    r["F_" + nm] = (sim(o, h, l, c, i0, -d, e, dist, tp, it, lim, True) - cp) / dist
                # RAND control
                pool = np.nonzero(per_f == base["per"])[0]; pool = pool[pool < len(c) - 1]
                acc = {nm: 0.0 for nm in ("T1", "T2", "T3", "X20")}; K = 5
                for _ in range(K):
                    jr = int(pool[rng.integers(len(pool))]); dr = 1 if rng.random() < 0.5 else -1; hold = int(round(20 * ratio))
                    for nm, tp, it in (("T1", 1.0, -1), ("T2", 2.0, -1), ("T3", 3.0, -1), ("X20", 0.0, min(jr + hold, len(c) - 1))):
                        acc[nm] += (sim(o, h, l, c, jr + 1, dr, c[jr], dist, tp, it, False, False) - cp) / dist
                for nm in acc: r["R_" + nm] = acc[nm] / K
                rows.append(r)
    return rows, F, (sym, TF)

if __name__ == "__main__":
    jobs = [(s, tf) for tf in TFS for s in SYMS]
    with Pool(4) as p: res = p.map(run, jobs, chunksize=1)
    rows = [r for rr, _, _ in res for r in rr]
    fun = {"%s|%s" % k: F for _, F, k in res}
    pd.DataFrame(rows).to_parquet("data/pbbox_trades.parquet")
    json.dump(fun, open("data/pbbox_funnel.json", "w"))
    print(len(rows), "trade rows;", sum(1 for v in fun.values() if "err" in v), "failed jobs", [k for k, v in fun.items() if "err" in v])
